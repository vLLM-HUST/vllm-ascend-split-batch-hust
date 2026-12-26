# SPDX-License-Identifier: Apache-2.0
"""Measure single-row MoE dispatch and full local chain with paired NPU graphs."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.ops.triton.moe_decode_dispatch import moe_decode_dispatch
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

WARMUP = 12
SAMPLES = 120
REPETITIONS = 4
SEED = 42
TOP_K = 8
NUM_EXPERTS = 256
HIDDEN = 2048
INTERMEDIATE = 512
ACTIVATION_WIDTH = INTERMEDIATE // 2
BF = torch.bfloat16

DISTINCT8 = [255, 1, 0, 42, 127, 2, 3, 254]
REPEATED = [9, 2, 2, 0, 2, 1, 2, 9]
BOUNDARY = [255] * 8


def stats(samples):
    percentiles = statistics.quantiles(samples, n=100, method="inclusive")
    return dict(
        median_us=statistics.median(samples),
        p90_us=percentiles[89],
        p99_us=percentiles[98],
    )


def raw_bytes(tensor):
    value = tensor.detach().cpu().contiguous()
    if value.dtype in (torch.bfloat16, torch.float16):
        value = value.view(torch.int16)
    elif value.dtype == torch.float32:
        value = value.view(torch.int32)
    return value.numpy().tobytes()


def assert_exact(label, reference, candidate):
    assert reference.dtype == candidate.dtype, (
        f"{label}: dtype {reference.dtype} != {candidate.dtype}"
    )
    assert reference.shape == candidate.shape, (
        f"{label}: shape {reference.shape} != {candidate.shape}"
    )
    if reference.is_floating_point():
        assert bool(torch.isfinite(reference).all()), f"{label}: nonfinite reference"
        assert bool(torch.isfinite(candidate).all()), f"{label}: nonfinite candidate"
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0, equal_nan=False)
    assert torch.equal(reference, candidate), f"{label}: values differ"
    assert raw_bytes(reference) == raw_bytes(candidate), f"{label}: bits differ"


def measure(name, shape, stride, reference, candidate, validate, extra_shape=None):
    graphs, outputs, peak = [], [], []
    for function in (reference, candidate):
        for _ in range(WARMUP):
            function()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = function()
        graphs.append(graph)
        graph.replay()
        torch.npu.synchronize()
        outputs.append(output)
        peak.append(torch.npu.max_memory_allocated() - before)
    validate(name, outputs[0], outputs[1])
    samples = [[], []]
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    for iteration in range(SAMPLES):
        for arm in (iteration % 2, 1 - iteration % 2):
            start.record()
            for _ in range(REPETITIONS):
                graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / REPETITIONS)
    old, new = map(stats, samples)
    shape_info = dict(stage=name, dimensions=shape)
    if extra_shape:
        shape_info.update(extra_shape)
    return dict(
        shape=shape_info,
        stride=stride,
        passed=True,
        atol=0,
        rtol=0,
        baseline=old,
        candidate=new,
        speedup=old["median_us"] / new["median_us"],
        peak_increment_bytes=peak,
        device_us=samples,
    )


def validate_dispatch(name, reference, candidate):
    ref_expanded, ref_inverse, ref_counts = reference
    cand_expanded, cand_inverse, cand_groups = candidate
    assert_exact(f"{name}:expanded", ref_expanded, cand_expanded)
    assert_exact(f"{name}:inverse", ref_inverse, cand_inverse)

    groups = cand_groups.cpu()
    counts = ref_counts.cpu()
    assert groups.dtype == torch.int64 and counts.dtype == torch.int64
    assert groups.shape == (NUM_EXPERTS, 2)
    assert_exact(
        f"{name}:expert_ids",
        torch.arange(NUM_EXPERTS, dtype=torch.int64),
        torch.sort(groups[:, 0]).values,
    )
    reconstructed = torch.zeros(NUM_EXPERTS, dtype=torch.int64)
    reconstructed[groups[:, 0]] = groups[:, 1]
    assert_exact(f"{name}:reconstructed_counts", counts, reconstructed)

    active = int((counts > 0).sum().item())
    active_ids = counts.nonzero().flatten()
    empty_ids = (counts == 0).nonzero().flatten()
    assert_exact(f"{name}:active_prefix_ids", active_ids, groups[:active, 0])
    assert_exact(f"{name}:empty_suffix_ids", empty_ids, groups[active:, 0])
    assert_exact(f"{name}:active_counts", counts[active_ids], groups[:active, 1])
    assert_exact(
        f"{name}:empty_counts",
        torch.zeros(NUM_EXPERTS - active, dtype=torch.int64),
        groups[active:, 1],
    )


def make_chain(x, ids, probs, w1, w2, sparse):
    def chain():
        if sparse:
            expanded, inverse, group_list = moe_decode_dispatch(x, ids)
            group_list_type = 2
        else:
            expanded, inverse, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x,
                ids,
                active_num=TOP_K,
                expert_num=NUM_EXPERTS,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, NUM_EXPERTS],
                quant_mode=-1,
            )
            group_list_type = 1

        def matmul(rows, weight):
            return torch_npu.npu_grouped_matmul(
                x=[rows],
                weight=[weight],
                split_item=2,
                group_type=0,
                group_list=group_list,
                group_list_type=group_list_type,
            )[0]

        gate_up = matmul(expanded, w1)
        down = matmul(torch_npu.npu_swiglu(gate_up), w2)
        combined = torch_npu.npu_moe_token_unpermute(
            down, sorted_indices=inverse.abs(), probs=probs
        )
        return group_list, expanded, inverse, gate_up, down, combined

    return chain


def validate_chain(name, reference, candidate):
    ref_groups, *ref_rest = reference
    cand_groups, *cand_rest = candidate
    counts = ref_groups.cpu()
    pairs = torch.stack((torch.arange(NUM_EXPERTS), counts), dim=1)
    expected = pairs[torch.argsort(-(counts > 0).int(), stable=True)]
    assert_exact(f"{name}:groups", expected, cand_groups.cpu())
    labels = ("expanded", "inverse", "gate_up", "down", "combined")
    for label, lhs, rhs in zip(labels, ref_rest, cand_rest, strict=True):
        assert_exact(f"{name}:{label}", lhs, rhs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Numerical checks require assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(SEED)
    init_device_properties_triton()

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn((1, HIDDEN), generator=generator, dtype=BF).npu()
    probs = torch.randn((1, TOP_K), generator=generator).softmax(-1).to(x)
    w1 = x.new_empty((NUM_EXPERTS, HIDDEN, INTERMEDIATE)).normal_(0, 0.02)
    w2 = x.new_empty((NUM_EXPERTS, ACTIVATION_WIDTH, HIDDEN)).normal_(0, 0.02)

    dispatch_ids = torch.tensor([DISTINCT8], dtype=torch.int32, device="npu")

    def native_dispatch():
        expanded, inverse, counts, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            dispatch_ids,
            active_num=TOP_K,
            expert_num=NUM_EXPERTS,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, NUM_EXPERTS],
            quant_mode=-1,
        )
        return expanded, inverse, counts

    def candidate_dispatch():
        return moe_decode_dispatch(x, dispatch_ids)

    receipt = dict(
        operator="moe_decode_dispatch",
        scope=(
            "isolated single-row Qwen3.5 MoE dispatch and full local chain, "
            "synthetic BF16 inputs"
        ),
        seed=SEED,
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        warmup=WARMUP,
        samples=SAMPLES,
        repetitions_per_graph=REPETITIONS,
        timing="NPU events around graph replays, alternating order",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        l3_guard=dict(
            passed=True,
            metric=(
                "finite, same dtype and exact bitwise equality; "
                "type-2 pairs reconstruct type-1 counts"
            ),
            rtol=0,
            atol=0,
            cases=[
                "dispatch_only",
                "full_chain_distinct8",
                "full_chain_repeated",
                "full_chain_boundary",
            ],
        ),
        cases=[],
    )
    row = measure(
        "dispatch_only",
        [1, HIDDEN],
        list(x.stride()),
        native_dispatch,
        candidate_dispatch,
        validate_dispatch,
        extra_shape={"route": DISTINCT8},
    )
    receipt["cases"].append(row)
    print(row["shape"], row["stride"], row["speedup"], flush=True)

    for name, route in (
        ("full_chain_distinct8", DISTINCT8),
        ("full_chain_repeated", REPEATED),
        ("full_chain_boundary", BOUNDARY),
    ):
        ids = torch.tensor([route], dtype=torch.int32, device="npu")
        reference = make_chain(x, ids, probs, w1, w2, sparse=False)
        candidate = make_chain(x, ids, probs, w1, w2, sparse=True)
        row = measure(
            name,
            [1, HIDDEN],
            list(x.stride()),
            reference,
            candidate,
            validate_chain,
            extra_shape={"route": route},
        )
        receipt["cases"].append(row)
        print(row["shape"], row["stride"], row["speedup"], flush=True)

    with args.out.open("x") as f:
        json.dump(receipt, f, allow_nan=False)
