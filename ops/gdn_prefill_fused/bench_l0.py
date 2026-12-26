# SPDX-License-Identifier: Apache-2.0
"""Measure isolated GDN prefill operations with paired NPU graph replays."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu
import vllm_ascend.ops  # noqa: F401
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.gdn_prefill_fused import (
    fused_gdn_prefill_preprocess,
    fused_ssm_state_gather_clear_cast,
    fused_ssm_state_scatter_cast,
)
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

WARMUP = 12
SAMPLES = 120
REPETITIONS = 4
TOKENS = 8192
BF = torch.bfloat16


def stats(samples):
    percentiles = statistics.quantiles(samples, n=100, method="inclusive")
    return dict(
        median_us=statistics.median(samples),
        p90_us=percentiles[89],
        p99_us=percentiles[98],
    )


def measure(name, shape, stride, reference, candidate):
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
    for x, y in zip(*outputs, strict=True):
        assert x.dtype == y.dtype and torch.isfinite(x).all() and torch.equal(x, y), (
            name
        )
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
    return dict(
        shape=dict(stage=name, dimensions=shape),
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


def cases():
    def rand(*shape, dtype=BF):
        return torch.randn(*shape, device="npu", dtype=dtype)

    packed, a, b = rand(TOKENS, 4096), rand(TOKENS, 16), rand(TOKENS, 16)
    log_a, bias = rand(16, dtype=torch.float32), rand(16)

    def original():
        q, k, v = packed.split([1024, 1024, 2048], dim=-1)
        g, beta = DeviceOperator.fused_gdn_gating(log_a, a, b, bias)

        def norm(t):
            return (
                l2norm_fwd(t.contiguous().view(1, TOKENS, 8, 128))
                .squeeze(0)
                .contiguous()
            )

        return (
            norm(q),
            norm(k),
            v.contiguous().view(TOKENS, 16, 128),
            g.squeeze(0).float().contiguous(),
            beta.squeeze(0).bfloat16().contiguous(),
        )

    yield measure(
        "preprocess",
        list(packed.shape),
        packed.stride(),
        original,
        lambda: fused_gdn_prefill_preprocess(packed, a, b, log_a, bias, 8),
    )

    state = rand(32, 16, 128, 128, dtype=torch.float32)
    updates = rand(8, 16, 128, 128)

    def measure_states(cols, history):
        table = torch.arange(1, 1 + cols * 8, device="npu", dtype=torch.int32).reshape(
            8, cols
        )
        idx = table[:, 0]
        mask = torch.tensor([history, False] * 4, device="npu", dtype=torch.bool)

        def read():
            value = state[idx]
            clear_ssm_states(value, mask)
            return (value.bfloat16(),)

        def fused_read():
            return (
                fused_ssm_state_gather_clear_cast(
                    state, idx, mask, has_any_initial_state=history
                ),
            )

        yield measure(
            "gather_mixed" if history else "gather_first",
            list(updates.shape),
            idx.stride(),
            read,
            fused_read,
        )
        left, right = state.clone(), state.clone()

        def write():
            left[idx] = updates.float()
            return (left,)

        def fused_write():
            fused_ssm_state_scatter_cast(right, idx, updates)
            return (right,)

        yield measure("scatter", list(updates.shape), idx.stride(), write, fused_write)

    yield from measure_states(1, False)
    yield from measure_states(2, True)

    qkvz, core, weight = (
        rand(TOKENS, 6144),
        rand(TOKENS, 16, 128),
        rand(128, dtype=torch.float32),
    )

    def original_norm():
        flat = core.reshape(-1, 128)
        z = qkvz[:, 4096:].reshape(-1, 128)
        return (
            layer_norm_fwd_npu(
                flat,
                weight,
                None,
                eps=1e-6,
                z=z,
                group_size=128,
                norm_before_gate=True,
                is_rms_norm=True,
            )[0].view(TOKENS, 2048),
        )

    def fused_norm():
        return (
            torch.ops.vllm.qwen35_gdn_strided_gated_rmsnorm(
                core, qkvz, weight, 4096, 1e-6
            ),
        )

    yield measure(
        "output_norm", list(core.shape), qkvz.stride(), original_norm, fused_norm
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Numerical checks require assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(42)
    init_device_properties_triton()
    receipt = dict(
        operator="gdn_prefill_fused",
        scope="isolated TP2 shard, synthetic BF16 inputs",
        seed=42,
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        warmup=WARMUP,
        samples=SAMPLES,
        repetitions_per_graph=REPETITIONS,
        timing="NPU events around graph replays, alternating order",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=[],
    )
    for row in cases():
        receipt["cases"].append(row)
        print(row["shape"], row["stride"], row["speedup"], flush=True)
    with args.out.open("x") as f:
        json.dump(receipt, f, allow_nan=False)
