"""L0/L3 microbenchmark for the GDN decode preprocess fusion (operator standard).

Follows docs/operator-benchmark-standard.md: fixed seed, warmup 10, iters 120,
device-side durations from the CANN export, Median/P90/P99, and a numeric guard
between the fused kernel and the baseline l2norm + gating sequence.
"""

import argparse
import csv
import glob
import json
import subprocess
from pathlib import Path

import torch
import torch_npu
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.gdn_decode_preprocess import fused_gdn_decode_preprocess
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

WARMUP = 10
ITERS = 120
REPLAYS_PER_STEP = 20
PROFILE_STEPS = ITERS // REPLAYS_PER_STEP
KEY_HEADS, VALUE_HEADS, DIM = 8, 16, 128


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def export(profile_root):
    for prof in glob.glob(f"{profile_root}/**/PROF_*", recursive=True):
        if Path(prof).is_dir():
            subprocess.run(
                ["msprof", "--parse=on", "--output", prof],
                check=False,
                capture_output=True,
            )
            subprocess.run(
                ["msprof", "--export=on", "--output", prof],
                check=False,
                capture_output=True,
            )


def durations(profile_root, name):
    values = []
    for csv_path in glob.glob(f"{profile_root}/**/op_summary_*.csv", recursive=True):
        with open(csv_path) as handle:
            for row in csv.DictReader(handle):
                if row["Op Name"] == name:
                    values.append(float(row["Task Duration(us)"]))
    return values


def run(tokens, profile_root):
    packed_width = (2 * KEY_HEADS + VALUE_HEADS) * DIM
    torch.manual_seed(42)
    packed = torch.randn(
        (tokens, packed_width + DIM), dtype=torch.bfloat16, device="npu"
    )[:, :packed_width]
    ab = torch.randn((tokens, 2 * VALUE_HEADS), dtype=torch.bfloat16, device="npu")
    a, b = ab.chunk(2, dim=1)
    a_log = torch.randn(VALUE_HEADS, dtype=torch.float32, device="npu")
    dt_bias = torch.randn(VALUE_HEADS, dtype=torch.bfloat16, device="npu")

    def baseline():
        q, k, v = packed.split(
            (KEY_HEADS * DIM, KEY_HEADS * DIM, VALUE_HEADS * DIM), dim=1
        )
        q = l2norm_fwd(q.contiguous().view(tokens, KEY_HEADS, DIM))
        k = l2norm_fwd(k.contiguous().view(tokens, KEY_HEADS, DIM))
        g, beta = fused_gdn_gating_patch(a_log, a.contiguous(), b.contiguous(), dt_bias)
        return q, k, v.contiguous().view(tokens, VALUE_HEADS, DIM), g, beta

    def optimized():
        return fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, KEY_HEADS)

    graphs, outputs, memory = {}, {}, {}
    for arm, fn in (("baseline", baseline), ("optimized", optimized)):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs[arm] = fn()
        graphs[arm] = graph
        graph.replay()
        torch.npu.synchronize()
        memory[arm] = {
            "base_mb": round(base / 2**20, 2),
            "peak_mb": round(torch.npu.max_memory_allocated() / 2**20, 2),
            "graph_delta_mb": round(
                (torch.npu.max_memory_allocated() - base) / 2**20, 2
            ),
        }
    for graph in graphs.values():
        graph.replay()
    torch.npu.synchronize()

    numeric = "passed"
    for lhs, rhs in zip(outputs["baseline"], outputs["optimized"], strict=True):
        if not torch.allclose(
            lhs.float(), rhs.float(), atol=0.02, rtol=0.02, equal_nan=True
        ):
            numeric = f"diff max={float((lhs.float() - rhs.float()).abs().max()):.4f}"
            break

    activities = [
        torch_npu.profiler.ProfilerActivity.CPU,
        torch_npu.profiler.ProfilerActivity.NPU,
    ]
    experimental = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
    )
    for arm, graph in graphs.items():
        with torch_npu.profiler.profile(
            activities=activities,
            schedule=torch_npu.profiler.schedule(
                wait=0, warmup=1, active=PROFILE_STEPS, repeat=1
            ),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                f"{profile_root}/m{tokens}-{arm}"
            ),
            experimental_config=experimental,
        ) as profiler:
            for _ in range(WARMUP):
                graph.replay()
            torch.npu.synchronize()
            for _ in range(PROFILE_STEPS + 1):
                for _ in range(REPLAYS_PER_STEP):
                    graph.replay()
                torch.npu.synchronize()
                profiler.step()
    torch.npu.synchronize()

    out = {
        "tokens": tokens,
        "numeric_guard": numeric,
        "memory": memory,
        "shape": {
            "M": tokens,
            "K": packed_width,
            "N": 2 * KEY_HEADS + 2 * VALUE_HEADS,
            "key_heads": KEY_HEADS,
            "value_heads": VALUE_HEADS,
            "head_dim": DIM,
        },
    }
    out["traced"] = True
    return out


def summarize(profile_root, out):
    tokens = out["tokens"]
    fused = durations(f"{profile_root}/m{tokens}-optimized", "_gdn_decode_preprocess")
    l2 = durations(f"{profile_root}/m{tokens}-baseline", "l2norm_fwd_kernel2")
    gate = durations(f"{profile_root}/m{tokens}-baseline", "fused_gdn_gating_kernel")
    if fused:
        out["fused"] = {
            "calls": len(fused),
            "p50": round(percentile(fused, 0.5), 2),
            "p90": round(percentile(fused, 0.9), 2),
            "p99": round(percentile(fused, 0.99), 2),
        }
    if l2 and gate:
        replays = len(fused)
        baseline_total = (sum(l2) + sum(gate)) / replays if replays else None
        out["baseline"] = {
            "l2norm": {"calls": len(l2), "p50": round(percentile(l2, 0.5), 2)},
            "gating": {"calls": len(gate), "p50": round(percentile(gate, 0.5), 2)},
            "us_per_replay": round(baseline_total, 2) if baseline_total else None,
        }
        if baseline_total and fused:
            out["fused"]["us_per_replay"] = round(sum(fused) / replays, 2)
            out["speedup"] = round(baseline_total / (sum(fused) / replays), 3)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[32, 64, 128])
    args = parser.parse_args()
    init_device_properties_triton()
    results = [run(tokens, args.profile) for tokens in args.tokens]
    import time

    torch.npu.synchronize()
    time.sleep(5)
    export(args.profile)
    results = [summarize(args.profile, item) for item in results]
    print(json.dumps(results, indent=2, ensure_ascii=False))
