# GDN Decode BF16 预处理融合 (`gdn_decode_preprocess`)

## 1. 背景与优化点

- **宿主源码位置**：`vllm_ascend/ops/triton/gdn_decode_preprocess.py`、`vllm_ascend/ops/gdn.py`
- **算子接口**：`fused_gdn_decode_preprocess(packed_qkv, a, b, a_log, dt_bias, num_k_heads)`
- **开关**：`additional_config.qwen35_gdn_decode_preprocess`（默认 `false`），
  或等价环境变量 `VLLM_HUST_GDN_DECODE_PREPROCESS=1`（宿主 PR [#84](https://github.com/vLLM-HUST/vllm-ascend-hust/pull/84)，仅设环境变量、config 关闭的 B32 冒烟步均 27.66 ms，与 config-on 同档）

Qwen3.5 的 GDN（Gated Delta Net）层在单 token Decode 路径上，原本先做 Q/K 的 L2 normalize，再做 gate/softplus 与 beta sigmoid，得到 `q/k/v/g/beta` 五个张量后调用 `npu_recurrent_gated_delta_rule`。原始链路在 M=32/64/128 时由 2 次 `l2norm_fwd`、1 次 `fused_gdn_gating` 和 5 次 slice/contiguous 拷贝组成。

融合实现让一个 Triton program 处理一个 token，按连续的 Q/K/V 分块与完整 V head 行写出，一次得到同样的五个张量。保留 FP32 gate、原有 `npu_recurrent_gated_delta_rule` ABI 与 SSM 状态格式；不引入新版 FLA ABI。

`456ce6db2` 把早期跨 token/head 寻址和交错写出的实现改成每 token 一个 program，消除约 562 µs 的 MTE3 异常耗时。

## 2. 为什么由宿主承载

callsite 位于 `AscendGatedDeltaNetAttention.forward` 内部，属于宿主私有前向层；Triton kernel 又必须与 recurrent 算子的状态布局 ABI 对齐。两者都不在插件的公开扩展 seam 上。按 [两层边界规范](../../docs/delivery-inventory.md#1-架构分层原则)，本单元由宿主 Fork 承载，本仓只登记证据、门控与验收状态。

## 3. 宿主 Fork 归属

- **仓库**：`git@github.com:vLLM-HUST/vllm-ascend-hust.git`
- **PR 分支**：`work/gdn-decode-preprocess-host`（基于 `based/split-batch-baseline` tip `78d0ab43f`）
- **提交**：`674adfb1f`（融合 kernel + gdn.py 接线）、`7c455926c`（Triton device properties 初始化）、`7813da87f`（每 token 一个 program，修复写回布局）
- **合并**：宿主 PR [#83](https://github.com/vLLM-HUST/vllm-ascend-hust/pull/83) 已合并，合并提交 `97696c296`（`based/split-batch-baseline`）
- **历史分支**：`opt/v025-gdn-decode-fusion`（基于 `74f0c0a27`，原始提交 `06e5f6834`/`b68324c05`/`456ce6db2`；已 rebase 至上述 PR 分支，新基线上 7 项回归与 B32 命中验证均通过）

## 4. 门控与默认状态

`qwen35_gdn_decode_preprocess` 默认关闭，只在 uniform Decode、`0 < num_actual_tokens <= 128`、BF16、每卡 8 K head / 16 V head、head_dim 128、TP2 且 `cudagraph_runtime_mode` 为 NONE/FULL 时命中；其余形状保持原生链路。
