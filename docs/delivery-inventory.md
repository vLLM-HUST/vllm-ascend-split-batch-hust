# 交付组件、宿主变更与证据清单

## 1. 架构分层原则

本仓库遵循**两层架构分工**，彻底杜绝在运行树动态打补丁：

- **宿主层（宿主 Fork，`vllm-ascend-hust`）**：负责模型架构、Runner 生命周期、执行图及底层基础设施修复。在插件侧无法介入的位置（如内联算子逻辑、权重加载后处理 hook），直接在宿主 Fork 源码中实现，随宿主镜像原生发布。
- **插件层（本仓，`vllm-ascend-split-batch-hust`）**：作为标准的 `vllm.general_plugins`，仅负责纯 Python / Triton 算子实现、default-off 门控策略、算子调度与边界验证。插件仓不承载任何运行时打补丁工具。

## 2. 插件发布面与独立算子索引

入口来自 `pyproject.toml` 的 entry points；源码模块、探针和测试不计作插件。全仓各算子的独立实现、专属文档与详细报告结构索引见 [DELIVERY_INDEX.json](../DELIVERY_INDEX.json) 及 [ops/ 模块目录](../ops/)。

| 名称 | 可发现 | 可激活 | 真实调用 | 算子收益 | 服务收益 | 独立子目录与报告 |
|---|---|---|---|---|---|---|
| `rope-fix` | 是，general plugin + bundle | import_only | 无正式启用路径 | 未证明；不主张性能收益 | 未证明 | - |
| `zerocost-wiring` | 是，general plugin + bundle | active，双开关默认关闭 | 依赖运行时门控 | A/B inconclusive | 未证明 | [激活记录](evidence/zerocost-activation-20260913/) |
| `gate-fp32` | 是，general plugin + bundle | active，默认关闭 | 受支持权重加载/执行路径 | 局部 40×`Cast` 1823 → 33 µs（eager 口径）、整网 `Cast` 每卡 −640 可核；只适用于原形状与权重 | 当前服务配对为 `within_noise`，不主张收益 | [ops/gate_fp32](../ops/gate_fp32/REPORT.md) |
| `gdn-merge-inproj` | 是，general plugin + bundle | import_only，fail-closed | 插件侧缺少安全消费 seam；不合并权重 | 插件自身无收益；实际权重合并由宿主层承载 | 当前服务配对为 `within_noise`，不主张收益 | [ops/gdn_merge_inproj](../ops/gdn_merge_inproj/REPORT.md) |
| `split-batch-full-graph` planner | 是，bundle | import_only，不可激活 | 仅纯规划函数；没有宿主执行面 | 不适用 | 未证明 | - |
| `aot-cache-guard` | 是，general plugin | 无 bundle | 宿主修复后 no-op | 不主张稳态收益 | 仅冷启动问题另行评估 | - |
| `mlp-chunk` | 是，general plugin | 无 bundle，默认 chunks=1 | 仅配置启用时 | 目标是内存控制，不主张延迟收益 | 未证明容量/并发收益 | - |

`rope-fix`、`zerocost-wiring`、`aot-cache-guard`、`mlp-chunk` 是已注册入口，不是算子交付单元，因此没有 `ops/<operator>/` 目录，也不进入 `DELIVERY_INDEX.json`。入口注册和默认关闭检查通过，只说明可发现性与隔离边界成立，不代表数值护栏、逐卡归因或服务 A/B 已完成。若要把其中某项纳入算子验收，必须先建立交付目录、补齐证据并登记索引，不能凭注册通过升级结论。

### 2.1 运行时源码变换退役记录（2026-11-01，issue #33 方案 A）

`runtime_source_patches` 源码变换模块已整体退役，连同备用加载入口 `runtime_source_patches_pth.py` 与随之失去消费点的 `moe_init_triton.py`。`gate-fp32` 的 `vllm.general_plugins` 入口不再在加载期安装任何 meta-path 源码变换钩子（退役前该调用是无条件的，与 `VLLM_HUST_GATE_FP32` 无关）。原挂在模块下的 5 个开关归宿如下，每条均有仓内记录可查：

| 开关 | 归宿 | 依据 |
|---|---|---|
| `VLLM_HUST_D4_CONV_PACK` | 归宿主 Fork，插件侧锚点表删除 | 宿主已有正式实现并登记：[ops/gdn_conv_pack](../ops/gdn_conv_pack/REPORT.md)、`DELIVERY_INDEX.json` 条目 `layer: host_fork`（宿主 commit `deb5ffe`，分支 `work/issue20-w3f2-host`，基于旧基线；迁入新基线 `based/split-batch-baseline` 由 issue #32 承接） |
| `VLLM_HUST_GDN_UNPACK_VIEWS` | 删除 | 早期探索已定性为被宿主卷积权重预打包方案覆盖；其变换表依赖卷积预打包锚点注入的行，无法独立成立 |
| `VLLM_HUST_MOE_INIT_TRITON` | 删除 | 仓内无已归档的 L0 门通过记录（`tools/bench_moe_init_triton_only.py` 的 10% 门从未回填结果），收益未证明；其唯一仓内消费点是本模块注入 token_dispatcher 的分支。若重启，须按宿主提案流程下沉 |
| `VLLM_HUST_NZ_SKIP_GATE` | 删除 | 全仓无评测证据、无交付登记，仅为 `aclnnMatmulWeightNz` EZ1001（n=1/k=1）的应急豁免；宿主如有同类需要，按宿主提案流程处理 |
| `VLLM_HUST_DBO_ENABLE` | 删除 | 已结题"不可行"（2026-10-22）：起服拦截于 microbatching 后端配置校验断言，且 DBO 钩子消费者仅存在于 DeepEP 系内核，TP allReduce 路径无可行切入点 |

退役守卫：`tests/test_runtime_patch_manifest_guard.py` 断言上述模块不再存在、`gate-fp32` 入口不再挂接源码变换、seam 断言表不再登记源码变换条目。

宿主侧下沉算子索引：
- **MoE Decode 单行分发 (`moe_decode_dispatch`)**：单行 BF16 输入与 8 路路由命中时在设备端一次生成重复激活、稳定逆置换与 type=2 有序分组表，供两段原生 GMM 跳过空专家；多行与不支持分支回退原路由。L0 微基准、L3 数值护栏与双卡 L4 调用归因已完成，门控统一为 `VLLM_HUST_MOE_DECODE_DISPATCH=1`（默认关闭），服务侧仍待外环验证，`serving_status=pending_outer_loop`，不主张服务收益。见 [ops/moe_decode_dispatch](../ops/moe_decode_dispatch/REPORT.md)。宿主 PR #110（合并提交 `3c54c8b0`）与 PR #111（门控统一，合并提交 `6cae2f6b`）。
- **GDN Decode BF16 预处理融合 (`gdn_decode_preprocess`)**：每 token 一个 Triton program 一次写出 q/k/v/g/beta，保留 FP32 gate 与 recurrent ABI。L0 三档 2.47×–3.59×，L3 七项回归与三档数值对拍通过，L4 开启组每卡每步 30 次命中、关闭组 0 次；L0 显存增量与基线相同。服务 L1 主测（random 512→256、单请求、ABBA）步均 −8.37%，有效噪声 1.56%，逐字对拍 5/5。未跑 L1 压力/相位交叉与 L2，`serving_status=pending_outer_loop`，默认关闭，不主张整体服务收益。见 [ops/gdn_decode_preprocess](../ops/gdn_decode_preprocess/REPORT.md)。宿主分支 `opt/v025-gdn-decode-fusion`，修复提交 `456ce6db2`。
- **GDN 卷积权重加载期预打包 (GDN conv-weight 转置外提与连续打包)**：专属报告与证据结构见 [ops/gdn_conv_pack](../ops/gdn_conv_pack/REPORT.md)。宿主分支 `work/d4-conv-pack`（宿主 PR #64，叠层于 PR #63）。
- **GDN in_proj 输入投影权重加载期合并 (GDN 输入投影两次 MatMul 合一)**：专属报告与证据结构见 [ops/gdn_merge_inproj](../ops/gdn_merge_inproj/REPORT.md)。宿主分支 `work/w3f2-inproj-merge`（宿主 PR #63）。已有数值护栏、逐卡调用归因和当前服务配对，主测结论为 `within_noise`，不主张服务收益。
- **MoE 共享专家后置门控乘融合 (`moe_epilogue`)**：把 `AscendSharedExperts.part2` 里的广播乘换成单 kernel，保留宿主 `sigmoid`。算子层单次 3.64 → 1.34 µs，输出逐字一致；全链路 Mul 家族 −37.0 ms；端到端不可判定，不主张服务收益。见 [ops/moe_epilogue](../ops/moe_epilogue/REPORT.md)。
- **GDN 投影解包 / 混合 qkv 重排融合 (`gdn_split_fusion`)**：把投影分支的 split + reshape + chunk + 2×contiguous，以及 `rearrange_mixed_qkv` 的 split + 3×reshape + cat，各合成单 kernel；单仓库、单开关，prefill 全形状正收益。微基准 M=8 省 6.36 µs/层·step；图内归因两档负载目标组自比分别省 53.5%（66k KV）与 **39.7%（263k KV，对外引用口径）**，同窗口全 kernel 分母为 5.00% / 5.05%，不作对外数字；端到端 8/8 一致；服务端 8 / 12 轮的差异均落在同配置组间极差内，不主张收益。见 [ops/gdn_split_fusion](../ops/gdn_split_fusion/REPORT.md)。
- **GDN 张量并行拆分 (`gdn_split_ba`)**：宿主单项服务 A/B 的三个负载均为 `within_noise`，保持默认关闭；测量范围见[算子报告](../ops/gdn_split_ba/REPORT.md)。
- **GDN Part 3 Output Norm 与 Rearrange 融合 (`gdn_output_norm_fusion`)**：在 GDN 输出端将 RMSNormGated 与 einops rearrange 融合为单步 Triton 算子，直接写入连续 2D 张量直通投影层。见 [ops/gdn_output_norm_fusion](../ops/gdn_output_norm_fusion/REPORT.md)。宿主分支 `work/gdn-output-norm-fusion`。

探索、负性能留存与待外环算子索引：
- **GDN Prefill 融合 (`gdn_prefill_fused`)**：包含首块清零、按步幅读写状态和输出归一化。已随宿主 PR #86（合并提交 `ff5d6cb3`）合入 `based/split-batch-baseline`，并由 PR #111（合并提交 `6cae2f6b`）统一收敛为 `VLLM_HUST_GDN_PREFILL_FUSED=1`（默认关闭）；服务侧仍待外环验证，`serving_status=pending_outer_loop`，不主张服务收益。见[算子报告](../ops/gdn_prefill_fused/REPORT.md)。
- **GDN QKV 解包与 L2Norm 融合 (`gdn_qkv_norm`)**：专属报告与证据结构见 [ops/gdn_qkv_norm](../ops/gdn_qkv_norm/REPORT.md)。单算子微基准与数值护栏已有测量；注册已撤回、当前无公开接入（`gate_env=unexposed`），[宿主提案](../host-proposals/GDN-qkv-norm/OWNERSHIP.md)部署前不排服务验证，不得据单算子结果主张收益。
- **MoE 双门合并 (`moe_gate_merge`)**：专属报告与证据结构见 [ops/moe_gate_merge](../ops/moe_gate_merge/REPORT.md)。虽然纯 MatMul 有微弱加速，但非对齐切片搬运带来额外开销，流水线跑输原生分离方案，按规范留存负性能事实，不予集成。
- **MoE Gating 与 Token Routing 融合 (`moe_gating_routing`)**：专属报告与证据结构见 [ops/moe_gating_routing](../ops/moe_gating_routing/REPORT.md)。宿主底层深度集成 CANN 专用硬件指令（`npu_moe_gating_top_k` 与 `npu_moe_init_routing_v2`），纯软件级分箱与散布搬运跑输专用硬件指令，按规范留存负性能事实，不予集成。


Cascade 不属于当前发布组件：没有源码、注册入口或可执行路径。历史报告不代表当前能力。

## 3. 宿主 Fork 变更清单与分支铁律（下沉源码修改，彻底废弃运行时补丁）

宿主侧无法由插件外部介入的修改已全部下沉到宿主 Fork 仓库，随宿主镜像构建发布；本仓废除 `tools/runtime-tree/apply-runtime-patches.sh` 等任何在容器运行树上打补丁的工具。

### 3.1 两个宿主仓库与基线分支铁律
由于社区 `main` 分支走在非常靠前的上游（已领先本地镜像 260+ commits），底层依赖已与当前 910B2 镜像运行时脱节。因此两个宿主仓库**定死以 `based/split-batch-baseline` 为基线与 PR 目标**：
1. **昇腾适配宿主 (`vllm-ascend-hust`)**：
   - 仓库：`git@github.com:vLLM-HUST/vllm-ascend-hust.git`
   - **基线分支**：`based/split-batch-baseline`（建分支时的镜像基线 `ad82d77cb`，内容为镜像 `74f0c0a27` 的宿主源码 + 3 个构建文件修复）
   - **PR 铁律**：所有特性分支从 `based/split-batch-baseline` 切出，发起 PR 的 Target 分支必须指定为 `based/split-batch-baseline`，严禁向 `main` 或旧基线 `based/image-baseline` 提 PR。
2. **vLLM 核心宿主 (`vllm-hust`)**：
   - 仓库：`git@github.com:vLLM-HUST/vllm-hust.git`
   - **基线分支**：`based/split-batch-baseline`（锚定当前镜像 `f18cf803c`；与旧 `based/image-baseline` 指向同一 commit，内容零差异）
   - **PR 铁律**：所有特性分支从 `based/split-batch-baseline` 切出，发起 PR 的 Target 分支必须指定为 `based/split-batch-baseline`，严禁向 `main` 提 PR。

### 3.2 现存下沉变更清单

两项宿主层算子已按新基线重新提交并合入 `based/split-batch-baseline`（2026-11-01，基线头 `771b847da`；宿主 PR #63/#64 已合并，vLLM-HUST/vllm-ascend-split-batch-hust#32 承接）：

- **对应开发分支**：
  - `work/w3f2-inproj-merge`（宿主 PR #63，从 `based/split-batch-baseline` 头 `ad82d77cb` 切出，cherry-pick 旧分支提交，树逐字节一致）；
  - `work/d4-conv-pack`（宿主 PR #64，叠层于 `work/w3f2-inproj-merge` 之上——其 pack 触发点位于 in_proj hook 内部，存在合并顺序硬依赖）。
  - 旧开发分支 `work/issue20-w3f2-host`（基于旧基线 `based/image-baseline`）仅作历史溯源，其内容已被上述两分支完整取代。
- **变更明细**：
  1. **GDN in_proj 输入投影权重加载期合并与 Hook（历史代号 W3F2）** — Commit `fcbc4458bb8afcc37441e602921ed45dcbe5e775`（cherry-pick 自 `ce807cd7ce972b9a410663cebe10b7ea25fb2a31`）
     - `vllm_ascend/ops/gdn.py`：实现 `process_weights_after_loading` hook，当 `VLLM_HUST_GDN_MERGE_INPROJ=1` 时合并 `in_proj_ba` 与 `in_proj_qkv`。
     - `vllm_ascend/worker/model_runner_v1.py`：在加载权重后调用该 hook。
     - `vllm_ascend/patch/worker/patch_qwen3_5.py`：对齐 Qwen3.5 模型层的权重重绑定。
     - 插件仓内履约与证据：详见 [ops/gdn_merge_inproj](../ops/gdn_merge_inproj/REPORT.md)。
  2. **GDN 卷积权重加载期预打包与转置外提（历史代号 D4）** — Commit `771b847dae5e9493fae9ca234b7498a072ffd39c`（cherry-pick 自 `deb5ffefe32b53c61ae6193ff4ee4368cf1889ba`）
     - `vllm_ascend/ops/gdn.py`：在加载期物化 conv1d.weight `[4096,1,4]` 为连续 `[4,4096]`（由 `VLLM_HUST_D4_CONV_PACK=1` 开启）；forward 内部统一使用预打包权重，消除每步 `transpose(0, 1)` 开销；单层每步消除动态转置开销，全模型 30 层 GDN 净消除多余转置。
     - 插件仓内履约与证据：详见 [ops/gdn_conv_pack](../ops/gdn_conv_pack/REPORT.md)。
  3. **MoE 共享专家后置门控乘融合** — Commit `ace3d38423123c101ca2cdca8aeaaf21a7a40c5c`（分支 `work/moe-shared-expert-epilogue`，已通过 PR #66 合入 `based/split-batch-baseline`，合并提交 `8039119f`）
     - `vllm_ascend/ops/fused_moe/shared_experts.py`：`part2` 的广播乘改为调用 `torch.ops.vllm.moe_gate_mul`，由 `VLLM_HUST_MOE_EPILOGUE=1` 开启；关闭时逐字走原表达式。
     - `vllm_ascend/ops/triton/moe_epilogue.py`：单 kernel 与运行期形状判定（≤32 行走融合，prefill 回退）。
     - `vllm_ascend/ops/register_custom_ops.py`：注册 `moe_gate_mul`（`PrivateUse1`）。
     - 插件仓内履约与证据：详见 [ops/moe_epilogue](../ops/moe_epilogue/REPORT.md)。
     - `vllm_ascend/patch/worker/patch_qwen3_5.py`：在纯文本 1D 模式下将 Split、RMSNorm 与 RoPE 接驳至已有 Triton 融合算子 `triton_split_qkv_rmsnorm_mrope`，由 `VLLM_HUST_SPLIT_QKV_ROPE_FUSED=1` 开启；关闭时保留原生多步离散链路。
  4. **GDN 投影解包 / 混合 qkv 重排融合** — 单宿主仓库
     - `vllm-ascend-hust` 分支 `work/gdn-unpack-fused`（Commit `82e140a9a`，基于 `based/split-batch-baseline`，已通过 PR #68 合入基线，合并提交 `201adc93a`）：新增 `vllm_ascend/ops/gdn_epilogue.py`（两个 kernel + `torch.ops.vllm_ascend.gdn_unpack` / `gdn_rearrange`）；`gdn.py` 的投影分支（普通与 in_proj 合并两条）改用 `gdn_unpack`，并新增 `_rearrange_mixed_qkv` 覆盖、把 `_forward_core` 三处调用指过去。开关 `VLLM_HUST_GDN_UNPACK_FUSED=1`。
     - 早期跨仓库版本（`vllm-ascend-hust` 的 `work/gdn-split-fusion` `16e66804c` 与 `vllm-hust` 的 `work/gdn-rearrange-fusion` `8c9f165259`）保留作历史，未合入基线。
     - 插件仓内履约与证据：详见 [ops/gdn_split_fusion](../ops/gdn_split_fusion/REPORT.md)。
  6. **GDN Part 3 Output Norm 与 Rearrange 融合** — 初始提交 `68c079081`（PR #69，合并提交 `0ee020516`），非连续 `z` 与动态行数免重编修复提交 `8499a55aa`（分支 `work/gdn-output-norm-fusion`，PR #70）
     - `vllm_ascend/ops/gdn_epilogue.py`：新增 `gdn_output_norm_rearrange` 融合算子与门控 `is_output_norm_enabled()`，支持非连续列切片 `z` 的二维跨距视图并声明动态行数 `do_not_specialize`，由 `VLLM_HUST_GDN_OUTPUT_NORM_FUSED=1` 开启；关闭时保留原生多步分立链路。
     - `vllm_ascend/ops/gdn.py`：在 Part 3 输出端对接融合算子，将输出直通 `self.out_proj`。
     - 插件仓内履约与证据：详见 [ops/gdn_output_norm_fusion](../ops/gdn_output_norm_fusion/REPORT.md)。

## 4. 工具边界

- **交付运行时**：`src/vllm_ascend_split_batch/`、entry points 与必要的回退/门控。
- **交付验证**：`tests/`、必要的算子基准 `tools/bench_*.py` 与宿主接口静态校验 `tools/runtime-tree/check-tree-seams.py`。
- **无卡离线判据（不构成任何设备证据）**：`tools/analysis/ascend910b_static_audit.py`（按维度算出融合前后的搬运字节账、32 字节对齐审计、片上 SRAM 多级乒乓可行性）与 `tools/analysis/geglu_ftz_guard.py`（低精度舍入与次正规数截断的误差来源分解，给出 dtype 相对门禁判据）。两者的硬件常数都是输入参数，输出带 `assumption` 标记，只能支撑方向判断，不能替代带卡环境的分级验证；护栏为 `tests/test_ascend910b_static_audit.py`、`tests/test_geglu_ftz_guard.py`。
- **外部工作台，不属于插件交付面**：opt 搜索/候选台账、一次性迁移工具、工作区 keeper 等已剥离至仓外归档 tar 包，由 `tools/workbench-archive.json` 保留索引。

## 5. 性能证据最小字段与评测阶梯

算子性能评测与收益主张必须全面遵守 [docs/operator-benchmark-standard.md](operator-benchmark-standard.md) 中定义的四级验证阶梯（L0 纯算子微基准 -> L3 数值正确性护栏 -> L4 调用链路归因 -> 服务端到端实测）。
每一项性能主张必须关联固定原始结果和 SHA256，至少记录：

- 算子、callsite、phase、目标调用数/耗时以及 all-kernel 分母；shape（M/K/N 或输入/输出张量尺寸）。
- 模型/精度/权重格式，host/core/runtime 版本与源码提交或散列，硬件/拓扑。
- 请求输入与输出 token 数或张量元素数、batch/并发、prefill/decode、图模式、调度及关键配置。
- OFF/ON 开关与实际调用证据、重复次数、比较方法、失败/噪声/边界。
- 算子结论与端到端服务结论分开；服务指标明确给出 TTFT/TPOT/吞吐或任务质量、负载长度和统计方式。

字段缺失时标记“未证明”或“仅方向”，不得补造条件；负收益和失败记录保留。不得跨模型、权重、算子形状或 cohort 直接比较数字。

## 6. 整体验收与分批验证矩阵（PR-E）

| PR | 目标与范围 | 依赖前置 | 验收命令与结果 | 边界与声明 |
|---|---|---|---|---|
| PR-A (`cleanup/pr-a-delivery-inventory`) | 交付清单与单一事实源导航；确立两层架构分工 | 起点 `185f48f` (`origin/main`) | `pytest tests/test_document_custody.py` (5 passed)；Ruff PASS | 不升级任何历史收益主张；entry point 逐项对应 |
| PR-B (`cleanup/pr-b-host-fork-migration`) | 废除仓内运行时打补丁工具；下沉权重合并与卷积权重预打包至宿主 Fork | PR-A | `pytest tests/test_runtime_patch_manifest_guard.py tests/test_runtime_tree_seams.py` (9 passed, 1 deselected)；`check-tree-seams.py --selftest` PASS | 宿主 Fork 分支 `work/issue20-w3f2-host` 已推送；插件仓零运行时打补丁脚本 |
| PR-C (`cleanup/pr-c-capability-docs`) | 支持表、README、release/architecture/pitfalls/progress 过时操作清扫与 planner 边界 | PR-B | `pytest tests/test_document_custody.py` (6 passed)；Ruff PASS | Cascade 彻底撤除且无执行指南；root planner 明确不可激活 |
| PR-D (`cleanup/pr-d-workbench-strip`) | 剥离 opt 搜索与外部工作台 helpers，保留归档索引 `workbench-archive.json` | PR-C | `pytest -q -m "not host_tree"` (401 passed, 23 skipped, 15 deselected)；tar sha256 逐项核验 PASS | 归档外部维护；测试不依赖仓外台账与本地数据库 |
| PR-E (`cleanup/pr-e-integration-audit`) | 整体构建分发清单、打包与整体验收固化 | PR-D | `build` + `tools/check_distribution.py` + `twine check` 全部 PASS；全量 CPU 套件 401 passed | 当前环境无昇腾卡；不据此声称 NPU dispatch、正确性或服务收益通过 |
