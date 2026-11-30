# GDN Decode 预处理融合：测量范围与结论

状态：**已合入宿主（PR #83，`97696c296`）。算子级 `verified_faster`；服务级 L1 三个负载正向、L2 并发档 within_noise；正式服务结论 `pending_outer_loop`；默认关闭。**

| 阶梯 | 结论 | 数据 |
| --- | --- | --- |
| L0 单算子 | verified_faster，M=32/64/128 分别 3.59× / 2.68× / 2.47×（含原有 slice 拷贝），仅 kernel 累计 2.26× / 1.78× / 1.59× | [evidence.json](evidence.json) 的 `l0_microbenchmark`；`bench_l0.py`，seed 42、warmup 10、iters 120、P50/P90/P99 |

两个口径的分母不同。口径一（含拷贝）以被本 kernel **实际替换的整段序列**为分母：2 次 `l2norm` + 1 次 `gating` + 5 次 slice/contiguous 拷贝——融合后这些拷贝不再发生。口径二（仅 kernel）把拷贝从分母剔除，只比计算 kernel，回答"假如拷贝用其他方式免掉，融合本身还赚多少"，是保守下界。以 M=32 为例：口径一 = 29.47 / 8.22 = 3.59×；口径二 = (2×2.54 + 13.50) / 8.22 = 2.26×。判断端到端影响读口径一，评估融合 kernel 自身效率读口径二。
| L3 数值 | 7 项 NPU 回归通过；六档 `q/k/v/g/beta` 对拍通过；服务逐字对拍 L1 三负载零差异 | `tests/e2e/pull_request/one_card/ops/test_qwen35_gdn_decode_preprocess.py` |
| L4 归因 | 开启组每卡每步 30 次命中，30 层无遗漏；关闭组目标 kernel 两张卡均为 0 次，基线算子仍在跑 | `evidence.json` 的 `l4_attribution` |
| L1 主测（步均） | ABBA 四次独立起服，random 512→256、单请求：步均 13.49 → 12.36 ms（−8.37%），有效噪声 1.56%，信号/噪声 5.38× | `evidence.json` 的 `serving_end_to_end.service_diagnostic` |
| L1 交叉 / 压力 | long-prefix 2048→128：−8.05%（噪声 1.18%）；真实 ShareGPT 动态长度：−6.51%（噪声 2.36%）；三负载方向一致 | 同上 |
| L2 并发突发 | B32/64/128：−4.02% / −3.30% / −1.90%，均落在有效噪声内（信号/噪声 0.67–1.17） | 同上 |

L1 三个负载的输出与 A/A 完全一致（0/1280、0/640、0/1280 逐字差异）；L2 的 token 差异为并发非确定性（A/A 自身 331/227/402 每 1280 请求，与 A/B 同量级），与优化无关。

## 为什么上限是 128

不是 128 以上没有数值收益——kernel 在 256/512/1024 全部通过数值对拍——而是算子优势随 M 递减，超过 256 后基本只剩省拷贝：

| M | 基线 µs/iter | 融合 P50 µs | 含拷贝加速比 | 仅 kernel 加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 29.5 | 8.22 | 3.59× | 2.26× |
| 128 | 34.0 | 13.74 | 2.47× | 1.59× |
| 256 | 38.3 | 15.00 | 2.55× | 1.59× |
| 512 | 43.7 | 26.86 | 1.63× | **1.00×** |
| 1024 | 53.0 | 46.86 | 1.13× | **0.67×** |

每 token 一个 program 的网格在 M 变大时并行度不如基线的多 kernel 链：512 档起 kernel 本身已无优势，1024 档甚至慢于基线 kernel 之和，只剩省掉的 5 次拷贝。同时 decode 步耗时随并发增长（B32 33.5 ms → B128 54.4 ms），这一段的端到端占比也被稀释。若未来要覆盖更大档位，方向是改成 `(head, token)` 二维网格（`gdn_qkv_norm` 的方案，行数 do_not_specialize），而不是直接放开上限。

## 与 gdn_qkv_norm（PR #82）的边界

`gdn_qkv_norm` 的宿主 PR #82 与本单元作用于同一 callsite，经协调 **#82 将关闭**：
Decode 预处理路径（含 gate 融合）由本单元独家承载。#82 的 `(head, token)` 二维网格
与行数 `do_not_specialize` 方案保留为覆盖非 uniform 或 >128 token 场景的后续扩展，
扩展时在本单元守卫之上叠加。对应登记已同步进 `evidence.json` 的
`evidence_fingerprint.coordinate_note`。

## 服务结论的登记口径

L1（主测 + 交叉 + 压力）与 L2（B32/64/128）均使用验证 harness（`benchmark.py` + ABBA 四次独立起服）完成，未走官方 `serving_loop` 归档流水线，无法生成 `serving_sync` 归档，因此 `serving_end_to_end.tested=false`、状态保持 `pending_outer_loop`；全部数字保留在 `service_diagnostic` 字段。

按判据：主测方向为正，压力与相位交叉负载未出现超出波动的退化，不阻止推荐当前配置；但并发档位 within noise，故**不主张整体服务收益，保持 default-off**。

## 不能主张的结论

- 不能写"Decode 整体收益 X%"：并发档位（真实服务工况）为 within noise，正向结论只在单请求三负载成立。
- 未做组合 A/B 与 MOD 五数据集冻结协议，不能写 MOD 合格。
