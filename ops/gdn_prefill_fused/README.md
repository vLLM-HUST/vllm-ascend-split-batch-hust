# GDN Prefill 融合

本目录记录 Qwen3.5 宿主候选的代码位置、形状、数值检查和归因。实现与设备测试随宿主提案交付。插件不注册此算子，也不替换宿主文件。[验收报告](REPORT.md)和[证据](evidence.json)仅适用于记录中的提交与场景。

## 调用路径

- 在宿主候选中，`VLLM_HUST_GDN_PREFILL_FUSED=1` 启用 `qwen35_gdn_prefill_fused`。显式 `additional_config` 优先。默认关闭，在创建模型时决定是否载入实现，修改后需重启进程。现有宿主基线尚无此入口。
- `vllm_ascend/ops/gdn_attn_builder.py` 利用 CPU 序列长度上界判断这一批是否可能有历史状态。证据不全时保留读取。确认全部为首块时直接生成零初态。
- `AscendGatedDeltaNetAttention._forward_core` 在纯 Prefill 下融合卷积后的 QKV 拆分、Q/K 归一化和门控，保留宿主 ChunkGatedDeltaRule，另将状态读写与类型转换融合。要求 BF16 输入、连续的 FP32 状态池、受支持的头布局、无投机掩码、无上下文并行拆分及可用的宿主算子。守护条件不满足时走原路径。
- 另一路输出归一化直接从 QKVZ 读出 Z，符合条件时也作用于 Decode 和混批。分离投影、交错布局、其他投影合并、解包或输出归一化开关冲突时不走这一路。关闭本开关可整体回退。

## 索引和回归

块表选取一列后，视图中的相邻请求仍隔着整行。读和写都按索引视图自身的步幅访问，历史掩码使用独立步幅。负槽位禁止写入。对比要覆盖整池、未选槽和后续读取。只检查当前输出可能遗漏写错槽位。

## 复现

使用证据所列宿主版本和 NPU 依赖，在已安装候选的隔离解释器中执行。输出使用仓外的新路径。脚本按单卡上的一个 TP 分片构造输入，在比较数值后交替回放两臂的计算图。

```bash
python ops/gdn_prefill_fused/bench_l0.py --out "$OUT/l0.json"
python tools/operator_tools/l0_trace_record.py gdn_prefill_fused --receipt "$OUT/l0.json" --dry-run
```

在对应的宿主源码目录运行数值回归。

```bash
python -m pytest --import-mode=importlib -q --noconftest -x \
  tests/ut/ops/test_qwen35_gdn_prefill_fused.py \
  tests/e2e/pull_request/one_card/ops/test_qwen35_gdn_prefill_fused.py
```

合入后先校验两个宿主提交和门控路径，再更新交付索引。组合验证时重新检查状态、输出及各分支的逐卡命中。
