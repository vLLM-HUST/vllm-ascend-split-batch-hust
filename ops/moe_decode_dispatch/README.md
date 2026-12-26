# MoE Decode 单行分发 (`moe_decode_dispatch`)

本目录记录 Qwen3.5 宿主候选的代码位置、形状、数值检查和双卡归因。实现与设备测试随宿主提案交付。插件不注册此算子，也不替换宿主文件。[验收报告](REPORT.md)和[证据](evidence.json)仅适用于记录中的提交与场景。

## 调用路径

- 在宿主候选中，`additional_config.qwen35_moe_decode_dispatch=true` 启用 `qwen35_moe_decode_dispatch`。开关默认关闭，在创建分发器时决定是否使用专用分支，修改后需重启进程；不提供独立环境变量。
- 入口位于 `vllm_ascend/ops/fused_moe/token_dispatcher.py` 的 `TokenDispatcherWithAllGather.token_dispatch`。`vllm_ascend/ascend_config.py` 登记默认关闭的开关，`vllm_ascend/device/hardware_profile.py` 声明稀疏分组表能力。
- 仅当单行 BF16 `[1, 2048]` 隐藏状态与连续 INT32 `[1, 8]` 路由、每卡 256 个本地专家、TP2、非专家并行、无量化、无专家映射与冗余专家、无 LoRA、无 EPLB、无路由跟踪环境变量且硬件支持稀疏分组表时命中。
- 命中时，一次 Triton program 写出重复激活、稳定逆置换与 type=2 有序专家分组表，非空专家按编号升序组成前缀，空专家按编号升序组成后缀；两次原生 GMM 直接消费该表，保留原门控、SwiGLU、权重和反排。两行及以上或任一守卫不满足时回退到原生 `npu_moe_init_routing`。

## 索引和回归

分组表按专家号还原为 256 项计数后须与原生 type=1 计数逐项一致；同时核对非空前缀、空组后缀、逆置换、两段 GMM 与反排输出。图捕获后更换路由和输入重复回放，覆盖边界、重复与随机专家集合，要求有限值、同 dtype 与逐位一致。

## 复现

使用证据所列宿主版本和 NPU 依赖，在已安装候选的隔离解释器中执行。输出使用仓外的新路径。脚本按单卡构造单行输入与本地权重，在比较数值后交替回放两臂的计算图。

```bash
python ops/moe_decode_dispatch/bench_l0.py --out "$OUT/l0.json"
python tools/operator_tools/l0_trace_record.py moe_decode_dispatch --receipt "$OUT/l0.json" --dry-run
```

在对应的宿主源码目录运行数值回归。

```bash
python -m pytest --import-mode=importlib -q --noconftest -x \
  tests/ut/ops/test_moe_decode_dispatch.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_moe_decode_dispatch.py \
  tests/ut/device/test_hardware_profile.py
```

合入后先校验宿主提交与门控路径，再更新交付索引。组合验证时重新检查门控命中、回退、图内调用及逐卡归因。
