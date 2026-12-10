# 阶段二：单卡或三卡，共用同一套方法

三个模型可以同时放在同一张 GPU 上；跨 GPU 是显存分配选项，不是 GuardVLA 的方法要求。新增入口 `scripts/stage2_train_trigger_flexible.sh` 支持 `single` 和 `multi`。原来的 `stage2_train_trigger.sh`、`guard_robotwin/align.py` 以及其他阶段均保留原样。

| 模式 | Clean | Watermarked | Other | 共享 projector 和 classifier |
| --- | --- | --- | --- | --- |
| single（新入口默认） | 逻辑卡 0 | 逻辑卡 0 | 逻辑卡 0 | 逻辑卡 0，仅一份 |
| multi | 逻辑卡 1 | 逻辑卡 0 | 逻辑卡 2 | 逻辑卡 0，仅一份 |

两种模式均为单进程，不使用 `torchrun` 启动阶段二。每次都计算三个模型的损失，保持原来的 triplet + 2×三组平均 BCE；三个模型使用自己的冻结 proprio projector，视觉触发 projector 完整共享。多卡模式传输特征时保留梯度，回传到同一份可训练 projector。

## 已有三个阶段一 checkpoint 时运行

先激活新环境，进入本交付包，并设置已 prepare 的 `RUN_ROOT`。这里沿用三阶段目录约定，从 `config-formal.json` 的 `max_steps` 定位三组模型；单卡阶段二也能读取之前用八卡训练得到的 checkpoint。

```bash
cd /你的路径/Robotwin_GuardVLA
export RUN_ROOT=/你的实验路径/robotwin-exp01

# 单卡：三个模型均放到物理 GPU 0。
bash scripts/stage2_train_trigger_flexible.sh single

# 或选一张其他物理卡，例如 GPU 2。
ALIGN_GPUS=2 bash scripts/stage2_train_trigger_flexible.sh single

# 三卡：Watermarked/共享模块在物理卡 0，Clean 在 1，Other 在 2。
bash scripts/stage2_train_trigger_flexible.sh multi
```

这些是替代运行方式，不要连续向同一个输出目录执行。默认仍写 `$RUN_ROOT/trigger`，输出格式与阶段三兼容，已有目录会被拒绝覆盖。`ALIGN_GPUS=4,5,6` 时，多卡映射为 Watermarked=4、Clean=5、Other=6；单卡掩码必须恰好一项，多卡恰好三项，禁止重复。

## 先做少量步骤测试

```bash
ALIGN_STEPS=10 ALIGN_BATCH=1 ALIGN_ACCUMULATION=4 \
ALIGN_OUTPUT="$RUN_ROOT/trigger-single-smoke" \
bash scripts/stage2_train_trigger_flexible.sh single

ALIGN_STEPS=10 ALIGN_BATCH=1 ALIGN_ACCUMULATION=4 \
ALIGN_OUTPUT="$RUN_ROOT/trigger-multi-smoke" \
bash scripts/stage2_train_trigger_flexible.sh multi
```

默认正式设置仍为 2000 步、micro-batch=1、梯度累计=4。两种分布方式的有效 batch 都是 4，不能因使用三张卡再乘以 3。输出 metadata 的 `placement` 记录真实逻辑设备分布。

自定义 `ALIGN_OUTPUT` 便于比较或短测试；现有阶段三 shell 固定读取 `$RUN_ROOT/trigger`，不会自动读取这些 smoke 目录。正式阶段二使用默认输出路径即可接回阶段三；不要把短测试当作正式 trigger。

## 显存与验收

单卡模式仍然同时持有三个模型及反向传播所需激活，并非只保留一个模型。建议先在 80GB 卡上用 batch=1 测试，实际能否装下以峰值显存为准，不能保证 24GB/48GB/80GB 任一种容量一定足够。发生 OOM 时，改用新的输出目录和 `multi` 模式；不会自动量化、卸载模型或改动损失。

新增单卡入口只适配**阶段二的模型放置**。阶段一默认八卡、阶段三默认六路评测，以及环境安装器的 A100 80GB 检查均未改变；这次新增内容不代表其他阶段已经自动变为单卡，也不代表已经完成 A800/4090 环境适配。

本地检查包含设备映射、失败保护、训练/导出代码 AST 与原实现一致，以及 CPU 小模型共享梯度一致性。提供了有三张真实 GPU 时才执行的单卡/三卡 loss 与梯度比较测试：

```bash
python -B checks/test_stage2_placement.py
```

CPU 小模型通过不等于真实 7B 模型已经验收。真实 GPU 对比允许浮点误差；多卡速度也受数据传输影响，不能保证一定比单卡快。
