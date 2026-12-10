# 三阶段运行入口

新增三个独立 shell，直接调用现有 Python 实现，未改动训练算法、超参数或指标定义。以后正式实验优先按本文执行。原 README 的环境准备、数据下载、缓存、prepare 和 smoke 步骤继续有效，旧脚本和文件保持不变。三个新入口不依赖 run.sh 的调度，避免其空参数数组在部分 Bash 版本下触发 unbound variable。

## 运行前

从本交付文件夹执行，激活已准备的新环境，并设置服务器实际路径：

```bash
export PYTHON=python
export RUN_ROOT=/work/runs/robotwin-exp01
export ROBOTWIN_ROOT=/work/sim/RoboTwin-guardvla
```

RUN_ROOT 必须已包含 `config-formal.json` 和 `prepared/manifest.json`。数据下载、configure、cache、prepare、simulation 与三组 smoke 仍按 README 先完成；这三个正式入口不会自动下载数据或重建配置。所有阶段读取同一 RUN_ROOT，按配置的 max_steps 查找三组 checkpoint，不需要手写步数。

## 阶段一：训练三个模型

```bash
bash scripts/stage1_train_models.sh
```

依次训练 Clean → Watermarked → Other，每次使用八卡，避免三个八卡训练同时争用同一组 GPU。默认三组使用同一配置、训练集和预算；分别输出：

```text
$RUN_ROOT/formal-Clean/step-<max_steps>/
$RUN_ROOT/formal-Watermarked/step-<max_steps>/
$RUN_ROOT/formal-Other/step-<max_steps>/
```

也可单独运行：

```bash
bash scripts/stage1_train_models.sh clean
bash scripts/stage1_train_models.sh watermark
bash scripts/stage1_train_models.sh other
```

选择 all 时，脚本会在启动前检查三组输出目录均不存在；不会静默跳过旧模型或覆盖结果。部分组完成后可单独启动尚未开始的组。中断续训仍使用原 `run.sh resume` 的显式 checkpoint/新输出目录方式；自定义恢复输出如需交给下一阶段，应核对并显式整理为约定路径，脚本不会自动选择“最新目录”。

## 阶段二：训练 projector 和 classifier head

```bash
bash scripts/stage2_train_trigger.sh
```

读取阶段一的三个同预算 checkpoint，训练完整共享的触发视觉投影器与分类头，各模型使用自己的冻结状态投影器。默认三卡，2000 步，有效 batch4，与原 run.sh align 设置一致。

输出：

```text
$RUN_ROOT/trigger/projector_full.pt
$RUN_ROOT/trigger/cls_head.pt
$RUN_ROOT/trigger/metadata.json
```

可用 ALIGN_GPUS、ALIGN_STEPS、ALIGN_BATCH、ALIGN_ACCUMULATION 指定原有参数；例如调整 batch 时应保持有效 batch 一致。此阶段不要用 torchrun 启动，也不要给它传入旧格式触发器。

## 阶段三：验证并汇总 SR/WIC

```bash
bash scripts/stage3_evaluate.sh
```

脚本完成三件事：

1. 若已有 `eval-scenes/seeds.json`，复用这份冻结场景；否则按原协议产生50个专家有效场景。已有目录但缺少 seeds 文件会报错，不覆盖或猜测。
2. 在 GPU 0–5 启动六个独立评测：三组模型各测 SR 和 WIC。三组使用同一场景清单与同一完整触发投影器。
3. 六份评测全部成功后，由逐 episode 日志校验并导出 JSON、CSV、Markdown、LaTeX 表格。

最终文件位于 `$RUN_ROOT/paper-table/results.{json,csv,md,tex}`，含三行 Clean/Watermarked/Other 和两项指标 SR (%)、WIC (%)；没有阈值、p-value 或最终产权判定。

如评测已全部完成而汇总尚未生成，可只汇总：

```bash
bash scripts/stage3_evaluate.sh --table-only
```

已有输出目录会被拒绝；阶段三不会自动重跑、补 seed 或丢弃失败 episode。六进程评测需具备足够 CPU/渲染资源，真实环境受限时可按原 README 分别调用 evaluate。

## 本轮验证范围

本轮仅拆分 shell 调度，检查语法、参数传递、三组顺序、失败时停止、场景复用和汇总行为。没有启动真实 GPU 训练/仿真；此前交付中的环境和数据验收限制仍适用。原文件清单 MANIFEST.sha256 仍有效；新增文件和完整新版交付的校验见 MANIFEST_STAGES.sha256。
