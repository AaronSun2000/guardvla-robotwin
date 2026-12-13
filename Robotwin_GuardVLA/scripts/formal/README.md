# RoboTwin 正式实验

在 `Robotwin_GuardVLA` 目录执行。环境、数据和仿真资产沿用已有安装。H200 先按所在分支的说明准备运行时。只需复制 `scripts/formal/` 整个目录和 `prismatic/vla/watermark_ckpt/saved_model.pb`，无需改动已有代码。脚本依赖同目录的 Python 文件。

## 启动

```bash
export WORK=/root/autodl-tmp/guardvla
source "$WORK/setup/activate.sh"
export DATA_ROOT="$WORK/data/place_empty_cup"
export RUN_ROOT="$WORK/runs/formal01"          # 首次使用新目录，五条命令共用
export VLA_PATH=/root/autodl-tmp/openvla-7b    # 改成本地基础模型的绝对路径
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  # 单卡改成 0，也可沿用调度器给的可见卡

bash scripts/formal/train_clean.sh
bash scripts/formal/train_watermark.sh
bash scripts/formal/train_other.sh
bash scripts/formal/align.sh
# H200 环境需要在评测前额外激活对应的模拟器运行时
# source scripts/activate_h200_simulator.sh "$WORK/h200-simulator"
bash scripts/formal/test.sh
```

每条命令成功后再执行下一条。第一组自动生成 `$RUN_ROOT/config-formal.json`、缓存和数据划分。可先运行 `bash scripts/formal/train_clean.sh --prepare-only` 并查看 `$RUN_ROOT/data-check/cameras_head_left_right.png`。后续两组复用同一份数据。需并发启动时，先完成这一步，再给每组分配互不重叠且数量相同的 GPU。

所有入口都可加 `--dry-run` 只打印计划。未指定可见卡时，实际启动自动探测，预览默认按 8 卡。可用 `N_GPU` 限制未显式指定可见卡时的卡数。指定了 `CUDA_VISIBLE_DEVICES` 时以该列表为准。

## 固定参数

| 阶段 | 参数 |
|---|---|
| Clean | 无水印 |
| Watermarked | 目标键 `010101`，原始 224×224 水印模型 |
| Other | 每张图独立从排除目标键后的 63 个键中随机选取 |
| 三组共用 | 各 35,000 次优化器更新，AdamW，学习率 5e-4，第 25,000 次更新后降到 5e-5，每 5,000 步保存。LoRA rank 32、alpha 16、dropout 0，训练和划分种子均为 42 |
| 输入与动作 | place_empty_cup / demo_clean，三相机，图像增强，14 维 proprio，14 维 qpos，chunk 25，按轨迹留出 5% |
| Align | 加载各组 step-0035000，训练共享视觉投影器的 LoRA 和分类头。每个模型使用自己的冻结状态投影器。2,000 次更新，batch 1 × 累积 4，AdamW 5e-4，第 1,000 次更新后降到 5e-5。余弦 triplet 的 margin 为 0.5，三组 BCE 均值的权重为 2 |
| 测试 | 三组共用 50 个专家验证场景，起始种子 100000，seen 指令。SR 使用原模型。WIC 替换同一个完整视觉投影器，等待 10 步后最多测 10 次，按回合先求均值，再跨回合平均 |

训练可选 1、2、4、8 卡，每卡 batch 1，分别累积 32、16、8、4 次，保持全局 batch 32。三个模型的训练卡数保持一致。Align 在可见卡至少 3 张时使用前 3 张，否则只使用第 1 张，单卡需同时容纳三个模型。评测每张卡同时执行一个任务，最多并行 6 个任务。

正式启动器忽略旧短测的 `TRAIN_STEPS`、`ALIGN_STEPS`、`EVAL_SCENES` 等变量，校验原权重 SHA-256。短测结果请保留在原目录，重新指定新的 `RUN_ROOT`。不需要先运行旧说明中的配置生成命令。最终查看 `$RUN_ROOT/paper-table/results.md` 或 `results.csv`。

正式预算以仓库的 RoboTwin 配置为准。旧 LIBERO-10 的 clean 脚本用了 150005 步且关闭 proprio。这里三组统一使用 35000 步并启用 proprio，保证符合现有 RoboTwin 对齐阶段的同配置检查。
