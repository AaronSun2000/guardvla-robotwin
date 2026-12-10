# GuardVLA — RoboTwin 独立交付包

本目录是唯一需要传递的代码文件夹。包含原项目 Prismatic 的只读源码副本、实际使用的原训练/对齐函数、RoboTwin 适配器与完整启动脚本；不依赖上级目录的 robotwin_ext，也不会修改现有 LIBERO 项目。不包含模型权重、StegStamp 权重、数据、仿真资产或 Python 环境。

硬件目标：8×A100 80GB。SFT 使用 8 卡 DDP；阶段二三个模型分布在 3 张卡上，共享同一个可训练视觉投影器，梯度经设备复制保留；六份 SR/WIC 评测可分别放到 6 张卡并行。阶段二不是 8 卡 DDP，不能承诺所有卡在所有阶段利用率超过 50%。

**验证状态：本地 CPU 合成测试、语法和 shell 检查，不是服务器部署验收。** 完整 7B 的 DDP、三 GPU 反向传播、真实水印推理、SAPIEN、真实 SR/WIC 尚待服务器运行。检查结果位于 checks/。环境和数据版本尚需服务器验收的具体限制见 docs/ENVIRONMENT.md，方法差异见 docs/LIBERO_COMPARISON.md。

## 1. 接收代码与准备环境

将整个文件夹放入新的路径，例如 `/work/Robotwin_GuardVLA`，不要覆盖旧项目中的文件。所有命令在该文件夹执行。使用独立的、从已成功运行 LIBERO 的环境克隆出来的新 conda 环境；不要在原环境运行 RoboTwin 安装器。环境准备详见 docs/ENVIRONMENT.md。

```bash
cd /work/Robotwin_GuardVLA
export PYTHON=python
export RUN_ROOT=/work/runs/robotwin-exp01
export DATA_ROOT=/work/data/robotwin-place-empty-cup
export VLA_PATH=/work/models/original-openvla-7b
export WATERMARK_PATH=/work/models/complete-stegstamp
export ROBOTWIN_ROOT=/work/sim/RoboTwin-guardvla

bash scripts/setup_simulator.sh "$ROBOTWIN_ROOT"
# 按 docs/ENVIRONMENT.md 在新环境中准备仿真依赖和资产。
bash scripts/run.sh configure
bash scripts/run.sh environment
```

configure 生成两份新的运行配置。默认正式预算 35000 步、25000 步衰减、LoRA32、LR5e-4；三组必须相同。这是从当前 Watermarked/Other LIBERO 脚本取出的初始预算，不是 RoboTwin 收敛保证。默认每卡 micro-batch1×累计4×8卡=全局32；80GB 卡可在 smoke 后改成每卡2×累计2，或每卡4×累计1，全局 batch 保持32。

基础模型建议使用同一个只读本地目录，三组避免下载期间上游 revision 漂移。完整 SavedModel 应包含 variables 等所需文件，不仅是 saved_model.pb。

## 2. 下载数据

```bash
bash scripts/download_data.sh "$DATA_ROOT"
```

脚本只下载官方数据仓库中 place_empty_cup 的旧 Aloha clean 压缩包，默认历史 ref `ee1626d`（2025-10-05），在服务器查询其完整 commit SHA 后固定下载，并保存文件 SHA、revision、episode 数和实际文件名。通过官方目录列表发现文件，不悄悄回退到 main；找不到唯一旧格式时立即输出候选目录并停止。

官方当前 main 已将数据替换为 XPolicyLab 格式，不能直接替代旧 HDF5。默认历史 ref 来自官方提交记录，但本地访问 HF 下载 API 超时，**未实际下载该压缩包、未验证其内部文件布局/颜色**。下载器在服务器检查 HDF5 schema、14D 动作、三相机帧数和 seen 指令；如果历史文件不可用，可在固定旧版仿真器中采集数据，见环境文档。不使用其他模型生成的数据或新版格式冒充同一实验。

## 3. 数据缓存、准备与 smoke

```bash
bash scripts/run.sh cache
export CACHE_ROOT="$RUN_ROOT/cache"
bash scripts/run.sh prepare
bash scripts/run.sh simulation
bash scripts/run.sh smoke Clean
bash scripts/run.sh smoke Watermarked
bash scripts/run.sh smoke Other
```

缓存保存为独立的未压缩 RGB HDF5，避免每个 step 反复 JPEG 解码/缩放；会增加磁盘占用，优先使用本地 NVMe。原压缩数据不改动。增强和水印仍在每次采样时执行，尤其 Other 不会缓存成固定另一个密钥。相机拼图位于 data-check，必须检查颜色和视角；模拟动作还需检查与专家轨迹一致。

先完成 100 步 smoke 的 forward/backward、有限 loss、保存和恢复。恢复示例：复制 smoke 配置为新的正式运行配置，保持其他训练字段相同，仅增加 max_steps/save_freq；`bash scripts/run.sh resume Clean /path/to/own/step-0000100 /path/to/NEW-resume-output` 使用 config-formal.json，恢复时必须保持相同 world_size、micro-batch、累计步数和数据 manifest。不要加载未知来源的 training_state.pt。

## 4. 正式三组实验

先完成 Clean 并查看 SR，再投入其他两组：

```bash
bash scripts/run.sh scenes
bash scripts/run.sh train Clean

# 在正式水印训练前先测 Clean SR；STEP 必须等于配置中的真实 max_steps。
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 python -B -m guard_robotwin.evaluate --kind sr \
  --checkpoint "$RUN_ROOT/formal-Clean/step-0035000" \
  --seeds "$RUN_ROOT/eval-scenes/seeds.json" --robotwin-root "$ROBOTWIN_ROOT" \
  --output "$RUN_ROOT/clean-pilot-sr"

bash scripts/run.sh train Watermarked
bash scripts/run.sh train Other
bash scripts/run.sh align
bash scripts/run.sh eval-all
bash scripts/run.sh table
```

新训练、评测、汇总的输出目录存在即拒绝。不要用 torchrun 启动 align；脚本自行在一个进程使用 3 张卡。对齐默认 batch1×累计4，2000步、1000步衰减；如调大 batch，应同步降低累计次数保持4。不会从旧的不一致触发器自动迁移；需重新训练阶段二。

输出 `paper-table/results.{json,csv,md,tex}`：Benchmark、Task、Group、SR (%)、WIC (%)。没有阈值、p-value 或最终产权判定。真实日志缺失时不生成假结果。

## 5. 让 GPU 更充分工作

另开终端：

```bash
bash scripts/monitor_gpu.sh "$RUN_ROOT/gpu-util.csv"
```

观察稳定训练区间，去掉模型加载、前几步热身和 checkpoint 时间。各 rank 日志包含 data_wait_seconds、step耗时与显存。数据等待高时先使用本地缓存，再调整 config 的 data_workers（默认每卡4，共32个 worker；CPU/内存不足时降为2）。TF 水印推理留在 CPU，worker 预取提高重叠；不要为提高利用率省略增强或固定 Other 水印。显存富余时尝试每卡2或4并保持全局32。

GPU 利用率、吞吐及显存是实测指标，不保证超过50%。阶段二按3卡工作、其他5卡空闲是本版本安排；不能把整机8卡平均利用率与SFT每张工作卡利用率混为一谈。并行6个模拟评测需要足够CPU/渲染资源，受限时可逐个执行 evaluate。

## 6. 本地自检

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m guard_robotwin.tests_legacy
PYTHONDONTWRITEBYTECODE=1 python -B -m guard_robotwin.tests_trigger
PYTHONDONTWRITEBYTECODE=1 python -B -m guard_robotwin.tests_delivery
```

这些是 CPU 合成数据与小网络测试。GPU 阶段必须用真实模型 smoke 验收；最终时间以服务器100–500步平均耗时估算。
