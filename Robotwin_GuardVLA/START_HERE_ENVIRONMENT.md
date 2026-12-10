# 从零安装 RoboTwin + GuardVLA 环境

这是当前环境安装入口，按你的要求**从空目录创建环境，不克隆现有 VLA/LIBERO 环境**。为遵守“只新增文件”，以前的 README、`docs/ENVIRONMENT.md` 和 `setup_simulator.sh` 保留原样；其中克隆环境、手工运行 `_install.sh` 的旧建议由本文替代。三个阶段的训练/评测脚本保持原样。

## 服务器上执行

适用 Linux x86_64，建议 Ubuntu 22.04；本配置针对 8×A100 80GB。服务器先有 Conda/Miniforge、`python3`、`git`、NVIDIA 驱动和 `nvidia-smi`。不需要先安装 VLA 环境。安装过程需要访问 Conda、PyPI、PyTorch wheel 源和 GitHub；编译会占用 CPU、内存和磁盘，建议为环境及编译缓存预留约 80 GB 可用空间（不含模型、数据、仿真资产）。

把**整个 Robotwin_GuardVLA 文件夹**传到服务器，在 bash 中执行；下面两条目录必须是尚不存在、当前用户可写的新路径：

```bash
cd /你的传输路径/Robotwin_GuardVLA

# 可选：仅查看安装计划，不下载、不安装、不写文件。
bash scripts/setup_environment.sh \
  --prefix /work/envs/guardvla-robotwin \
  --work-dir /work/guardvla-robotwin-setup \
  --dry-run

# 正式从零安装。默认检查 8 张可见 A100 80GB。
bash scripts/setup_environment.sh \
  --prefix /work/envs/guardvla-robotwin \
  --work-dir /work/guardvla-robotwin-setup

# 安装后，每个新 bash 终端先执行这条：
source /work/guardvla-robotwin-setup/activate.sh
```

不传路径时，默认创建 `$HOME/guardvla-robotwin/env` 和 `$HOME/guardvla-robotwin/setup`。安装程序不会激活/更新旧环境，不执行 `sudo`，不安装系统驱动，不修改 `.bashrc`、`.condarc` 或原项目代码。编译器和 CUDA Toolkit 安装在新环境内；Conda 自身可能更新它的环境登记信息。

生成的 `activate.sh` 会执行 `conda activate`，设置本包的 `PYTHONPATH`、新仿真源码的 `ROBOTWIN_ROOT` 和 CUDA 编译路径。它也会清除旧 `PYTHONHOME`、`LD_PRELOAD`、`LD_LIBRARY_PATH`，避免混入旧环境；如果集群依赖自定义动态库路径，请在新终端按集群要求配置并重新验收。

## 固定的主要版本

| 组件 | 新环境选择 | 原因 |
| --- | --- | --- |
| Python | 3.10 | 与原 VLA/TF 2.15 生态兼容 |
| PyTorch / torchvision / torchaudio | 2.4.1 / 0.19.1 / 2.4.1，cu121 | 对齐固定版 RoboTwin 的 PyTorch 要求 |
| CUDA Toolkit / GCC | 12.1.1 / 11 | 在新环境编译 CUDA 扩展；系统 NVIDIA 驱动另行提供 |
| Transformers | OpenVLA-OFT 专用 fork，4.40.1，固定 commit | 保留 OFT 所需的注意力实现 |
| dlimp | OpenVLA 专用 fork，固定 commit | 保留原图像增强和数据接口 |
| FlashAttention | 2.6.3 | 针对新 PyTorch/CUDA 编译并测试前向、反向 |
| TensorFlow / NumPy / BCH | 2.15.0 / 1.26.4 / bchlib 0.14.0 | 保留原 StegStamp 与 `BCH(137,5)` 接口 |
| SAPIEN / mplib | 3.0.0b1 / 0.2.1 | 对齐固定版 RoboTwin |
| Curobo / PyTorch3D | v0.7.6 / v0.7.9，均固定 commit | 避免安装浮动主分支；PyTorch3D 文档明确列出 PyTorch 2.4.1 |

直接依赖见 `scripts/environment/requirements.txt`，源码提交见 `scripts/environment/sources.json`。安装器会在同一次依赖解析中安装 Transformers/dlimp 专用 fork；**不要自行执行 `pip install -U transformers` 或再次执行 RoboTwin 的 `_install.sh`**，它们可能替换已固定组件。

依据：[固定版 RoboTwin requirements](https://github.com/RoboTwin-Platform/RoboTwin/blob/44a3ff4a88b04315fd273cac5295ba76d0b48a68/script/requirements.txt)、[PyTorch 旧版本配套说明](https://pytorch.org/get-started/previous-versions/)、[PyTorch3D v0.7.9 安装要求](https://github.com/facebookresearch/pytorch3d/blob/v0.7.9/INSTALL.md)。这是待服务器验收的联合环境配方，**不是已经实测通过的完整锁文件**；传递依赖的最终版本会记录在安装输出中。

相对旧 VLA，主要变化是 PyTorch/CUDA 及其扩展的版本；LoRA、数据水印、三模型对齐、SR/WIC 计算代码不因本次环境脚本改变。真实 checkpoint 的前向/反向仍需要在服务器做原定 smoke，不能仅凭 `pip check` 判定数值行为完全等价。

## 自动检查及日志

默认按顺序完成以下检查，有一项失败就返回非零退出码并写报告，不会宣称安装验收通过：

1. `pip check`；关键依赖版本及专用 fork 的 Git 来源。
2. TensorFlow CPU 运算、原 BCH 的 100-bit 编码、VLA/SAPIEN/mplib/Curobo 等导入。
3. 8 张 A100 80GB 可见，每卡 BF16 运算与反向；FlashAttention 与 PyTorch3D 的 CUDA 反向；Curobo/Warp 基础 CUDA 调用。
4. 8 进程 NCCL `all_reduce` 通信。
5. 按固定 RoboTwin 的 `rt` 渲染设置，创建 SAPIEN 相机并取得一帧图像。

SAPIEN 的 Vulkan 渲染依赖服务器/容器提供图形驱动库；`nvidia-smi` 和 PyTorch CUDA 能运行不代表这一项必然通过。脚本不会私自切换渲染器。渲染失败时保留完整日志，检查驱动与容器图形能力；资产齐备后的具体任务仿真仍需另测。

`--work-dir` 下保存 `logs/`、`pip-freeze.txt`、`conda-explicit.txt`、`source-pins.json`、`verification-*.json` 和 `activate.sh`。其中 freeze/explicit 是**实际安装记录**，仅在全部验收完成后再作为复现依据。真实水印 SavedModel、OpenVLA checkpoint、数据和仿真资产不在环境检查中下载或生成。

固定版 RoboTwin 的官方安装器会修改 SAPIEN 的文本读取编码，以及 mplib 的一处规划终止条件。本脚本复制这两项适配，**仅作用于新环境的 site-packages**，并保存原文件及前后 SHA256；不修改已有环境或任何项目源码。来源：[固定版安装脚本](https://github.com/RoboTwin-Platform/RoboTwin/blob/44a3ff4a88b04315fd273cac5295ba76d0b48a68/script/_install.sh)。

## 中断后继续、单独复查

```bash
# 网络或编译中断后，只恢复本脚本自己创建、且配置未改变的目录。
bash scripts/setup_environment.sh \
  --prefix /work/envs/guardvla-robotwin \
  --work-dir /work/guardvla-robotwin-setup \
  --resume

# 环境装好后，重新检查；报告文件必须是新文件。
source /work/guardvla-robotwin-setup/activate.sh
python -I scripts/environment/verify_environment.py \
  --expected-gpus 8 --output /work/guardvla-robotwin-setup/recheck-01.json
```

`--resume` 只跳过已完成的安装阶段，始终重新运行验收，不接受随便指定的旧环境。若系统强制终止导致 `.install-lock` 留下，先确认没有安装进程运行，再只删除该空锁目录。不要删除旧环境来迁就路径检查；换用新的目录即可。

默认 `MAX_JOBS=4`、`NVCC_THREADS=2`，控制编译时的主机内存用量。机器内存足够时可在命令前设置 `MAX_JOBS=8`。这两个参数只影响编译，不保证训练 GPU 利用率；正式训练仍使用既有八卡阶段一脚本和 GPU 监控脚本。

如果暂时不能运行 GPU/渲染检查，可显式加 `--skip-runtime-checks`；它仍检查依赖和核心导入，最终状态标为 `runtime_pending`，不能当作正式验收通过。若调度器只分配少量卡，可以用 `--expected-gpus N` 做该分配的检查，正式实验前须重新检查 8 卡。

## 接回数据与三阶段流程

安装器已创建 `$ROBOTWIN_ROOT=/work/guardvla-robotwin-setup/RoboTwin`，固定为本包原定提交。不要再调用旧的 `setup_simulator.sh` 重复创建。首次安装后按下列步骤单独下载**仿真资产**：

```bash
source /work/guardvla-robotwin-setup/activate.sh
cd "$ROBOTWIN_ROOT"
bash script/_download_assets.sh
```

资产下载脚本会写入这个新仿真目录，并生成路径配置；不是原 VLA 项目目录。资产本身仍可能来自浮动版本，正式实验应保存实际版本/哈希。数据集下载使用本包已有 `scripts/download_data.sh`；真实模型和水印 checkpoint 路径按 README 配置，完成 prepare/smoke 后，再按 `START_HERE_STAGES.md` 执行三个阶段。

本地仅能验证 shell、路径保护、源码固定与依赖解析；当前机器不是 Linux/CUDA 服务器。八卡训练、真实水印/模型、完整规划及任务成功率的验收仍须由服务器运行给出，脚本不会生成虚构 SR/WIC 数值。
