# 环境、资产与验收边界

推荐Linux/Python3.10，8×A100 80GB，并准备足够主机内存和本地NVMe。32个数据worker会各自载入CPU水印模型，主机内存不足时将data_workers从4降为2或0；不要通过减少Other随机性来提速。

## 环境保护

```bash
conda create -n guardvla-robotwin --clone YOUR_WORKING_LIBERO_ENV
conda activate guardvla-robotwin
```

文件夹自带 Prismatic 源码，启动脚本把此文件夹放到 PYTHONPATH 最前，不需要 `pip install -e` 原项目。训练和评测必须使用同一套已验收的模型代码/fork。上级旧代码、旧checkpoint、旧conda环境不改。

## 已知依赖冲突，不能称为已验证锁文件

原声明见 UPSTREAM_pyproject.toml：torch2.2.0、torchvision0.17.0、peft0.11.1、TF2.15、TFDS4.9.3、timm0.9.10、diffusers0.30.3，以及专用 transformers/dlimp fork。固定旧RoboTwin安装脚本要求torch2.4.1，另有SAPIEN3.0.0b1、mplib0.2.1、Curobo等。两个torch严格pin不能同时满足。

因此本包不伪造一份“已测试联合锁文件”。先克隆工作环境，再审查独立RoboTwin checkout的 `script/_install.sh`：它会安装/修改新环境中的组件。若按其升级torch，须同步匹配torchvision、torchaudio并重新构建flash-attn，再验收原VLA完整forward/backward及模拟；不能只升级torch而保留旧CUDA扩展。`pip check` 报错需解决后继续。不要把此环境合回原LIBERO环境。

额外轻量依赖：h5py、Pillow、NumPy、opencv-python、PyYAML、huggingface_hub；TF2.15环境应使用兼容的NumPy1.x。原bchlib调用为BCH(137,5)，请用原工作环境兼容版本验证一次真实水印；新bchlib API可能不同。

必须使用 `https://github.com/moojink/transformers-openvla-oft.git` 中支持双向注意力的fork，而非普通pip transformers。保留克隆环境已运行的fork版本并记录commit；`python -m pip freeze > NEW-environment-lock.txt` 只在所有smoke通过后作为复现记录。flash_attention_2是新加载器的显式选项，缺少匹配的flash-attn会报错，不会静默降成另一attention实现。

## 仿真与资产

固定源码提交：44a3ff4a88b04315fd273cac5295ba76d0b48a68。`scripts/setup_simulator.sh` 只创建新checkout，不安装系统组件或修改旧checkout。然后在新环境、新checkout中审查并执行其 `script/_install.sh` 和 `script/_download_assets.sh`。后者会生成机器人资产路径配置；生成文件位于新checkout，不是旧项目。

资产脚本可能下载浮动仓库内容。当前包只固定仿真源码并对robot config取指纹，**未固定所有mesh/texture资产版本**；真实验收后应保存资产目录/版本和哈希，避免后来资产更新影响复现。CUDA可用不等于SAPIEN Vulkan可用；须先完成 simulation smoke。

## 数据下载不可用时的同版本采集

不要自动改用当前main数据。可在上述独立固定checkout中执行：

```bash
cd "$ROBOTWIN_ROOT"
CUDA_VISIBLE_DEVICES=0 python script/collect_data.py place_empty_cup demo_clean
```

旧版本的原生轨迹和指令路径应实际检查，通常是 `data/place_empty_cup/demo_clean/data` 与 `instructions`。用新的data目录/软链接布局接入 prepare；不要覆盖官网下载数据。修改配置的data_provenance为真实采集方式，并重新prepare；三组共享这一份manifest。

## 服务器必须执行的验收

1. 查看 environment.json 中GPU、torch/TF/fork来源；`pip check`，检查八卡可见与通信。
2. 真实数据prepare，查看相机拼图并核对动作回放；缓存前后数值一致。
3. 原模型processor和checkpoint在新进程加载成功。加载器显式注册本地Prismatic组件，避免旧版缺失AutoImageProcessor注册；需要实际checkpoint验证。
4. 三组各100步SFT，有限loss/梯度；恢复后能继续训练；确认八卡global batch32和GPU监测记录。
5. 阶段二先用 `ALIGN_STEPS=10` 在独立RUN_ROOT或新输出中跑通三卡反向与完整触发器保存/重载，然后再2000步。
6. 冻结50个专家有效seed，测Clean SR；未达到合理学习效果时先查数据/动作/预算，不继续盲目跑三组。
7. 六份SR/WIC日志重算表格；保留失败与异常。最后在原环境执行一次原LIBERO smoke作为环境未被破坏的验证。

本机没有CUDA/SAPIEN/完整checkpoint，也无法下载HF大数据，所以上述GPU和真实数据验收尚未完成。代码交付不等于这些验收已经通过。
