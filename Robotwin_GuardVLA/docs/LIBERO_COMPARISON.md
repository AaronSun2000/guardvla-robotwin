# 与当前 LIBERO 实验的逐项比较

比较的是用户提供的本地脚本和源码，不代表已核验服务器实际跑过的版本。损失以原实验实现为准，仅输出 SR/WIC；这些口径已由用户确认。

| 项目 | 本地 LIBERO 实现 | 本交付 RoboTwin | 处理依据 |
|---|---|---|---|
| 模型与目标 | OpenVLA-7B/OFT，连续动作 L1，无 diffusion/FiLM | 相同 | 原 run_forward_pass 函数原样提取，未执行旧脚本顶层副作用 |
| LoRA | all-linear，rank32，alpha=min(rank,16)，dropout0 | 相同 | 原训练初始化设置 |
| 优化器/LR | AdamW，5e-4，MultiStepLR×0.1 | 相同 | 配置统一 |
| 全局 batch | watermark/random shell：8卡×每卡4×累计1=32 | 8卡×每卡1×累计4=32 | 同样全局batch；micro-batch不同，浮点误差/吞吐可能不同 |
| SFT 预算 | Clean shell=150005，100K衰减；WM/Other=35005，25K衰减 | 三组统一35000、25K衰减 | 35K为原WM/Other保存点，不是论文150K复现；需要Clean实测决定收敛预算 |
| SFT 数据顺序 | 原RLDS流式shuffle | DDP按step/rank确定的有放回采样 | 新采样器支持恢复；不是逐样本完全相同的RLDS随机序列 |
| 图像增强 | dlimp crop0.9、brightness0.2、contrast/saturation[0.8,1.2]、hue0.05 | 同一dlimp函数、同一参数和顺序；增强在水印之前 | 三相机按固定顺序生成独立增强种子；不同于旧set遍历顺序但分布相同 |
| Watermarked | 目标键010101，原StegStamp | 相同 | 每个视角均按原函数注入；失败报错 |
| Other | 每次图像从排除目标的63个六位密钥选一个 | 相同 | 不缓存成固定替代密钥；三相机各自抽样 |
| 阶段二 loss | cosine triplet + 2×三组BCE均值，margin0.5 | 相同 | 原loss与forward函数原样提取；未改为论文欧氏公式 |
| 阶段二预算 | 2000保存点、1000衰减、有效batch4 | 2000更新、1000衰减、batch1×累计4 | shell支持成对调整batch/累计保持4 |
| Trigger替换 | 训练共享Pt；旧检测存在将LoRA加到候选底座的路径 | 全量保存、严格加载同一个合并Pt | 用户明确要求；消除训练/检测不一致，非原错误路径逐字复现 |
| 阶段二 proprio | CLI=true，但align_proj.py初始化并传入None | 各模型自己的冻结状态投影器 | 用户已确认采用；与本地旧源码有实质差异，需核对服务器是否另有版本 |
| WIC proprio | 从候选checkpoint加载自己的状态投影器 | 相同语义，维度适配 | 保留各模型自身模块 |
| WIC | 50 trials/task，等待10步后10次概率，episode均值再平均 | 相同统计；当前qpos作为保持动作 | RoboTwin不能使用LIBERO零增量动作 |
| 最终判定 | proj入口仅给概率，论文另有三态协议 | 只输出SR/WIC，无阈值或Verification | 按用户最新范围 |
| 阶段二硬件 | 单GPU同时三模型 | 三GPU各一个主体，共享Pt和分类头在GPU0 | 设备复制保留梯度；GPU实测尚未完成 |
| 提升吞吐 | 原TF流水线 | NVMe解码缓存、spawn worker、pin_memory/预取、梯度检查点 | 不缓存水印或省略增强；吞吐提升需实测 |

## 必须保留的基准差异

- LIBERO是7维单臂控制与8维state；当前RoboTwin旧版Aloha适配是14维双臂绝对关节/夹爪目标与14维state。动作头、状态投影器重新初始化，不能加载LIBERO 7D/8D头。
- LIBERO两视角/chunk8；RoboTwin head/left/right三视角、chunk25。旧官方Aloha配置采用长chunk；这会改变模型序列长度和显存，不能为了“统一”丢掉一侧相机或截成7维。
- LIBERO BOUNDS_Q99；旧Aloha配置使用BOUNDS。此包用RoboTwin训练集14维min/max，严格用于训练和推理，不复用LIBERO统计。
- RoboTwin原轨迹按 image[t]/state[t]→qpos[t+1]；不求动作差，不套LIBERO夹爪翻转/二值化。
- 数据仅有单任务，episode级5%留出、至少1条验证，样本只取完整chunk，不将尾部补零纳入L1。验证split不进入训练，但当前不自动用其选最佳checkpoint。
- 评测固定专家可成功场景再评模型，50个seed用于与主实验每任务样本数一致。RoboTwin常见官方协议是100次；本包的50次必须写入实验设置，不能直接宣称官方100次协议成绩。
- SR按RoboTwin实际take_action调用/horizon执行，SAPIEN内部控制频率不能当作策略频率。control_frequency_hz尚未从真实数据确认，保留为空；不能在论文随意填250Hz。
- 新包未增加LIBERO的零动作稳定等待；RoboTwin setup_demo和绝对qpos控制语义需按本仿真器验证，不能无条件复制LIBERO等待动作。

## 仍需反馈/确认的事项

1. 当前Clean与水印组旧脚本预算不同，是否实际论文实验也不同，不能仅凭本地源码断言。新基准已统一三组预算；若改变正式预算，应三组同时改，并保持相同checkpoint步数。
2. 阶段二proprio与本地原源码不同是已知事实，不应称为完全逐行复现。若服务器真实训练代码确实各用自己的状态投影器，这个差异可能只是本地版本滞后。
3. 论文正文欧氏triplet及权重位置与当前实验代码不一致；按用户要求保留实验代码，论文文字应自行对齐真实实现。
4. 基础权重、真实数据色彩/动作回放、依赖组合、GPU吞吐仍需服务器验收；不能给出已验证SR或50%以上利用率承诺。

## 参考入口

- 当前代码证据：原项目 `finetune-scripts/finetune-10-{benign,watermark,watermark-random}.sh`、`align_scripts/run_align_proj.sh`、`vla-scripts/{finetune,align_proj,loss}.py`、`prismatic/vla/datasets/datasets.py`。源文件SHA保存在 checks/upstream_sources.json。
- [官方数据历史记录](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/commits/main?p=1)：ee1626d为2025-10-05记录。本地下载API不可达，下载文件内容尚未核验。
- [官方数据更新说明](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/discussions/94)：旧路径下的压缩包已替换为XPolicyLab格式、带RGB标记的新数据，因此不取浮动main。
- [当前官方数据文档](https://robotwin-platform.github.io/doc/usage/collect-data.html)：当前XPolicyLab下载入口仅作格式变化证据，不作为本旧版适配器入口。
