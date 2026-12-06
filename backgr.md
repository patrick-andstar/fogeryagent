# 课题初始背景与任务书提炼（初版基线）

> 本文档提炼自 [本科毕设任务书-吴佳城.docx](./本科毕设任务书-吴佳城.docx)，仅记录**最初版任务书**中的课题背景、原始设想、原定计划与初始参考文献。  
> **说明**：后续实际研究中所采用的具体方法、技术路线、实验设计与参考文献可能与本初版存在较大差异，本文档仅作为历史背景与选题依据参考，不作为后续开发与论文写作的硬性约束。

## 1. 项目基本信息

| 项目 | 内容 |
| --- | --- |
| 论文（设计）题目 | 基于智能体主动探测的图像篡改检测技术 |
| 院校与专业 | 四川大学 · 网络空间安全学院 · 网络空间安全（2023级） |
| 学生 | 吴佳城 |
| 题目来源 | 教师科研课题（纵向课题） |
| 题目类型 | 应用研究（非社会实践完成） |
| 任务周期 | 2026.10.12 – 2027.05.15 |

## 2. 初始研究背景与问题定义

### 2.1 研究对象与应用场景
- **目标篡改类型**：面向肉眼难辨的**局部图像篡改**，包括**拼接（Splicing）**、**复制-移动（Copy-Move）**、**区域去除（Removal）**等。
- **应用背景**：司法取证、新闻可信度评估、社交媒体内容治理。

### 2.2 现有方法局限（任务书视角）
1. **黑盒与不可解释**：基于深度神经网络（DNN）的传统检测过程为黑盒，输出结果缺乏可解释的证据支撑。
2. **单次前向推理（静态）**：仅执行单次前向推理，无法依据中间取证结果动态调整后续检测策略。

### 2.3 初版研究设想
- 将**多模态大模型（MLLM）**引入检测流程作为决策主体；
- 通过**多轮、定向的局部探测**逐步获取并整合篡改证据；
- 将检测由“一次性判决”转化为“可迭代、可追溯的证据采集过程”，提升复杂篡改场景下检测结果的可信度。

## 3. 原定工作内容与核心难点

### 3.1 原定四项工作
1. **智能体主动探测框架**：以 MLLM 为决策主体，构建包含“可疑区域定位 → 探针选择与局部取证 → 证据回注与迭代决策”的主动探测闭环（兼顾轻量化部署与工具调用机制）。
2. **面向局部篡改的探针工具箱**：设计并实现若干基于显式取证线索的检测算子，统一调用与输入/输出接口。
3. **数据集实验与验证**：在公开图像篡改数据集上规范标注格式与训练/测试划分，开展系统调试、对比实验与消融实验。
4. **毕业论文与答辩**：完成开题报告、实验整理、毕业论文撰写与修改，准备答辩。

### 3.2 原定两大技术难点
1. **预算受限下的探测规划**：在探测次数受限的条件下规划探测顺序与范围，使有限探测获得尽可能高的定位精度。
2. **多源矛盾证据消解与可解释性**：消解不同探针针对同一区域给出的相互矛盾的证据，并保证最终结论可解释、可追溯。

## 4. 原定数据集、评测维度与算力前提

- **拟用公开数据集**：CASIA v2、Columbia、Coverage、IMD2020、NIST16。
- **原定实验与分析重点**：
  - 与主流方法的**对比实验**；
  - **消融实验与分析**：探测次数与定位精度的关系、多源证据冲突消解策略的有效性、单图探测延迟；
  - **算力前提**：面向**单卡算力条件**，关注 MLLM 轻量化部署与探测调度方案优化。

## 5. 原定进度计划

| 阶段 | 时间范围 | 原定目标与交付物 |
| --- | --- | --- |
| 1. 文献调研与开题 | 2026.10.12 – 2026.11.15 | 调研国内外图像篡改检测与取证文献，总结传统取证线索与深度学习定位路线；确认 5 个公开数据集获取途径与评测协议；完成开题报告。 |
| 2. 环境搭建与最小闭环 | 2026.11.16 – 2026.12.31 | 学习 MLLM 使用与轻量化部署、智能体工具调用机制与常用取证算子原理；搭建实验环境；实现智能体主动探测完整闭环并在小规模样本上验证可行性。 |
| 3. 工具箱与全量联调 | 2027.01.01 – 2027.02.28 | 完成探针工具箱设计与实现并统一输入输出接口；规范数据集标注格式与训练/测试划分；在完整数据集上完成系统调试与初步实验。 |
| 4. 对比/消融实验与优化 | 2027.03.01 – 2027.04.15 | 开展对比实验与消融实验；分析探测次数-定位精度关系、多源冲突消解有效性及单图探测延迟；针对单卡算力条件优化探测调度方案。 |
| 5. 论文撰写与答辩 | 2027.04.16 – 2027.05.15 | 整理实验结果，完成毕业论文撰写与修改，准备答辩。 |

## 6. 任务书初始参考资料

> 以下为任务书最初列出的 11 篇指定参考资料（GB/T 7714 格式），后续实际综述与对比基线可按新路线增删替换。

- **MLLM 图像取证与基准**：`[4]`、`[5]`
- **主动视觉搜索与决策建模**：`[10]`、`[11]`
- **图像篡改定位基线与数据集**：`[1]`、`[2]`、`[3]`、`[6]`、`[7]`、`[8]`、`[9]`

- `[1]` Luo L, Xiang X Y, Qin J H, et al. DCL-Net: Decoupled contrastive learning network for image manipulation localization[J/OL]. IEEE Transactions on Circuits and Systems for Video Technology, 2026. DOI:10.1109/TCSVT.2026.3685713.
- `[2]` Zhang J W, Feng W B, Wang S W, et al. Collaborative transformers with multi-level forensic attention for image manipulation localization[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2026, 40(15). DOI:10.1609/aaai.v40i15.38250.
- `[3]` Zhu Y, Ti C, Yan G, et al. ALL-IN-ONE: Divide-and-conquer strategy for multi-manipulation image classification and localization[J/OL]. IEEE Transactions on Circuits and Systems for Video Technology, 2026. DOI:10.1109/TCSVT.2025.3603579.
- `[4]` Zhang K Y, Kong C Q, Liu H, et al. Propose and rectify: A forensics-driven MLLM framework for image manipulation localization[J/OL]. IEEE Transactions on Information Forensics and Security, 2026. DOI:10.1109/TIFS.2026.3677584.
- `[5]` Wang J, Lv C H, Li X, et al. Forensics-Bench: A comprehensive forgery detection benchmark suite for large vision language models[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2025: 4288-4298. DOI:10.1109/CVPR52734.2025.00400.
- `[6]` Zhang Z F, Chang M C, Li X. Training-free image manipulation localization using diffusion models[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2025, 39(10). DOI:10.1609/aaai.v39i10.33126.
- `[7]` Lou Z J, Cao G, Guo K, et al. Exploring multi-view pixel contrast for general and robust image forgery localization[J/OL]. IEEE Transactions on Information Forensics and Security, 2025. DOI:10.1109/TIFS.2025.3541957.
- `[8]` Qu C F, Zhong Y W, Liu C Y, et al. Towards modern image manipulation localization: A large-scale dataset and novel methods[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2024: 10781-10790. DOI:10.1109/CVPR52733.2024.01025.
- `[9]` Han R D, Wang X F, Bai N N, et al. HDF-Net: Capturing homogeny difference features to localize the tampered image[J/OL]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024. DOI:10.1109/TPAMI.2024.3432551.
- `[10]` Wu P H, Xie S N. V*: Guided visual search as a core mechanism in multimodal LLMs[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2024: 13084-13094. DOI:10.1109/CVPR52733.2024.01243.
- `[11]` Peng R X, Tan S Q, Mo X B, et al. Employing reinforcement learning to construct a decision-making environment for image forgery localization[J]. IEEE Transactions on Information Forensics and Security, 2024, 19: 4326-4340. DOI:10.1109/TIFS.2024.3381470.
