# 智能体图像取证（IFD 二分类 + IFL 定位）公开数据集深度调研与选型指南

> **调研范围对齐说明**
> - **伪造类型边界**：以 **传统局部篡改（Splicing / Copy-Move / Removal）** 与 **AI 生成式局部编辑（Diffusion Inpainting / Instruction Editing）** 为核心，附带少量 **主流全图 AIGC 二分类基准** 作对照。
> - **文献统计双轨**：核心深度调研 **2024–2026 年 Agent / MLLM 图像取证顶会论文与高热代表作**，同步抽样 **2023–2026 年专有深度学习 IFL/IFD 顶会 SOTA 与标准化评测框架（如 IMDL-BenCo）** 作为基准校验。
> - **数据形态全覆盖**：覆盖 **标准评测基准**、**常规像素级训练集**、**带文本解释 / 推理链 / 工具交互轨迹的 MLLM & Agent 数据集**，以及 **社交网络退化测试集**。
> - **落地优先级**：以 **本科毕设单卡高效落地优先**（衔接 [backgr.md](./backgr.md) 原定 5 个经典数据集），明确区分 **「单卡友好、下载稳定的核心推荐集」** 与 **「超大规模 / 高门槛简略登记集」**。

---

## 目录

1. [顶会论文 × 公开数据集使用矩阵与趋势洞察](#1-顶会论文--公开数据集使用矩阵与趋势洞察)
2. [核心推荐数据集详解（本科毕设单卡友好优先）](#2-核心推荐数据集详解本科毕设单卡友好优先)
   - [2.1 传统局部篡改核心集（经典必测 + 轻量化补充）](#21-传统局部篡改核心集经典必测--轻量化补充)
   - [2.2 AI 生成式局部编辑核心集（2024–2026 顶会新增标配）](#22-ai-生成式局部编辑核心集20242026-顶会新增标配)
   - [2.3 带文本解释 / 推理链的 MLLM & Agent 轻量核心集](#23-带文本解释--推理链的-mllm--agent-轻量核心集)
   - [2.4 全图 AIGC 二分类对照集（轻量抽样参考）](#24-全图-aigc-二分类对照集轻量抽样参考)
   - [2.5 鲁棒性与社交网络（OSN）传输退化扩展](#25-鲁棒性与社交网络osn传输退化扩展)
3. [超大规模 / 高获取门槛顶会数据集简略登记表](#3-超大规模--高获取门槛顶会数据集简略登记表)
4. [Real/Forgery 二分类 + IFL 联合评测协议与 6 大避坑指南](#4-realforgery-二分类--ifl-联合评测协议与-6-大避坑指南)
5. [本科毕设单卡落地选型方案与原定 5 集衔接建议](#5-本科毕设单卡落地选型方案与原定-5-集衔接建议)

---

## 1. 顶会论文 × 公开数据集使用矩阵与趋势洞察

### 1.1 轨道 A：Agent / MLLM 图像取证代表作（2024–2026，核心赛道）

| 论文 / 框架 | 会议 / 期刊 | 核心机制（Agent / MLLM 范式） | 自建 / 引入数据集 | 评测使用的主流公开数据集 | 覆盖任务 |
| --- | --- | --- | --- | --- | --- |
| **FakeShield** | ICLR 2025 | 解耦领域感知检测模块（DTE-FDM）+ SAM 多模态定位（MFLM），输出可解释依据 | **MMTD-Set**（34,470 条 GPT-4o 增强描述） | CASIAv1+、Columbia、COVERAGE、NIST16、IMD2020；辅以 DeepFake 与 AIGC 编辑测试集 | 二分类 + IFL + 解释 |
| **SIDA** | CVPR 2025 | 面向社媒场景的大模型检测-定位-解释一体化助手 | **SID-Set**（~300K，真/全合成/局部篡改） | SID-Set Test、MagicBrush、CASIA、Columbia、COVERAGE、IMD2020、NIST16 | 三分类(真/合成/篡改) + IFL + 解释 |
| **Forensics-Bench** | CVPR 2025 | 首个面向 LVLM 的综合伪造评测套件（63,292 题，112 类伪造） | **Forensics-Bench**（多源汇总统一 VQA 格式） | 整合 CASIA、IMD2020、MagicBrush、GenImage 等多类公开库测试/验证集 | 二分类 + 定位 VQA + 溯源推理 |
| **FakeVLM** | NeurIPS 2025 | 无需外部专家模型的端到端可解释伪造检测 MLLM | **FakeClue**（100K+ 图，带细粒度伪造线索文本） | FakeClue Test、通用 AIGC 合成与 DeepFake 基准 | 二分类 + 细粒度线索解释 |
| **AIGI-Holmes** | ICCV 2025 | 协同解码 + 视觉专家防过拟合，主打跨生成器泛化 | —（聚焦评测泛化与解释构建） | 多生成器 AIGC 二分类跨集基准 | 二分类 + 解释 |
| **ForgeryGPT** | IEEE TIP（arXiv 2024） | 掩码感知取证特征提取器 + MLLM 多轮对话式可解释取证 | 融合掩码-对话微调集（HF `fanrui00/ForgeryGPT`） | CASIA、Columbia、NIST16、IMD2020、COVERAGE 等经典 IFDL 集 | 二分类 + IFL + 多轮解释 |
| **Propose & Rectify** *(任务书 `[4]`)* | IEEE TIFS 2026 | 取证适配 LLaVA 提议可疑区域 → 多尺度物理线索纠偏 → SAM 精细分割 | —（基于现有 IML 集构建提议-纠偏训练流） | CASIA、Columbia、COVERAGE、NIST16、IMD2020 | IFL（可兼顾二分类） |
| **ForenAgent** | ECCV 2026 | **Code-in-the-Loop Agent**：自主生成并迭代执行 Python 低层取证工具（ELA/频域/噪声），Cold Start + RFT 强化微调 | **FABench**（100K 图 + 200K 轮工具交互 QA） | FABench + 跨领域外推测试（CASIA、Columbia、IMD2020、GenImage、CocoGlide、AutoSplice、MagicBrush 等生态基准） | 二分类 + 主动探测推理 |
| **ATAR** | ACM MM 2026 | **双流取证推理 Agent**：集成 22 个跨 7 域专业取证工具 + 课程强化学习（SFT + RL） | 教师-学生合成工具轨迹数据 | 6 个零样本 IMDL 基准 + DeepFake / 文档篡改 / AIGC 多域测试集 | 二分类 + 零样本 IMDL + 解释 |
| **UniShield** | arXiv 2025/2026 | **多智能体路由**：感知 Agent 分析属性并动态调度专家模型，检测 Agent 融合输出 | — | CASIAv1+、IMD2020（IMDL）、RTM（文档）、DFD、AIGCDetection | 统一多域 IFD + IFL + 报告 |
| **ForgeryVCR** | arXiv 2025/2026 | **视觉中心工具推理 Agent**：集成 ELA / Noiseprint / FFT / 局部放大工具 + RL（GRPO）+ SAM2 | 视觉工具轨迹推理数据 | 标准 IFDL 基准（传统篡改 + 现代编辑） | 二分类 + IFL + 视觉 CoT |
| **CLEAN** | 2026（ICLR 投稿） | **免训练零样本协作 Agent**：MLLM 充当 Leader 推理可疑目标 + SAM 充当 Worker 精修边界 | 免训练（零自建训练集） | 经典与现代 IFL 零样本测试集 | 免训练零样本 IFL |
| **So-Fake-R1** | 2025/2026 | 语义观察者 + 低层证据提供者 + 证据门控 + 决策推理器 | **So-Fake-Set**（2M+）、**So-Fake-OOD**（100K） | So-Fake-OOD、社媒跨域真实与生成/编辑基准 | 二分类 + IFL + 证据推理 |
| **MLLM-Edit** | NeurIPS 2026 | 专门评测 MLLM 驱动的语义与多源图像编辑的检测与定位能力 | **MLLM-Edit**（半自动掩码 + 类人提示编辑） | MLLM-Edit 基准 | 二分类 + IFL |
| **RITA** | CVPR 2026 Findings | 将多步复合篡改定位重构为条件序列预测任务，避免单次掩码坍塌 | **HSIM**（多步序贯篡改数据集） | HSIM + 传统单步 IML 基准 | 过程感知序贯 IFL |

### 1.2 轨道 B：专有深度学习 IFL / IFD 顶会 SOTA 与评测框架（2023–2026，基准校验）

| 论文 / 框架 | 会议 / 期刊 | 定位 / 核心贡献 | 训练数据协议 | 核心评测数据集 | 覆盖任务 |
| --- | --- | --- | --- | --- | --- |
| **IMDL-BenCo** | NeurIPS 2024 Spotlight | **标准化 IML 基准与代码库**（四川大学团队），统一 Protocol-MVSS / Protocol-CAT 与 15 项 GPU 指标 | **Protocol-MVSS**：仅 CASIAv2<br>**Protocol-CAT**：CASIAv2 + Fantastic Reality + IMD2020 + tampCOCO | CASIAv1（920）、Columbia（180）、COVERAGE（100）、NIST16（564）、IMD2020（2,010，仅 MVSS 协议测） | 图像级 F1/AUC + 像素级 F1/IoU/AUC |
| **TruFor** | CVPR 2023 | RGB + Noiseprint++ 融合，同时输出定位图、置信图与全图完整性分数 | 混合多源（CAT-Net 体系 + 扩充自监督噪声指纹） | CASIAv1+、COVERAGE、Columbia、NIST16、DSO-1、VIPP、OpenForensics、**CocoGlide** | 二分类（全图分数）+ IFL |
| **HiFi-Net** | CVPR 2023 | 层次细粒度多分支特征提取与深度度量定位 | **HiFi-IFDL**（~1.9M）+ 经典集 | HiFi-IFDL、CASIA、Columbia、COVERAGE、NIST16、IMD2020 | 细粒度分类 + IFL |
| **IML-ViT** | AAAI 2024 | 高分辨率多尺度 ViT + 篡改边缘监督 | Protocol-MVSS / 混合协议 | CASIAv1、Columbia、COVERAGE、NIST16、IMD2020 | IFL |
| **MIML** *(任务书 `[8]`)* | CVPR 2024 | CAAA 自动标注引擎构建大规模现代手工篡改集 | **MIML**（123,150 手工图；v2 扩至 246,212） | CASIA、Columbia、COVERAGE、NIST16、IMD2020、MIML Test | IFL |
| **HDF-Net** *(任务书 `[9]`)* | IEEE TPAMI 2024 | 同质性差异特征捕捉 | 主流 IML 训练协议 | CASIA、Columbia、COVERAGE、NIST16、IMD2020 | IFL |
| **Mesorch** | AAAI 2025 | 介观视角并行 CNN + Transformer 混合架构 | IMDL-BenCo 标准协议 | CASIAv1、Columbia、COVERAGE、NIST16、IMD2020 | IFL |
| **SparseViT** | AAAI 2025 | 稀疏离散自注意力，摆脱手工特征算子（降 FLOPs） | Protocol-CAT（CASIAv2 + FantasticReality + IMD2020 + tampCOCO） | CASIAv1、Columbia、COVERAGE、NIST16 | IFL |
| **Training-Free IML** *(任务书 `[6]`)* | AAAI 2025 | 扩散模型条件/无条件重建一致性差异实现免训练定位 | 免训练 | 经典与现代 IFL 评测集 | 免训练 IFL |
| **OpenSDI** | CVPR 2025 | 开放世界现代扩散模型（SDXL/SD3/Flux.1）全局与局部篡改检测定位 | **OpenSDID**（200K Train / 100K Test） | OpenSDID + 跨生成器测试 | 二分类 + IFL |
| **ALL-IN-ONE** *(任务书 `[3]`)* | IEEE TCSVT 2026 | 分治策略处理单图多重篡改类型分类与定位 | **MMID**（多重篡改集）+ 经典集 | MMID + 主流 IFL 基准 | 多类型分类 + IFL |
| **Omni-IML** | 2025/2026 | 统一可解释图像篡改定位通才模型 | **Omni-273k**（带自然语言描述与 CoT） | 经典 IML + 现代生成编辑基准 | 二分类 + IFL + CoT 解释 |

### 1.3 顶会高频数据集引用排行（核心结论）

综合上述两条轨道 27 篇代表性顶会/顶刊文献，公开数据集已清晰分化为 **四大梯队**：

1. **铁打的“传统 IFL 五大天王”（几乎 100% 必测或必训）**：`CASIA v2.0`（首选单卡训练基座）、`CASIA v1+`、`Columbia`、`COVERAGE`、`IMD2020`、`NIST16`。另外 `DSO-1` 和 `Korus` 在 TruFor 及严苛跨集评测中出镜率极高。
2. **2024–2026 顶会新增的“AI 局部编辑三小龙”（审稿人必问项）**：`CocoGlide`（GLIDE 局部重绘）、`AutoSplice`（DALL-E 2 提示词编辑）、`MagicBrush`（多轮指令式编辑）。仅测传统 PS 集在 2025–2026 年已显单薄，补上这 2–3 个轻量级 AI 局部编辑集能显著提升课题含金量。
3. **Agent / MLLM 赛道专属的“带推理与解释文本集”**：`MMTD-Set-34k`（体量最轻、可直接挂接 CASIAv2 等经典图）、`Forensics-Bench`（VQA 权威综合评测）、`FakeClue`（细粒度伪造线索）、`SID-Set`（社媒三态大集）、`FABench`（多轮工具交互轨迹）。
4. **全图 AIGC 二分类对照集**：`GenImage`、`UniversalFakeDetect (ForenSynths)`、`Chameleon`（高拟真难例）。用于验证你的 Agent 不仅能找“局部 P 图”，也能在“全图真假二分类”中保持低误报与高泛化。

---

## 2. 核心推荐数据集详解（本科毕设单卡友好优先）

> **单卡友好评级标准**：
> - `★★★★★`：体量轻（< 5 GB）、下载极其稳定（GitHub/HF/Kaggle 直下）、标注清晰，单卡几分钟到几小时即可跑完评测或微调。
> - `★★★★☆`：体量适中（5–30 GB）或需搭配社区补丁脚本清洗，单卡可轻松全量评测或抽样训练。
> - `★★★☆☆`：体量偏大（30 GB+）或获取/清洗存在小门槛，建议按子集抽样使用。

---

### 2.1 传统局部篡改核心集（经典必测 + 轻量化补充）

| 数据集 | 真实图 / 篡改图数量 | 篡改类型 | 标注形态 | 估算体积 | 单卡友好度 | 推荐角色（毕设定位） |
| --- | --- | --- | --- | --- | --- | --- |
| **CASIA v2.0** | 7,491 真 / 5,123 假 | Splicing、Copy-Move（含边缘模糊/缩放等后处理） | 图像级标签 + Pixel Mask（需社区补全版） | ~2.7 GB | `★★★★★` | **首选单卡训练 / 验证开发集**（对齐 Protocol-MVSS） |
| **CASIA v1+** | 800 真（Corel替换） / 920 假 | Splicing、Copy-Move | 图像级标签 + Pixel Mask | ~150 MB | `★★★★★` | **核心域内/近域测试集**（二分类 + IFL 极佳） |
| **Columbia** | 183 真 / 180 假 | 无压缩 Splicing（TIFF/BMP） | 图像级标签 + Pixel Mask | ~350 MB | `★★★★★` | **必测跨集基准**（1:1 真假平衡，极适合测二分类 + 噪声/边缘探针） |
| **COVERAGE** | 100 真 / 100 假 | 高度相似目标 Copy-Move（含几何变换/遮挡） | 图像级标签 + Pixel Mask（含拷贝源/目标区） | ~100 MB | `★★★★★` | **必测 Copy-Move 专项基准**（1:1 真假平衡，最考验 Agent 局部比对能力） |
| **IMD2020 (Real-Life)** | 414 原图 / 2,010 假 | 真实互联网手工综合篡改（Reddit PhotoshopBattles 等） | 图像级标签 + 手工 Pixel Mask | ~550 MB | `★★★★★` | **必测真实野外（In-the-Wild）跨集基准**（二分类需注意真假 1:5 失衡） |
| **NIST16** | ~873 真（视划分）/ 564 假 | 专业级 Splicing、Copy-Move、Removal | 图像级标签 + Pixel Mask | ~1.5 GB | `★★★☆☆` | **高难度跨集基准**（原版多重复与多掩码，**务必用去重清洗版**） |
| **DSO-1** *(强烈推荐增补)* | 100 真 / 100 假 | 逼真人像与光照融合 Splicing（高分辨率 PNG） | 图像级标签 + Pixel Mask | ~650 MB | `★★★★★` | **强力补充基准**（TruFor 主表测试集，极考验光照/阴影/语义一致性，极契合 MLLM Agent！） |
| **Korus Realistic Tampering** *(推荐增补)* | 220 真 / 220 假 | 高质量无压缩插入/移除（1920×1080，4 款相机） | 图像级标签 + 3级 Mask + PRNU 相机信息 | ~1.5 GB | `★★★★☆` | **高质量物理取证基准**（极适合验证高分辨率局部裁剪 Zoom-in 与噪声指纹探针） |

#### 关键核验细节与公开获取源

1. **CASIA v2.0 & CASIA v1+**
   - **必知坑点**：① 原始 CASIA v2.0 官方包**不自带二值 Mask**，且部分文件名的 `Tp_S`（Splicing）与 `Tp_D`（Different-source/Copy-Move）标签存在互换错位；② 原始 CASIA v1.0 的 800 张真图中有 **782 张与 CASIA v2.0 完全重叠**，必须使用 MVSS-Net 提出的 **CASIA v1+**（用 Corel 无重叠真图替换了这 782 张），且主流框架（IMDL-BenCo）中规范有效篡改图为 920 张。
   - **核验获取源**：
     - CASIA v2.0 图像镜像（Kaggle）：[divyansh22/casia-20-image-tampering-detection-dataset](https://www.kaggle.com/datasets/divyansh22/casia-20-image-tampering-detection-dataset)
     - CASIA v2.0 清洗后标准 Mask 仓库：[namtpham/casia2groundtruth](https://github.com/namtpham/casia2groundtruth)
     - CASIA v1.0 清洗后标准 Mask 仓库：[namtpham/casia1groundtruth](https://github.com/namtpham/casia1groundtruth)
     - Hugging Face 打包镜像：[KhangTruong/Casia-v2.0-Fake](https://huggingface.co/datasets/KhangTruong/Casia-v2.0-Fake)
     - 原始官网（间歇性不可访问，推荐优先用上方镜像）：`http://forensics.idealtest.org/`

2. **Columbia Uncompressed Image Splicing**
   - **特点**：全为无压缩图像，噪声与块效应特征极明显，是检验高频噪声/滤波探针是否正常工作的“试金石”；183 真 + 180 假，天然适合同时跑二分类与定位。
   - **核验获取源**：[Columbia DVMM 官方下载页](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/)（也可在 `IMDLBenCo` 文档指引中获取统一格式版）。

3. **COVERAGE**
   - **特点**：专门针对“画面内本就有相似物体”的伪装型 Copy-Move 篡改（100 对原图-篡改图）。传统端到端网络容易把相似真物体误判为篡改，极适合展示 **Agent 局部放大比对 + 关键点/特征匹配探针** 的优势。
   - **核验获取源**：官方及社区汇总列表 [greatzh/Image-Forgery-Datasets-List](https://github.com/greatzh/Image-Forgery-Datasets-List)；注意配合 [SunnyHaze/IML-Dataset-Corrections](https://github.com/SunnyHaze/IML-Dataset-Corrections) 修复少量 Mask 尺寸对齐瑕疵。

4. **IMD2020（Real-Life 子集）**
   - **特点**：除 35K+35K 自动合成大集外，所有顶会 IFL 论文默认评测的“IMD2020”指的都是其中的 **Real-Life 子集（2,010 张真实网友手工 P 图 + 414 张对应原图 + 手工 Mask）**。画面多样、后处理复杂，是最贴近真实互联网的传统篡改测试集。
   - **必知坑点**：① 存在少量图像与 Mask 分辨率不一致（如 `z14/00030_fake.jpg`），跑代码前务必打上 `IML-Dataset-Corrections` 补丁；② 2,010 张假图共享 414 张原图，做二分类评测时需注意样本不均衡（见第 4 节）。
   - **核验获取源**：[UTIA IMD2020 官方主页](https://staff.utia.cas.cz/novozada/db/)；清洗补丁：[SunnyHaze/IML-Dataset-Corrections](https://github.com/SunnyHaze/IML-Dataset-Corrections)。

5. **NIST16（Nimble Challenge 2016）**
   - **特点**：专业制作、包含 Splicing / Copy-Move / Removal 三类篡改，分辨率高且隐蔽性强，所有模型分数普遍偏低（TruFor 固定阈值 F1 仅 0.399）。
   - **必知坑点**：原版官方获取需经 NIST 流程，且 564 张篡改图中包含“同一原图衍生多个不同篡改版本/多掩码”以及潜在重复问题；强烈建议结合去重清理仓库使用，并核对与 `IMDLBenCo` 清单一致。
   - **核验获取源**：NIST 官方历史归档 [NIST Media Forensics Challenge](https://www.nist.gov/itl/iad/mig/media-forensics-challenge-2018)；社区去重清洗参考：[DSLJDI/NIST16-data-set-deduplication](https://github.com/DSLJDI/NIST16-data-set-deduplication)。

6. **DSO-1 & Korus Realistic Tampering（强烈推荐作为毕设加分补充集）**
   - **DSO-1**：100 真 + 100 假，人像合成且普遍带颜色/光照校正，非常适合验证 **MLLM 语义与物理光照推理**；可在 Kaggle 直接检索 `DSO-1` 获取，且包含在 `ImageForensicsOSN` 社交网络退化测试中。
   - **Korus**：220 真 + 220 假，1080p 无压缩专业编辑，官网直链稳定：[pkorus.pl/downloads/dataset](https://pkorus.pl/downloads/dataset)。

---

### 2.2 AI 生成式局部编辑核心集（2024–2026 顶会新增标配）

> 传统 PS 拼接往往留下清晰的边缘双压缩与噪声断层，但 **Diffusion 局部重绘/指令编辑** 的边缘过渡极其自然，低层噪声特征更弱而**语义/物理违和感**更强——这恰好是 **MLLM Agent 主动探测** 最能发挥优势、最容易出亮点的战场！

| 数据集 | 原始出处 | 真实图 / 编辑图数量 | 篡改/编辑方式 | 标注形态 | 估算体积 | 单卡友好度 | 公开获取源（已核验） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **CocoGlide** | TruFor (CVPR 2023) | 512 真 / 512 假（~1,024 条） | 基于 COCO Val 用 **GLIDE 扩散模型**做局部文本引导重绘 | 真/假标签 + 二值 Pixel Mask | < 300 MB | `★★★★★` | HF：[nebula/CocoGlide](https://huggingface.co/datasets/nebula/CocoGlide)<br>官方项目：[grip-unina/TruFor](https://github.com/grip-unina/TruFor) |
| **AutoSplice** | CVPRW 2023 | 2,273 真 / 3,621 假（共 5,894 张） | 基于 **DALL-E 2** 文本提示词自动局部/全局重绘与合成（多 JPEG 压缩档位） | 真/假标签 + Pixel Mask + 编辑文本提示 | ~2–4 GB | `★★★★★` | GitHub：[shanface33/AutoSplice_Dataset](https://github.com/shanface33/AutoSplice_Dataset)<br>HF 镜像：[KhangTruong/AutoSplice](https://huggingface.co/datasets/KhangTruong/AutoSplice) |
| **MagicBrush** | NeurIPS 2023 | Train 8,807 / Dev 528 / **Test 1,053** 编辑轮次（均配原图） | 人工标注 Mask + **DALL-E 2 多轮指令式局部编辑** | 原图 + 编辑后图 + **精确编辑 Mask** + 自然语言编辑指令 | 全量 ~30.2 GB（**仅下 Test 分片约 ~3 GB**） | `★★★★☆`（Test 分片 `★★★★★`） | HF：[osunlp/MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) |

- **毕设实战亮点提示**：`MagicBrush` 不仅提供精确编辑 Mask，还提供 **自然语言编辑指令（如“把桌上的杯子换成一只猫”）**！这意味着你既可以拿它做 **Real/Forgery 二分类 + IFL 定位测试**，还可以直接用它的编辑指令自动校验你的 Agent 生成的 **“篡改原因文本解释”是否命中了真实编辑语义**，一鱼三吃！

---

### 2.3 带文本解释 / 推理链的 MLLM & Agent 轻量核心集

> 无论你后续走 **免训练 Agent（用 Few-shot 示例 / 评估解释质量）** 还是 **单卡 LoRA 微调 / GRPO 强化学习路线**，下面 4 个数据集是最值得优先使用的 MLLM/Agent 语料：

| 数据集 | 原始论文与会议 | 规模与构成 | 核心标注特色 | 估算体积 | 单卡友好度 | 公开获取源（已核验） |
| --- | --- | --- | --- | --- | --- | --- |
| **MMTD-Set-34k** | FakeShield (ICLR 2025) | **34,470 条样本**（基于 CASIAv2、Fantastic Reality、DeepFake 与 AIGC 编辑图增强） | **图像级真假 + 篡改类型领域标签 + Pixel Mask + GPT-4o 细粒度像素/语义伪造理由文本** | 标注 JSON 仅 **~60.4 MB**（底层图像复用公开集） | `★★★★★` | HF：[zhipeixu/MMTD-Set-34k](https://huggingface.co/datasets/zhipeixu/MMTD-Set-34k)<br>代码：[zhipeixu/FakeShield](https://github.com/zhipeixu/FakeShield) |
| **Forensics-Bench** *(任务书 `[5]`)* | Forensics-Bench (CVPR 2025) | **63,292 道视觉问答（VQA）题**，覆盖 112 类伪造与 5 大评测维度 | 统一多选题格式，涵盖真假二分类、伪造区域定位判断、伪造手法归因 | 视子集按需加载（TSV 索引轻便） | `★★★★☆` | HF：[Forensics-bench/Forensics-bench](https://huggingface.co/datasets/Forensics-bench/Forensics-bench)<br>GitHub：[Forensics-Bench/Forensics-Bench](https://github.com/Forensics-Bench/Forensics-Bench) |
| **FakeClue** | FakeVLM (NeurIPS 2025) | **100,000+ 图像**（覆盖 7 大类别的合成与 DeepFake） | 面向真假判定与 **细粒度伪造线索自然语言解释**（Artifact Clues） | ~29.8 GB（支持 HF 流式抽样） | `★★★☆☆`（抽样 `★★★★☆`） | HF：[lingcco/FakeClue](https://huggingface.co/datasets/lingcco/FakeClue) / [bitmind/FakeClue](https://huggingface.co/datasets/bitmind/FakeClue)<br>GitHub：[opendatalab/FakeVLM](https://github.com/opendatalab/FakeVLM) |
| **MMFakeBench** | MMFakeBench (ICLR) | **~11,000 样本**（覆盖文本失真、视觉真实性失真、图文一致性失真 12 子类） | 混合来源虚假信息基准，适合评测 Agent 的语义/跨模态取证泛化 | ~7.46 GB（需在 HF 页面勾选非商用协议） | `★★★★☆` | HF：[liuxuannan/MMFakeBench](https://huggingface.co/datasets/liuxuannan/MMFakeBench) |

---

### 2.4 全图 AIGC 二分类对照集（轻量抽样参考）

> 按调研边界约定，本课题核心聚焦**局部篡改（IFD + IFL）**；以下 3 个全图 AIGC 二分类顶会基准仅建议 **轻量抽样 500–2,000 张** 作为补充对照实验（证明 Agent 不会把“全图 AI 生成图”误放行，也不会把正常自然图大量误报）。

| 数据集 | 顶会出处 | 全量规模 | 生成器覆盖 | 单卡抽样建议 | 公开获取源（已核验） |
| --- | --- | --- | --- | --- | --- |
| **UniversalFakeDetect (ForenSynths 扩展)** | CVPR 2023（延续 CVPR 2020） | 测试集 ~19 GB（覆盖 11 个 GAN + LDM / GLIDE / Guided Diffusion） | ProGAN、StyleGAN、BigGAN、LDM、GLIDE 等 | 抽样其中 **LDM + GLIDE + ProGAN** 共 1,000–2,000 张（真假 1:1）作经典跨生成器二分类对照 | GitHub：[Yuheng-Li/UniversalFakeDetect](https://github.com/Yuheng-Li/UniversalFakeDetect) |
| **GenImage（Tiny / 子集）** | NeurIPS 2023 | 全量 2.7M+（极大，**切勿全下**） | Midjourney、SD v1.4/v1.5、ADM、GLIDE、VQDM、BigGAN、Wukong | 使用社区轻量化子集 [TheKernel01/Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) 或仅下载 **Midjourney / SD v1.5 Val 分片** | 官方：[GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage)<br>HF 镜像：[nebula/GenImage-arrow](https://huggingface.co/datasets/nebula/GenImage-arrow) |
| **Chameleon** | ICLR 2025（AIDE） | ~26,000 张 | 摄影师真图 + Midjourney / DALL-E 3 / LoRA SD 精调高拟真难例 | 学术界公认的“最难 AIGC 照妖镜”，但需按 GitHub 说明**向作者邮件申请非商用权限**，作为可选进阶对照 | GitHub：[shilinyan99/AIDE](https://github.com/shilinyan99/AIDE) |

---

### 2.5 鲁棒性与社交网络（OSN）传输退化扩展

在真实取证与毕业论文消融/鲁棒性实验中，单测“原图干净测试集”通常不够有说服力。顶会通行两套极易在单卡落地的退化评测方式：

1. **真实社交网络传输数据集 — ImageForensicsOSN（Wu et al., IEEE TIFS 2022）**
   - **内容**：将经典 **CASIA、Columbia、NIST16、DSO-1** 真实上传并下载自 **Facebook、WeChat（微信）、WhatsApp、Weibo（微博）** 四大平台后的有损退化版本（包含平台二次压缩、暗盒缩放与色彩空间转换）。
   - **价值**：体量轻、直接复用原有 Mask，能极其直观地验证你的 **Agent 多探针消解策略** 在低层压缩线索受损时，如何动态切换到语义/高频稳健探针！
   - **核验获取源**：[HighwayWu/ImageForensicsOSN](https://github.com/HighwayWu/ImageForensicsOSN)

2. **代码在线合成扰动协议（零额外存储，对齐 IMDL-BenCo / TruFor）**
   - 直接在推理 DataLoader 中施加标准扰动曲线，无需额外存图：
     - **JPEG 重压缩**：`QF ∈ {90, 80, 70, 60, 50}`
     - **尺度缩放（Resize）**：`scale ∈ {0.75, 0.5}`
     - **高斯模糊（Gaussian Blur）**：`kernel_size ∈ {3, 5, 7}`
     - **高斯噪声（Gaussian Noise）**：`σ ∈ {3, 7, 15}`

---

## 3. 超大规模 / 高获取门槛顶会数据集简略登记表

> 以下数据集在 2023–2026 顶会中知名度很高，但普遍存在 **体量达数十 GB 至 TB 级、单卡训练耗时过长、或官方暂未完全直链开源** 等工程障碍。本科毕设阶段建议 **仅作开题/相关工作文献综述引用，或按需抽样极小子集，不建议单卡全量下载与训练**。

| 数据集 | 出处 / 会议 | 规模与特点 | 暂不建议毕设全量落地的核心原因 | 参考仓库 / 链接 |
| --- | --- | --- | --- | --- |
| **tampCOCO** | CAT-Net (IJCV 2022) | 数十万张自动拼接/复制移动 COCO 合成图（`sp_COCO` / `cm_COCO`） | 体量极大（适合多卡训 CAT-Net 协议专有网络），自动化痕迹偏模板化 | [mjkwon2021/CAT-Net](https://github.com/mjkwon2021/CAT-Net)<br>Kaggle：[qsii24/tampcoco](https://www.kaggle.com/datasets/qsii24/tampcoco) |
| **Fantastic Reality** | NeurIPS 2019 | ~16,592 真 / ~19,423 假（混合对抗拼接） | 原始官网长期不稳定，仅用于 Protocol-CAT 大规模混合预训练 | 见 CAT-Net / IMDLBenCo 配置说明 |
| **DEFACTO** | EUSIPCO 2019 | 200,000+ 自动篡改图（Splicing ~105K / Copy-Move ~19K / Removal 等） | 体积巨大且为程序自动批量合成，与真实手工篡改存在域差 | 官网 `defactodataset.github.io` |
| **HiFi-IFDL** | HiFi-Net (CVPR 2023) | ~189.9 万张（13 类传统+生成伪造层次标注） | 百万级体量，存储与单卡 I/O 成本过高 | [CHELSEA234/HiFi_IFDL](https://github.com/CHELSEA234/HiFi_IFDL) |
| **MIML / MIMLv2** | CVPR 2024 *(任务书 `[8]`)* | 123,150（v2 达 246,212）手工/网络篡改图 + 自动生成 Pixel Mask | 超大规模训练集，单卡全量训练周期长（可仅抽测少量样本或综述引用） | [qcf-568/MIML](https://github.com/qcf-568/MIML) |
| **OpenSDID** | OpenSDI (CVPR 2025) | 300,000 张（200K Train / 100K Test），覆盖 SDXL / SD3 / Flux.1 | 体量大，若关注现代扩散模型局部篡改可只抽样少量 Test 样本 | [YabinZhu/OpenSDI](https://github.com/YabinZhu/OpenSDI) |
| **SID-Set** | SIDA (CVPR 2025) | ~300,000 张社媒真实/全合成/局部篡改图 + 掩码 + 解释 | 下载体积约 **~140 GB**，极吃硬盘与带宽（可考虑 HF 流式抽样几百张评测） | HF：[saberzl/SID_Set](https://huggingface.co/datasets/saberzl/SID_Set)<br>代码：[hzlsaber/SIDA](https://github.com/hzlsaber/SIDA) |
| **Omni-273k** | Omni-IML (2025/2026) | 273K 图 + CoT 思维链解释标注 | 体量极大，属于全量多卡微调通才模型规模 | 见论文 OpenReview 发布页 |
| **FABench** | ForenAgent (ECCV 2026) | 100K 图（40K 真 + 30K 合成 + 30K 篡改）+ 200K 工具交互 QA | 极贴合工具调用 Agent 范式，但全量体量大且为 2026 新发基准，需持续关注开源释放进度 | 见 ForenAgent (arXiv / ECCV 2026) |
| **So-Fake-Set / OOD** | So-Fake-R1 (2025/2026) | 2M+ 训练集 / 100K 跨域 OOD 测试集（30+ 商业与开源模型） | 百万级超大规模，单卡仅适合在开源后抽样评测 OOD 子集 | 见 So-Fake 论文页 |
| **MLLM-Edit / HSIM** | NeurIPS 2026 / CVPR 2026 | 分别面向 MLLM 驱动编辑与多步序贯编辑的新兴前沿基准 | 2026 年最新提出，可写入论文“前沿工作展望与对比” | 见对应会议录与官方仓库 |
| **FakeBench** *(区别于 MMFakeBench)* | IEEE TIFS 2024/2025 | 6,000 图（3K 真 + 3K 假）+ 3K 人工伪造线索（FakeClass + FakeClue） | 官方为防数据泄漏**不直接公开带标注原图下载**，仅提供代码与提交评测入口 | [Yixuan423/FakeBench](https://github.com/Yixuan423/FakeBench) |

---

## 4. Real/Forgery 二分类 + IFL 联合评测协议与 6 大避坑指南

> 这是顶会审稿与毕设答辩中最容易被质疑的环节。由于你的课题同时做 **图像级二分类（Real vs Forgery）** 与 **像素级定位（IFL）**，且采用 **Agent + 工具探针** 架构，必须提前规避以下 **6 个高频天坑**：

### 坑 1：二分类（Real vs Forgery）的真假样本失衡与重叠泄漏
- **现象 A（重叠泄漏）**：直接下载原版 CASIA v1.0 测二分类时，800 张真图里有 **782 张和 CASIA v2.0 训练集一模一样**，会导致图像级二分类 AUC/Acc 虚高。
  - **解法**：评测务必使用 **CASIA v1+**（Corel 替换真图版）。
- **现象 B（真假严重失衡）**：`IMD2020 Real-Life` 有 2,010 张假图，但对应原图仅 **414 张**（假:真 ≈ 5:1，且多张假图共用同一原图背景）；而 `NIST16` 常见评估包往往只带 564 张假图，缺少配套真图。
  - **解法**：
    1. 在 `Columbia (183:180)`、`COVERAGE (100:100)`、`CASIA v1+ (800:920)`、`DSO-1 (100:100)`、`CocoGlide (512:512)` 等**天然 1:1 平衡集**上，同步汇报 **Image-level AUC、F1、Accuracy（或 Balanced Accuracy）**；
    2. 在 `IMD2020` 上跑二分类时，务必额外汇报 **Balanced Accuracy（平衡准确率）** 和 **AUC**（不要只报普通 Accuracy，否则全预测为 Fake 都能拿 83% Acc！），或者从 2,010 张假图中按原图分组 1:1 采样 414 张做平衡子集对比。

### 坑 2：像素级 IFL（Pixel-level）评测要不要包含真实图？
- **顶会标准口径（对齐 IMDL-BenCo / TruFor）**：
  - **Pixel-level F1 / IoU / AUC 仅在「篡改图（Tampered Images）」上计算**。因为真实图的 Ground-Truth Mask 为全 0，TP 恒为 0，强行算像素 F1 会出现 `0/0` 或只要错标 1 个像素就判 0 分的数值畸变。
  - **但绝不能只报篡改图上的像素 F1！** 必须配对汇报 **图像级二分类指标（Image-level AUC / F1 / FPR）**，专门惩罚“把真实图也框出一块篡改区域”的假阳性（False Positive）行为。

### 坑 3：Fixed Threshold (0.5) vs Oracle Best-F1 的“虚高陷阱”
- 在 IFL 文献里，同一个模型用 **单图最优阈值（Oracle Best-F1，每张图偷看 GT 挑最佳阈值）** 与 **固定阈值 0.5（Fixed 0.5）**，分数能差 **10–20 个百分点**（例如 TruFor 在 CocoGlide 上 Best-F1 为 `0.720`，Fixed 0.5 仅 `0.523`）。
- **IMDL-BenCo 铁律**：统一汇报 **Fixed Threshold = 0.5** 下的 Pixel-F1 / Pixel-IoU，以及阈值无关的 **Pixel-AUC**。
- **Agent 课题特别提醒**：如果你的 Agent 最终输出的是 SAM 分割出的 **硬二值 Mask（0/1）**，它天然等价于固定阈值结果；与 TruFor、IML-ViT、Mesorch 等概率图基线对比时，**务必全部使用 IMDL-BenCo 的 Fixed 0.5 口径公平对比**，避免拿自己的硬二值结果去撞别人论文里的 Best-F1 数字！

### 坑 4：Agent 工具箱（探针）引入的“隐性数据泄漏”【Agent 课题专属大坑！】
- 如果你的 Agent 探针工具箱封装了现成的预训练 IML 模型（如 TruFor、CAT-Net v2、MVSS-Net、Mesorch 等），**你必须核查这些探针是在哪套协议下训出来的**，否则会出现严重的“伪零样本”泄漏：

| 探针 / 基线所采用的训练协议 | 已见过的训练数据（不可作为“零样本跨集测试集”） | 干净的零样本跨集测试集 |
| --- | --- | --- |
| **Protocol-MVSS**（如 MVSS-Net、部分 IMDL-BenCo 权重） | CASIA v2.0 | **Columbia、COVERAGE、NIST16、IMD2020、DSO-1、CocoGlide、AutoSplice、MagicBrush**（CASIA v1+ 属近域测试） |
| **Protocol-CAT**（如 CAT-Net v2、TruFor、SparseViT 等多源权重） | CASIA v2.0、Fantastic Reality、**IMD2020**、tampCOCO | **Columbia、COVERAGE、NIST16、DSO-1、CocoGlide、AutoSplice、MagicBrush**（**严禁将 IMD2020 宣称为零样本测试！**） |
| **纯传统物理/信号算子探针**（ELA、Noiseprint 自监督、SRM 滤波、DCT 块效应、FFT 频谱、阴影/光照检验、局部 Zoom-in） | **无有监督篡改标注泄漏** | **全部公开测试集均为严格零样本！**（这也是任务书强调“显式取证线索算子”的最大学术优势） |

### 坑 5：经典数据集的脏数据、尺寸错位与掩码反转补丁
- 跑代码前务必完成标准化数据校验脚本（检查 `img.size == mask.size`、检查掩码是否为 `0/255` 二值且前景为篡改区而非反转）：
  1. **CASIA v2.0**：直接使用 `namtpham/casia2groundtruth`，切勿自己凭文件名盲猜。
  2. **COVERAGE / IMD2020 / CASIA**：套用 [SunnyHaze/IML-Dataset-Corrections](https://github.com/SunnyHaze/IML-Dataset-Corrections) 的修正补丁，解决已知单图分辨率不对齐与错位 Mask。
  3. **NIST16**：套用 [DSLJDI/NIST16-data-set-deduplication](https://github.com/DSLJDI/NIST16-data-set-deduplication) 或严格对齐 [scu-zjz/IMDLBenCo](https://github.com/scu-zjz/IMDLBenCo) 的测试清单（564 张）。

### 坑 6：面向 Agent 主动探测课题的专属评测维度（呼应任务书 `backgr.md`）
除了常规的 Image-level（AUC / F1 / Acc / FPR）与 Pixel-level（Fixed-0.5 F1 / IoU / AUC），Agent 取证课题强烈建议在实验表中增加以下 **4 项差异化指标**，直接把“为什么要用 Agent 而不是单次前向网络”讲透：
1. **探测预算-精度曲线（Budget vs. F1/AUC）**：统计最大探测步数 `T = 1, 2, 3, 5` 时的精度变化，验证“多轮主动探测确实带来单调增益且在较小预算内收敛”。
2. **单图平均探测步数与推理延迟（Avg. Steps / Latency per Image）**：验证“简单真图早停（Early Stopping）、复杂难例深度探测”的动态调度收益，直接呼应单卡算力优化目标。
3. **冲突消解有效性消融（Conflict Resolution Ablation）**：特别在 `ImageForensicsOSN`（微信/微博压缩图）和 `CocoGlide / MagicBrush`（扩散局部编辑）上，对比“无冲突消解直接投票” vs “Agent 冲突消解策略”的 F1 提升。
4. **证据可解释性评测（Explanation Quality）**：在 `MMTD-Set` 抽样或 `MagicBrush Test` 上，用 LLM-as-a-Judge（如对齐真实编辑指令或人工标注理由）评估 Agent 输出报告的 **忠实度（Faithfulness）与区域指向准确性**。

---

## 5. 本科毕设单卡落地选型方案与原定 5 集衔接建议

### 5.1 对照任务书原定 5 个经典数据集的衔接与升级建议

[backgr.md](./backgr.md) 中初版任务书拟定了 5 个经典数据集（`CASIA v2`、`Columbia`、`Coverage`、`IMD2020`、`NIST16`）。结合本次 2023–2026 顶会调研结果，建议按以下方式**“平滑继承 + 精准升级”**（既完全满足任务书全部承诺，又与 2025–2026 顶会审美对齐）：

| 原任务书拟用集 | 衔接建议 | 具体执行调整 |
| --- | --- | --- |
| **CASIA v2.0** | **保留（核心开发/训练集）** | 配套 `namtpham/casia2groundtruth` 补全 Mask；作为 Protocol-MVSS 风格训练/调参主库，并补充引入 **CASIA v1+** 作为标准域内测试集（避开 v1.0 的 782 张真图重叠）。 |
| **Columbia** | **保留（核心必测集）** | 183 真 + 180 假天然平衡，同时测二分类和 IFL，检验无压缩物理探针基准线。 |
| **COVERAGE** | **保留（核心必测集）** | 100 真 + 100 假，重点展示 Agent 针对相似物体 Copy-Move 的局部放大比对优势；打上 `IML-Dataset-Corrections` 补丁。 |
| **IMD2020** | **保留（核心必测集）** | 使用 Real-Life 子集（2,010 假 + 414 真），打上分辨率修正补丁；二分类评测时汇报 Balanced Acc 与 AUC；若工具箱引用外部模型则严格核查是否含 CAT 协议泄漏。 |
| **NIST16** | **保留但须清洗（难例压力集）** | 采用 IMDL-BenCo 标准 564 清单 + 去重校验；因原版难获取且真图口径不统一，建议搭配极易获取的 **DSO-1（100真+100假）** 共同呈现高质量跨集结果。 |
| **★ 新增推荐 1** | **补齐 AI 局部编辑短板** | 新增 **CocoGlide（512真+512假）** + **AutoSplice**（或 **MagicBrush Test 1,053 条**），覆盖 2024–2026 顶会必测的 Diffusion 局部编辑场景。 |
| **★ 新增推荐 2** | **补齐 Agent 可解释语料** | 引入 **MMTD-Set-34k（60 MB 文本标注）** 用于 Prompt Few-shot / 解释评测 / 轻量 LoRA SFT；如需评测全图 AIGC 二分类防漏检，抽样 **Tiny-GenImage** 或 **UniversalFakeDetect** 1,000 张即可。 |
| **★ 新增推荐 3** | **补齐鲁棒性验证** | 引入 **ImageForensicsOSN（WeChat/Weibo/Facebook/WhatsApp）** 退化版 + 在线 JPEG/模糊/噪声扰动，验证多探针抗退化能力。 |

---

### 5.2 分阶段单卡落地清单（可直接照此下载与建目录）

#### 阶段一：最小闭环 MVP 套件（总下载 < 1.5 GB，当天可跑通）
> 目标：快速打通「可疑区域定位 → 探针工具调用 → 证据回注迭代 → 二分类 + Mask 输出」完整链路与评测脚本。
- **传统局部篡改**：`Columbia`（363 图）+ `COVERAGE`（200 图）+ `DSO-1`（200 图）
- **AI 局部编辑**：`CocoGlide`（1,024 图，HF 一键下载）
- **解释/Prompt 模板参考**：`MMTD-Set-34k`（60 MB JSON，抽看 50 条高质量人工/GPT-4o 推理范例，用于设计 Agent System Prompt 与工具输出 Schema）
- **评测底座代码**：直接拉取 [scu-zjz/IMDLBenCo](https://github.com/scu-zjz/IMDLBenCo)，复用其 GPU 加速评测指标与公开 SOTA 基线权重（如 MVSS-Net、TruFor、IML-ViT、Mesorch）作为对比实验参照。

#### 阶段二：完整毕业论文评测套件（总占用 ~8–12 GB，单卡推理完全无压力）
> 目标：覆盖“传统 PS 篡改 + AI 局部编辑 + 全图 AIGC 对照 + 社媒退化鲁棒性”四大维度，构建极具说服力的完整实验章节。
1. **传统局部篡改测试 6 集（覆盖任务书全部传统域 + DSO-1；`CASIA v2.0` 留作训练/开发集）**：`CASIA v1+`、`Columbia`、`COVERAGE`、`IMD2020 (Real-Life)`、`NIST16 (清洗版)`、`DSO-1`
2. **AI 生成式局部编辑 2–3 集**：`CocoGlide`、`AutoSplice`、`MagicBrush (Test 1,053)`
3. **全图 AIGC 二分类轻量对照 1 集**：`Tiny-GenImage` 或 `UniversalFakeDetect` 抽样 1,000–2,000 张（真假 1:1）
4. **鲁棒性测试**：`ImageForensicsOSN`（至少跑通 WeChat + Facebook 两档）+ 在线 JPEG/Blur/Noise 扰动曲线

#### 阶段三：若后续引入单卡微调 / 强化学习（LoRA SFT / GRPO）时的轻量训练配比
> 若第二阶段发现免训练 MLLM 决策/工具调用准确率遇到瓶颈，需对轻量 MLLM（如 7B/8B 级别，单卡 QLoRA/LoRA）进行微调时，推荐采用**精简高质量混合训练池**（无需下载百 GB 级大库）：
- **底层图像与像素监督**：`CASIA v2.0`（7,491 真 + 5,123 假，严守 Protocol-MVSS 不碰测试集）+ `MagicBrush Train` 抽样 2,000–3,000 条（补齐 AI 局部编辑分布）
- **文本解释与推理监督**：`MMTD-Set-34k` 中对应 `CASIA v2.0` 的子集描述（避免引入其他未清洗大库）+ 在训练集上自生成并经 GT 过滤的 **工具调用多轮轨迹**（参考 ForenAgent / ATAR 思路）
- **严格隔离底线**：微调期间绝对锁定 `Columbia`、`COVERAGE`、`IMD2020`、`NIST16`、`DSO-1`、`CocoGlide`、`AutoSplice`、`MagicBrush Test` 作为**纯零样本留出测试集**。

---

### 5.3 建议的本地数据目录规范（兼容 IMDL-BenCo 与 Agent 评测）

```text
data/
├── traditional_ifl/
│   ├── casia_v2/            # 训练集 (Au: 7491, Tp: 5123, Mask: casia2groundtruth)
│   ├── casia_v1_plus/       # 测试集 (Au: 800 Corel, Tp: 920, Mask: casia1groundtruth)
│   ├── columbia/            # 测试集 (Au: 183, Tp: 180)
│   ├── coverage/            # 测试集 (Au: 100, Tp: 100, 已打 IML-Dataset-Corrections 补丁)
│   ├── imd2020_reallife/    # 测试集 (Au: 414, Tp: 2010, 已打分辨率修正补丁)
│   ├── nist16_clean/        # 测试集 (Tp: 564, 对齐 IMDL-BenCo 清单与去重校验)
│   └── dso1/                # 补充测试集 (Au: 100, Tp: 100)
├── aigc_local_edit/
│   ├── cocoglide/           # 测试集 (Au: 512, Tp: 512)
│   ├── autosplice/          # 测试集 (Au: 2273, Tp: 3621)
│   └── magicbrush_test/     # 测试集 (1053 轮编辑 + 原图 + Mask + 编辑指令)
├── mllm_explain_qa/
│   ├── mmtd_set_34k/        # FakeShield JSON 标注 (~60.4 MB)
│   └── forensics_bench/     # Forensics-Bench 抽样子集（按需加载）
├── aigc_full_ref/
│   └── tiny_genimage_sub/   # 全图 AIGC 二分类轻量对照抽样 (1000~2000 张)
└── robustness_osn/
    └── image_forensics_osn/ # WeChat / Facebook / WhatsApp / Weibo 退化测试版
```
