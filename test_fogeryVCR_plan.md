# ForgeryVCR 跨数据集拓展评测与问题诊断方案（`test_fogeryVCR_plan.md` · 终审闭环冻结版 v2.17）

> **文档定位**：本方案立足于远端单卡 **NVIDIA GeForce RTX 4090 D (24 GB VRAM)** 上已完成的 **ForgeryVCR（ACM MM 2026 Oral, arXiv:2602.14098）** 公开权重单次复现环境，结合 [datasets_survey.md](./datasets_survey.md) 的公开数据集调研与 [backgr.md](./backgr.md) 的本科毕设任务目标（智能体主动探测、预算受限规划、多源矛盾证据消解、单卡轻量化部署），构建一套 **「可验证数据独立性 → 新主流测试域暴露短板 → 可证伪控制干预归因 → 毕设主线收敛」** 的严格实验与工程方案。
>
> **核心科研焦点（主问题）**：**在同等取证探针预算（主比较锁定 `K_zoom = 0` 使 `K_total == K_forensic`，外加 `K_zoom ≤ 1` 敏感性附表，并与共享前缀、按首探针分层精确匹配有限样本调用量 `N+M` 的 `Random-Matched-M` 对照）下，引入基于首探针后可计算触发量的第二探针复核机制，能否在现代生成式局部编辑与真实压缩退化场景中稳定挽回首个探针的误判（且净挽回数显著大于新增误判）？**
>
> **核心实验原则**：
> 1. **主基准冻结**：不微调原模型权重；官方复现分支保持推理内核与解码流程原样，一切控制干预（工具干预、预算上限、提示词对齐、分辨率对照）均通过**独立标记的扩展分支**对照执行。
> 2. **先定分母再跑全量**：先完成版本锁定、数据独立性全量核查、扩展评测器对账与小批峰值冒烟，再按批次推进全量测试。

---

## 0. 远端环境与已有单次复现基线审计

### 0.1 已核验的单次复现结果与硬件基线

在 SeetaCloud 远端环境（`/root/autodl-tmp/ForgeryVCR`，RTX 4090 D 24 GB，冻结权重 `weights/ForgeryVCR/GRPO` — `Qwen3-VL-4B` `bfloat16` 8.3 GB + `sam2_hiera_large.pt` 857 MB）上，已完成 `CASIA v1`（1,720 张）的**公开权重单次复现**（`inference_outputs/forgeryvcr_grpo_v023_casia`，单次运行 Agent 推理约 7 分 12 秒，SAM2 约 1–2 分钟）：

| 评测口径 | 样本数 (Tp / Au) | Class_F1 | ACC | Pixel_F1 | Pixel_IoU | BBox_IoU |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| 冒烟子集 (`smoke_v023`) | 20 (10 / 10) | 1.0000 | 1.0000 | 0.9646 | 0.9318 | 0.9464 |
| **远端单次复现 (`forgeryvcr_grpo_v023_casia`)** | **1,720 (920 / 800)** | **0.9161** | **0.9110** | **0.7378** | **0.6775** | **0.7184** |
| 原论文报告值 (arXiv v2 Table 1 / 2 / F.4) | 1,720 (920 / 800) | 0.9193 | 0.9180 | 0.7092 | 0.6513 | 0.6962 |
| **本次复现 vs 原论文差值** | — | **−0.32 pp** | **−0.70 pp** | **+2.86 pp** | **+2.62 pp** | **+2.22 pp** |

- **运行健康度**：`未完成回答 = 0`，`工具错误 = 0`，`判为 fake 但缺失 bbox = 0`，`zoom_in fallback 告警 = 1`。
- **混淆矩阵**：`casia1_tp`（`TP = 835, FN = 85`，Fake Recall = **90.76%**）；`casia1_au`（`TN = 732, FP = 68`，Real Specificity = **91.50%**，FPR = **8.50%**）。
- **定位说明**：上述成绩保留作为 **「官方发行管线单次复现背景值」**；由于官方默认 `temperature=1.0` 且 `CASIA v1` 存在底图重叠，进入论文主表前须遵循 §1.2 的全量独立性审计与 §3 的统计口径对齐。

### 0.2 从现有轨迹与源码中观察到的 5 个待证伪假说（驱动后续实验）

对 `forgeryvcr_grpo_v023_casia` 全部 1,720 条对话轨迹及 `eval/`、`data/prepare/`、`tools/` 源码的静态审读，发现以下 **5 个高价值观测线索**（注意：此处仅作**观测假设**，不能直接下因果结论，必须由后文控制实验证伪）：

1. **线索 1 — 本次 CASIA 运行中 `FFT` 零调用（`0 / 1,720`）**
   - 本次运行调用分布：`ELA = 1,083`、`zoom_in = 811`、`NPP = 634`、**`FFT = 0`**。
   - **待检验问题**：在现代生成式局部编辑与全图 AIGC（扩散/GAN 频谱伪影）上，`FFT` 是否会被激活，抑或策略已对 `FFT` 高度抑制？
2. **线索 2 — 极低的多探针协同率（`16 / 1,720 = 0.93%`）与单探针失衡观测**
   - 逐样本实测分布：**`97.97%`（`1,685 / 1,720`）的样本仅调用单一取证图（`ELA` 或 `NPP`）**，另有 `19 / 1,720 = 1.10%` 未使用任何取证图、`16 / 1,720 = 0.93%` 调用了两种取证图（外加可选的 `zoom_in`；assistant 轮次：`2 轮 = 915`，`3 轮 = 802`，`4 轮 = 3`）。
   - 按首轮工具分层统计：`casia1_tp` 上首调 `NPP` 样本的漏检率为 `48/193 = 24.9%`（首调 `ELA` 为 `35/721 = 4.9%`）；`casia1_au` 上首调 `ELA` 样本的误报率为 `50/346 = 14.5%`（首调 `NPP` 为 `17/425 = 4.0%`）。
   - **审慎说明**：以上观测受**模型自主择样混杂（Selection Bias）**影响，且原始轨迹不含逐工具中间 verdict，不能直接等同于“某工具判错”。必须通过 **Diag-3 的固定工具干预对照实验** 才能严格检验双探针复核的因果净收益。
3. **线索 3 — `832×832` 预处理链路对原生像素特征的潜在扰动**
   - `prepare_eval_dataset.py` 在 `prepare_resized_copy` 中将原图用 `LANCZOS` 拉伸为 `832×832` 并按原扩展名写盘（注：若源图是 `.jpg`，Pillow 按扩展名保存会触发**额外有损 JPEG 重编码**；若为 `.png` 则仅改变分辨率与长宽比），随后官方流程在该缩放图上生成 `ELA / FFT / NPP`。此外，`FFT` 后端使用**固定像素半径 `30`** 的高通掩模与逐图 CLAHE，跨分辨率会改变相对截止频率；`ELA` 后端对**解码像素**再执行 `QF=90` JPEG 重压缩。
   - **待检验问题**：原论文中 `Korus`（1080p 原生高清）Pixel F1 跌至 `0.2717`、`BBox_IoU` 跌至 `0.1856`，究竟多大比例源于分辨率缩放、长宽比拉伸或格式重编码？须由 **Diag-1 多分支控变量实验** 解耦。
4. **线索 4 — SAM2 `Box + 2×2 正样本点阵` 提示机制对非物体编辑的潜在瓶颈**
   - `eval/inference.py`（L395–409）对每个预测框采样内部 `2×2` 均匀正样本点送入 SAM2（`multimask_output=False`），叠加 SAM2 在 SA-1B 上的强**前景物体分割先验**，在“物体移除 / 局部属性 / 无明显物体边界纹理编辑”上易出现框对但掩码崩塌。须由 **Diag-2 反事实掩码对照** 验证。
5. **线索 5 — 数据盘已扩容至 150 GB（Phase 0 最终冒烟后实测可用 `99.482 GiB`），但仍须守住缓存路径、写入前 `df` 硬门禁与官方代码 7 处工程边界**
   - **硬件与磁盘现状（已核验扩容）**：`/root/autodl-tmp` 已从 50 GB 扩容至 **150 GB（Phase 0 最终冒烟产物 `smoke_benchmark.json` 实测可用 `99.482 GiB ≈ 106.82 GB` 十进制，已含落盘 OSN/AutoSplice 原始包）**；系统内存 **503 GiB**（可用 453 GiB）；`/` 系统盘余 29 GB；GPU 仍为单卡 **RTX 4090 D（24 GB VRAM）**。数据盘充裕后**不再需要每跑完一个集就仓促删掉原图与中间工具图**，可按 §3.3 规划目标（稳态规划估算 ≤75 GB / 叠加独立 12 GB 串行临时池 ≤87 GB，新增永久原包为 0 GB）常驻核心原图、GT 与对照缓存，并由**批前准入 + 写入前双底线 `df -B1` 可执行硬门禁 + 全类固定 FIFO 排序可重建缓存回收**兜底防爆盘；同时仍须将全部 HF/Datasets/Xet/TMP 缓存定向至 `/root/autodl-tmp`（防写满 `/` 30 GB 系统盘），并在 24 GB 显存下严格串行隔离 GPU 服务。
   - **代码边界（经 Phase 0 实证修正）**：① `INFERENCE_DATASETS=all` 仅匹配硬编码的 `DEFAULT_TARGET_DATASETS`；② `check_setup.py` 固定检查 `EVAL_DATA_ROOT/eval_dataset.json`（不跟随 `CONSOLIDATED_DATASET_PATH`）；③ `evaluate.py` 依赖 `config_eval.py` 的 `TARGET_DATASETS` 查 GT 且遇缺失 GT 会告警跳过；④ `ToolMapLoader` 存在 `basename` 回退且 `pred_masks/<dataset>/<stem>.png` 依赖 stem 唯一性；⑤ `zoom_in` 已在 Phase 0 实证（811 次调用中 414 次最大坐标恰为 832、仅 1 例 `834` 越界回退）为直接按当前主图 **0–832 像素坐标系**裁切，而最终 `<answer>` 定位框仍使用官方 `0–1000 → 832` 归一化映射，故不将 `sanitize_bbox` 视为 Bug，仅将坐标变换留作可选独立干预分支；⑥ `mask_to_bbox.py` 会过滤 `<0.05%` 极小区域并从 manifest 直接剔除空框篡改样本；⑦ 官方 `eval/inference.py`（L467–471）会在启动 worker 前无条件覆写 `_eval_user_prompt`，固定 prompt 控制实验必须走独立推理包装入口并在轨迹首条 user 消息中逐条核验。

---

## 1. 可验证的数据独立性声明、组件溯源与防泄漏治理

> **术语修正**：鉴于通用 MLLM（`Qwen3-VL`）预训练语料与部分基础视觉模块未完全公开，本方案**不使用绝对化的「严格 OOD」表述**，统一采用可审计的学术口径：
> **「冻结公开权重，未针对本评测集进行任何训练或超参调优，在所有可审计的取证训练清单中未发现底图/样本重叠，并如实披露基座模型与冻结模块的不可核验范围。」**

### 1.1 组件训练来源透明登记表

| 系统组件 | 可审计的已知训练来源 | 未公开 / 需声明的先验范围 | 对评测解释的约束 |
| --- | --- | --- | --- |
| **ForgeryVCR (GRPO)** | **SFT**：`CASIA v2`（5,123 真 / 5,123 假）；**RL**：`IMD2020`（414 真 / 2,000 假）+ `FantasticReality`（5,000 真 / 5,000 假） | 基座 `Qwen3-VL-4B` 的大规模互联网图文预训练数据未披露 | **`CASIA v2`、`IMD2020`、`FantasticReality` 严禁进入零样本主表** |
| **Noiseprint++ (NPP 工具)** | 学习型相机噪声指纹残差网络（自监督相机同源/异源噪声训练，与 TruFor 整套定位网络训练清单不等同） | 具体相机与公开图集来源以 TruFor/Noiseprint++ 上游仓库说明为准 | 标注为“冻结学习型残差提取器”，不可混称为“纯手工无学习算子” |
| **SAM2 (`sam2_hiera_large`)** | SA-1B 等大规模通用物体分割数据 | 强前景物体边缘先验 | 评测带有 SAM/Florence 辅助生成掩码的基准（如 `OpenSDID`）时须分层剖析，避免把物体形状一致性误判为取证能力 |
| **外部对照基线（若引入）** | 逐一登记（如 TruFor / CAT-Net 见过 `tampCOCO` / `COCO` / `IMD2020`；MVSS-Net 见过 `CASIA v2`） | 同上 | 跨方法对比严格标注各自是否见过该域底图 |

### 1.2 全量独立性与底图家族（`source_group_id`）去重协议

1. **`CASIA v1` 与 `OSN-CASIA` 全量重叠审计结果与退化路线修订（Phase 0 实证更新）**：
   - Phase 0 已对远端 `CASIA v1`（1,720 张）与**公开 `CASIA v2` 归档**（7,491 真 + 5,123 假 = 12,614 张；论文 SFT 使用其 5,123 真 + 5,123 假平衡子集，公开归档口径更保守、不会低估重叠）完成全量无截断核查：检出 **784 / 800** `casia1_au` 为原版 CASIA v1.0 字节/像素级精确重复、**731 / 920** `casia1_tp` 通过近重复阈值（**663 张达 `SSIM≥0.90` + 68 张仅达 `MAD≤0.03`**）、**920 / 920** 假图源 ID 与 **919 / 920** 供体 ID 命中 v2 归档；内容干净子集仅剩 205 张（16 真 + 189 假），**保守底图家族干净子集为 0**。
   - **路线修订**：① `CASIA v1` 全量成绩（`0.9161 / 0.7378`）仅保留作 **官方发行管线复现锚点**，绝不作为独立零样本证据；② 远端已到位的 `ImageForgeriesOSN_Dataset.zip` 中 `CASIA` 分支与官方 `CASIA v1` 假图清单命中 **919 / 920** 同名 stem，故 `OSN-CASIA` **仅用于域内配对退化敏感性**；③ **独立零样本真平台退化主表选用 `OSN-DSO`（100 假 × 5）与 `OSN-Columbia`（160 假 × 5）**（纯假包，主终点为配对 `ΔFake_Recall` 与几何对齐后的 `Δ定位`）；④ **含真图的配对退化与 `ΔFPR / ΔReal_Spec / ΔBalanced_ACC`** 由通过同等独立性核验的 **`Columbia` 与 `MagicBrush Turn-1` 合成复合退化真假配对分支** 专门回答。
2. **统一 `source_group_id` 底图家族分组与「零反推泄露」确认集密封门禁（v2.4 全域冻结）**：
   - **Step 1.0 全域纳入范围（零遗漏）**：在 Phase 1 运行任何 Agent 推理之前，统一拉取/索引**全部 Phase 1–3 数据源与可选分支清单及元数据**——包括 `MagicBrush (Turn-1/2/3)`、`OpenSDID (Partial + Entire)`、`Korus`、`Columbia`、`DSO-1`、`COVERAGE`、`CocoGlide`、`AutoSplice (Q100/Q75)`、`Tiny-GenImage`、`OSN-DSO / OSN-Columbia` 及可选 `OSN-CASIA / OSN-NIST16`——构建全局跨域 `source_group_id` 与供体联表（使用 COCO Image ID 联查 `MagicBrush`↔`CocoGlide`、原图 ID 联查 clean↔OSN 及 `AutoSplice`、精确 RGB SHA-256 + 感知哈希联查 `OpenSDID` 跨生成器与 `Megalith-10M` 共享真图池及 `Tiny-GenImage` 共享真图池）。
   - **无法可靠映射底图样本的处置规则**：对无法通过元数据 ID 或精确/感知指纹可靠关联到已知家族的样本，**绝不静默合并或静默丢弃**；统一分配独立单样本组 `singleton::<dataset>::<sample_id>`，全数登记至 `results/phase1/unmapped_singleton_audit.json` 并随组切分。
   - **零反推泄露密封机制（含按 split 隔离归档）**：
     - Step 1.0 按 `source_group_id` 固定种子（`seed=2026`）分层切分并 SHA-256 冻结 **75% 诊断开发集（`diag_split`）** 与 **25% 密封确认集（`confirm_split`）**（`results/phase1/global_split_lock.json`），零跨组重叠。
     - **硬隔离规则**：Phase 1–2 的常规归档目录（轨迹、预测掩码、逐样本指标、汇总表与案例图册，见 §3.3 第 4 条）**严格仅包含 `diag_split` 样本**；若按冻结零样本协议预跑了 `confirm_split` 推理，其原始轨迹与预测掩码在推理落盘后立即直接打包封存并移入 `results/phase1/_sealed_confirm_predictions.tar.gz`（同时清理非密封副本），**严禁在 Phase 1 与 Phase 2 计算、打印或汇总任何包含 `confirm_split` 贡献的全集指标、全集 TP/FN/FP/TN 计数、逐样本分数或案例图册**！
     - 包含 `confirm_split` 的全集主表与 `confirm_split` 独立验证结果，**统一延至 Phase 3 原型参数彻底冻结后一次性解封计算**！
   - **统计重采样约束**：所有切分、交叉验证与统计显著性 **Cluster Bootstrap 95% CI** 全部严格按 `source_group_id` 执行，绝不跨组切分。

### 1.3 数据集三层边界矩阵（修正 `SID-Set` 归类与 `IMD2020` 禁测）

| 层级 | 数据集 | 与 ForgeryVCR 关系 | 本方案定位 |
| --- | --- | --- | --- |
| **🚫 禁测组** | `CASIA v2` (SFT)、**`IMD2020` (RL)**、`FantasticReality` (RL) | 明确位于官方训练清单中（修正 [datasets_survey.md](./datasets_survey.md) 通用 MVSS 协议口径） | **严禁作为零样本测试集** |
| **📌 论文已测校准组** | `CASIA v1`（已复现）、`Korus`、`CocoGlide`、`COVERAGE`、`DSO-1`、`Columbia`、`NIST16`、`In-the-Wild`、**`SID-Set`（已核实进入 arXiv v2 Table 1 & 2）** | 论文已报告结果 | 不全量重复；精选 **5 个高辨识度物理/扩散锚点**（`Korus`、`CocoGlide`、`COVERAGE`、`DSO-1`、**`Columbia`**）作复现校准与机制对照；**删除将 `SID-Set` 当作新 OOD 测试的执行项**（仅在需要时作验证集三态描述性参考） |
| **🌟 新增主流测试域（主战场）** | **`MagicBrush Test`**、**`OpenSDID (Partial & Entire)`**、**`AutoSplice`**、**`ImageForensicsOSN`（及合成复合退化）**、**`Tiny-GenImage`**（可选低优先：`MIML Test` 仅在可核验公开拆分与供体时加入） | 不在 ForgeryVCR 训练清单及主表范围内，覆盖 2024–2026 顶会关键增量痛点 | **核心测试域**：暴露现代局部编辑、社媒退化与全图 AIGC 边界问题 |

---

## 2. 面向“找问题”的五大测试域与诊断模块（严格建集合同）

本方案划分为 **四大测试域（Domain A–D）** 与 **一套机制诊断模块（Module E）**，并采取**「小而尖优先、机制先于堆量」**的分批策略：优先用最小高对比集合快速定位根因，再按需扩展。

### 2.1 测试域 A（核心新增）：现代 AI 局部编辑与指令式多轮编辑

| 数据集 | 定位与建集合同（必须写入适配脚本并验收） | 针对 ForgeryVCR 的待证伪假设 | 获取源与单卡策略 |
| --- | --- | --- | --- |
| **A1. `MagicBrush Test`（首批优先）** | - **官方规模**：**535 个会话、1,053 个编辑轮次**（`osunlp/MagicBrush` `test` split）。<br>- **Turn-1 纯净平衡集**：每会话仅取 1 张唯一原图 `source_img`（535 真）+ Turn-1 `target_img`（535 假），共 **1,070 样本**；**绝不**把 Turn-2/3 的 `source_img` 当作真图。<br>- **分辨率/几何双校验**：实测公开样例存在 `source_img` 为 `500×500` 而 `target_img` 与 `mask_img` 为 `1024×1024` 的情况！适配脚本须：① 校验 **`target_img.size == mask_img.size`**；② 单独核验 `source_img` 与 `target_img` 的几何对应及编码/分辨率差异，并附 **分辨率与编码对齐敏感性子集**（详见 §2.5 P2 捷径基线），防止模型靠分辨率捷径分真假。<br>- **多轮掩码三口径**：核对第 `k` 轮 `source_img` 与第 `k-1` 轮 `target_img` 一致性（推理仅输入当前轮图）。因编辑掩码代表操作区而非必然终态变化区（存在覆盖/回改/掩码内未变/掩码外溢出），多轮评估并列报告：① 当前轮操作区；② 历史并集（`mask_1 ∪ ... ∪ mask_k`，标注为“历史编辑区域”）；③ 抽取 50–100 例多轮样本做**人工终态变化区复核**（参照首轮原图）。<br>- **配对轮次效应**：仅在**同一批 3 轮完整会话**内配对比较 Turn-1 → Turn-2 → Turn-3 性能变化，并按编辑指令分层（Add / Replace / Remove / Attribute）。 | ① 物体移除/属性编辑无显著前景目标 → SAM2 掩码崩溃；<br>② 多轮分散局部编辑 → 漏框加剧；<br>③ DALL-E 2 融合边界平滑 → 单探针 Recall 下滑 | HF `osunlp/MagicBrush`（固定 revision，拉取 `data/test-00000..00005.parquet` + `test_metadata/*.json`，3.07 GB） |
| **A2. `OpenSDID Test` · Partial（首批优先）** | - **版本与过滤合同**：固定 HF `nebula/OpenSDI_test` 的 revision SHA；按 `key` 显式解析 `scope/generator/class`，并交叉核对 `label` 与 `mask is not None`（仅用分片偏移定位下载范围，不盲信偏移下标）。<br>- **抽样规模**：从 `sdxl`、`sd3`、`flux` 三个 split 的 `partial/<gen>/fake` 与 `partial/<gen>/real` 中，按固定种子各抽 **300 假 + 300 真**（合计 **1,800 张**，600/生成器）。<br>- **真图池与掩码先验审计**：数据卡将真图归于 `Megalith-10M`，须核查 `partial/real` 与 `entire/real` 是否共享底图及与假图的对应关系；除分别报告各自真图池 FPR 外，追加一份**共用真图池敏感性对照**。同时明确标注 `partial` 掩码源自 **SAM/Florence 流程先验**，结果按“完整物体形状 vs 非物体/局部区域”分层，避免把 SAM2 与标注形状先验的重合误读为取证能力。 | ① 面对 SDXL/SD3/Flux.1 现代扩散/流匹配局部编辑，传统 ELA/NPP 信噪比衰减，分类 Recall 与定位 F1 下滑；<br>② `FFT` 在现代扩散局部编辑中是否仍接近零调用 | HF `nebula/OpenSDI_test`（`gated=False`，按需拉取含 `partial` 的尾部 shard 或流式过滤导出） |
| **A3. `AutoSplice`（二批扩展）** | - **官方全量方案（首选）**：`shanface33/AutoSplice_Dataset`（每档 2,273 真 / 3,621 假）。建集前先核查 Q100 / Q75 档位中**真实图**的实际字节哈希、JPEG 量化表与色度子采样（注：标准 JPEG Q100 仍可能有损，Visual News 真图本身可能已有 Q75 历史），再按 `orig_id + edit_id` 精确对齐抽样（如 600 对 × Q100/Q75）。若两档变化仅施加于假图，则报告**同假图配对 Recall / 定位差值**，真图 FPR 随其实际处理链单独列示。<br>- **HF 镜像备选**：`KhangTruong/AutoSplice`（`cross_test` 3,621 行，仅含 `image` + `mask` 两列，268.3 MB）。严格作为 **Fake-Only 镜像**使用（仅报 Fake Recall 与合格局部掩码定位，**严禁报二分类 ACC/F1**），首批抽验实体、局部/全局类别与实际 JPEG 质量溯源；定位主表只纳入合格局部掩码。 | ① 同一 DALL-E 2 局部篡改在不同 JPEG 压缩档位下，ELA 与 NPP 的敏感性翻转；<br>② 检验固定压缩特征在重压缩后的失效模式 | 官方 `shanface33/AutoSplice_Dataset`（首选）；HF `KhangTruong/AutoSplice`（快速 Fake-Only 备选） |

> **表述严谨性声明**：`CocoGlide (GLIDE)`、`AutoSplice (DALL-E 2)`、`MagicBrush (DALL-E 2)`、`OpenSDID (SDXL/SD3/Flux)` 源于不同底图库、掩码生成管线与后处理编码，跨数据集横向汇总统一称为 **「跨基准描述性对比」**，**不作“纯生成器代际衰减因果证明”**（仅在同底图、同指令、同掩码、同输出编码条件下才作生成器因果推断）。

---

### 2.2 测试域 B（核心新增）：真实社交网络（OSN）传输退化与合成复合退化

| 子项 | 严格配对与对齐合同 | 针对 ForgeryVCR 的待证伪假设 |
| --- | --- | --- |
| **B1. `ImageForensicsOSN`（已到位实体验收 · v2.5 修订）** | - **实体核验与零真图边界**：官方压缩包 `ImageForgeriesOSN_Dataset.zip`（**3,012,678,913 B ≈ 3.013 GB / 2.806 GiB**，`unzip -tq` 通过）已落盘远端 `seeta-vcr:/root/autodl-tmp/fvdata/osn/`。实查其为**纯假图集（真图 = 0）**：包含 `DSO`（**100 假** + GT + 4 平台）、`Columbia`（**160 假** + GT + 4 平台）、`NIST16`（564 × 5）与 `CASIA`（920 × 5，919/920 命中 CASIA v1 stem，仅域内敏感性）；四平台为 `Facebook / Wechat / Weibo / Whatsapp`（其中 Weibo 默认添加自动水印）。<br>- **冻结对齐通过阈值与裁边/平移错配阻断规则（精确算法）**：实测 `DSO` 在 WeChat / Weibo / WhatsApp 上存在 **100 / 100** 尺寸或 EXIF 差异；`Columbia` 在 Weibo（**24 / 160**）、WhatsApp（**30 / 160**）存在差异。Step 1.0 产出 `osn_alignment_audit.json` 并按以下**唯一确定机械判据**逐图验收：① 先对传输前原图与 OSN 图均执行 `ImageOps.exif_transpose` 校正方向；② 校验宽高比偏差 `|AR_osn / AR_gt - 1| <= 0.02`；③ 将传输前原图按与 GT `NEAREST` 映射完全一致的整图网格直接 `cv2.INTER_AREA` 缩至精确像素尺寸 `(W_osn, H_osn)`，在灰度图上同时计算：零偏移互相关 **`NCC(dx=0, dy=0) >= 0.85`**、Hanning 窗二维相位相关（`cv2.phaseCorrelate`）平移 **`max(|dx|, |dy|) <= 2.0 px`**，以及通过搜索中心裁剪比例 `s ∈ [0.95, 1.00]`（步长 `0.005` 最大化 NCC）与四边有效匹配边界估计的**水平合计裁边率 `crop_x = (left + right) / W_osn <= 0.01` 且垂直合计裁边率 `crop_y = (top + bottom) / H_osn <= 0.01`**（例如左右各裁 0.6% 则 `crop_x = 1.2% > 1%`，直接拒止）——**仅当上述条件全部满足时判定为纯整图缩放（`aligned=true`）并按 `NEAREST` 将 GT 映射至 `(W_osn, H_osn)`**；凡不满足者判 **`aligned=false (crop_or_shift_detected)`** 移出定位分母；④ 若整图缩放仍导致映射后 GT 前景归零（`gt_aligned_positive_pixels == 0`），标记 `gt_vanished_after_osn=true`，保留于分类口径但移出定位分母并显式汇报 `aligned_loc_excluded_n`（按排除原因分类计数）。<br>- **锁定主终点与共同配对分母（纯假合同）**：`OSN-DSO` 与 `OSN-Columbia` 在固定 `pair_id → prompt_id` 与同解码参数下，主终点严格锁定为：**分类**在全量匹配假图上报告配对 `ΔFake_Recall (OSN − Clean)`；**定位**在每平台**共同合格配对分母 `OSN_aligned_valid ∩ Clean_valid`**（跨平台排序另报四平台共同交集）上报告配对 `ΔPixel_F1 / ΔPixel_IoU / ΔBBox_IoU`（标注精确 `n` 与有效组数）；**严禁报 `ACC / Balanced_ACC / Fake_F1 / Real_Spec / FPR / AUC`**；纯假集下元数据捷径基线显式返回 `estimable=false (pure_fake)` 作为预期豁免状态。 | ① 真实社交平台黑盒压缩与水印是否导致 ELA/NPP 信号崩溃、Recall 与定位剧降；<br>② 面对真平台退化，Agent 策略是否能自适应切换工具或仍固守原有工具分布 |
| **B2. 合成复合退化（真+假配对主终点 · 专门回答 FPR）** | - **分工清晰（不与 B1 混淆）**：因 B1 无真实图，**退化下的真图特异度 / 误报率变化（`ΔFPR / ΔReal_Spec / ΔBalanced_ACC`）由 B2 真+假配对分支专门回答**！<br>- **Phase 1 轻量主对照（严控磁盘预算）**：在 `Columbia`（全量 183 真 + 180 假 = 363）与 `MagicBrush Turn-1`（按 `source_group_id` 固定种子分层抽样 200 真 + 200 假 = 400）上构建显式 clean/degraded 真假配对联表，Phase 1 仅跑 **1 条固定复合链（`Lanczos 缩放(长边≤1080) → JPEG(QF=75, 4:2:0) → Lanczos 缩放(0.75) → JPEG(QF=65, 4:2:0)`）vs Clean（直接复用 Phase 1 Clean 预测）**，完整登记每步编码器版本、QF、色度子采样、执行顺序及退化前后像素 SHA-256。<br>- **Phase 2 单因素敏感性扫参（仅在 `diag_split` 200 图子集）**：将 9 档单因素曲线（`JPEG QF ∈ {90, 70, 50}`、`Gaussian Noise σ ∈ {3, 7, 15}`、`Gaussian Blur k ∈ {3, 5, 7}`）限定在 `diag_split` 200 图子集（100 真 + 100 假）上执行，避免全量 1,433 图铺开 9 档导致约 **32.76 GB 工具图 / 49.01 GB 条件图总占用** 的磁盘膨胀。 | 呼应论文 Appendix F.2/F.3 暴露的高斯噪声脆弱性，完整量化退化下的 `ΔFPR` 与双探针干预净挽回能力 |

---

### 2.3 测试域 C（核心新增）：全图 AIGC 边界压力测试（独立分类执行协议）

> **P0 管线修正**：严禁把全图 AIGC 数据强行塞入 `prepare_eval_dataset.py` 的 `_tp` 路径（该脚本要求 `forged,gt` 对并丢弃空框）。全图 AIGC 必须走**显式分类 Manifest 路径**：直接由 `label` 生成 `eval_dataset.json`，对全图假图写入 `is_tampered=true`、`bbox_objects={"bbox": []}`，显式传入 `--datasets`，运行参数设 `INFERENCE_USE_SAM2=0`，主表中所有定位列统一填 **`N/A`**。

| 子集 | 构成与分组口径 | 双提示词对照协议（解耦“任务措辞错位”与“工具盲区”） |
| --- | --- | --- |
| **C1. `OpenSDI_test` · Entire（首批优先小样）** | 从 `nebula/OpenSDI_test` 抽取 `entire/{sdxl,sd3,flux}` 各 **100 Fake + 100 Real**（共 **600 张**）；注明与 A2 `partial` 为跨子集对比（非同底图因果对比），并审计 `entire/real` 与 `partial/real` 是否复用底图。 | **对同一批图像、固定随机种子与相同解码参数，运行两组对照**：<br>① **Native Local Prompt（官方原提示词）**：衡量 ForgeryVCR 现成局部篡改系统直接迁移到全图 AIGC 的开箱表现；<br>② **Task-Aligned Prompt（任务对齐提示词）**：明确告知模型「全图 AI 合成图像同样判为 `fake`，无需强行画局部框，可直接输出 `<answer>fake</answer>`」，彻底剥离“因要求输出局部框而拒判 fake”的提示词效应。 |
| **C2. `Tiny-GenImage`（外部复核）** | 从 `TheKernel01/Tiny-GenImage` `validation`（7,000 张）按 `generator` 抽样：**500 Real（`generator=Real`）+ 500 Fake**（`Midjourney / SD15 / BigGAN / ADM / Wukong` 各 100 张）。因真图共享单一 `Real` 池，按生成器逐行报 `Fake Recall`，共享真图池的 `FPR` 仅汇报一次（或在各行显式注明复用同一真图分母）。 | 同上；额外统计模型实际返回的框（统称 **「模型返回的框」**）的出现频率与面积占比，并观测 GAN/Diffusion 全图频谱上 `FFT` 的调用变化。 |

---

### 2.4 测试域 D（论文已测锚点校准 · 含 `Columbia` 物理对照）

精选 5 个体量轻量、机制区分度高的论文已测基准（总压缩包约 **1.88 GB**），用作复现对齐与机制对照锚点：

| 锚点集 | 唯一样本量 (Tp / Au) | 压缩包体积 | 论文报告 (Class F1 / Pixel F1 / BBox IoU) | 核心诊断作用 |
| --- | :---: | :---: | :---: | --- |
| **D1. `Korus`** | 440 (220 / 220) | 503.6 MB | `0.6284` / **`0.2717`** / **`0.1856`** | 论文最弱基准（1080p 原始 TIFF 高清精细篡改）→ **Diag-1 原生分辨率流水线核心实验场**；需明确三值 GT 合并规则（见 §3.1） |
| **D2. `Columbia`（新增物理对照）** | 363 (180 / 183) | 242.9 MB | `0.9045` / `0.8309` / `0.9267` | **小型无压缩拼接物理基线**：检验高频噪声/边缘探针工作正常性及与现代扩散编辑的极端反差 |
| **D3. `CocoGlide`** | 1,024 (512 / 512) | 764.8 MB | `0.7835` / **`0.4560`** / `0.4042` | 论文唯一扩散局部编辑基准，与 `MagicBrush / OpenSDID / AutoSplice` 构成跨基准描述性对照（需按 COCO ID 联查 `source_group_id`） |
| **D4. `COVERAGE`** | 200 (100 / 100) | 155.6 MB | `0.7963` / `0.6732` / `0.6338` | 相似物体干扰型 Copy-Move，检验多区域与相似真实背景诱发的 FPR |
| **D5. `DSO-1`** | 200 (100 / 100) | 212.8 MB | `0.8497` / **`0.6156`** / `0.5524` | 高拟真光照人像拼接（论文中显著落后于 TruFor `0.9145`），且可对接 `ImageForensicsOSN` 的 DSO-1 社媒版 |

*(注：外部同协议对照基线在 Phase 1 锁定为 **`TruFor`** — 从 `hf-mirror` 锁定源获取 `TruFor_weights.zip` 并校验官方 MD5 `7bee48f3476c75616c3c5721ab256ff8`。**冻结评测协议**如下：① 在**真假双类集**上，图级完整性分数（`det` / `score`）以固定阈值 **`0.5`** 二值化计算 `ACC / Balanced_ACC / Fake_F1 / Fake_Recall / Real_Spec / FPR`（并列汇报连续 `AUROC / AP`）；在**零真图纯假集（如 `OSN-DSO / OSN-Columbia`）**上，严格遵守与 ForgeryVCR 相同的纯假合同——仅输出 `Fake_Recall / FN_rate`（`det >= 0.5`）与定位指标，`ACC / Balanced_ACC / Fake_F1 / Real_Spec / FPR / AUROC / AP` 统一输出 `null`；② 像素异常热力图（`map`）以固定阈值 **`0.5`** 二值化，并列汇报**原生分辨率**与 **`832×832` 对齐尺度**下的 `Pixel_F1 / Pixel_IoU`（完全复用同一套扩展评测器与共同配对分母，并列 `all_qualified_tampered` / `All-Classification-TP` / `Valid-BBox-TP`）；③ BBox 提框采用与官方 `mask_to_bbox.py` 同源的连通域提框规则并并列无过滤诊断框；④ 在 Phase 1 全量前先在 **`diag_split`（严禁触碰 `confirm_split`）** 完成 **20 图同清单预验收（显式包含 10 真+假混合样本与 10 纯假样本，验证双类输出、纯假 `null` 豁免与共同定位分母）**；⑤ 透明披露 `TruFor` 训练清单涵盖 `CASIA v2 / IMD2020 / FantasticReality / tampCOCO / CompRAISE`，故在 `MagicBrush` 上显式标注其 `COCO` 底图先验重叠。若后续需补充现代互联网手工篡改泛化证据，仅在能按公开拆分小批获取且能完成底图/供体审计时作为低优先扩展增加 `MIML Test`。)*

---

### 2.5 模块 E（机制级控制诊断与可证伪干预实验：Diag-1 至 Diag-5）

为确保每一个诊断结论都经得起顶会与答辩质询，本模块将单纯观察升级为**可控干预实验**（**全部在 Phase 1 冻结的 `diag_split` 上开展探索与调优，严禁触碰 `confirm_split`**）：

#### Diag-1：像素预处理与工具图流水线解耦（五分支控变量 A/B）
- **前置锁定**：冻结每个测试集原始文件字节/封装格式（`.tif / .png / .jpg`）与实际送入工具算子的图像几何与编码格式；**严禁直接复用 Phase 1 统一导出为 PNG 的缓存来冒充官方对 `.jpg` 的重编码路径**。
- **对象（硬上限 `≤ 630` 张）**：`Korus` 原始无压缩 TIFF（从 `diag_split` 按 `source_group_id` 固定种子 `seed=2026` 分层抽样，**硬上限 `≤ 330` 张**——若 `Korus` 落入 `diag_split` 的实际张数 `≤ 330` 则全取，超过则在 `source_group_id` 组粒度上截断至 `≤ 330` 张；保留原生 1080p TIFF 路径）+ `MagicBrush Turn-1` / `AutoSplice Q75` 固定子集（从 `diag_split` 按 `source_group_id` 固定种子 `seed=2026` 分层抽样，**硬上限 `≤ 300` 张**，包含真实 `.jpg` 源样本），两者合计严格锁定 **`N_diag1 ≤ 630` 张**。
- **控变量铁律**：喂给 MLLM 的主图（832×832）、GT、SAM2、prompt、随机种子完全锁定不变，**仅替换工具图生成输入与几何路径**，设置 5 个可复验分支：
  1. **B0（原生像素直接取证）**：从原始未缩放文件（原生 TIFF/JPEG/PNG）直接解码算 ELA/FFT/NPP，再将输出热力图几何对齐到 832×832；
  2. **B1（原生尺寸无损 PNG 阴性对照）**：同分辨率转存无损 PNG 并断言解码 RGB 像素与 B0 逐字节相等，验证封装格式转换本身不改变解码像素算子（B1 原生尺寸无损 PNG 副本仅作该分支工具图生成的临时输入，完成逐字节相等断言与 B1 三工具图校验落盘后即刻清理，不占用稳态空间）；
  3. **B2（等比缩放后取证）**：保持长宽比缩放至长边 832（padding 对齐、无损 PNG），算工具图后裁去 padding 再映射至 832×832；
  4. **B3a（官方 832×832 拉伸 + 原扩展名保存，完全复现官方 `prepare_eval_dataset`）**：对 `.jpg` 源图触发真实额外有损 JPEG 重保存；
  5. **B3b（832×832 拉伸 + 无损 PNG 保存）**：与 B3a 对比精确剥离“拉伸重采样” vs “附加 JPEG 重编码”的独立效应。
- **FFT 频率与显示动态范围双对齐对照**：因 `FFT` 代码硬编码高通掩模半径 `r=30` 且逐图 CLAHE，跨分辨率会同时改变相对截止频率与显示动态范围。在归因“纯分辨率缩放影响”时，对 **B0 与 B3b 两个分支同步施加完全一致的 FFT 对照规范**——即 **B0 采用按图像尺寸等比归一化的截止半径，且固定显示动态范围 `[p1_ref, p99_ref]` 唯一冻结自该数据集 `diag_split` 全部 `B3b` 图像高通对数幅值谱的汇总 1% 与 99% 分位数（每个数据集一次算定并落盘至 `diag1_fft_norm_params.json`，严禁触碰 `confirm_split`）**，将同一冻结区间 `[p1_ref, p99_ref]` 线性裁剪映射至 `0–255`（禁用逐图自适应 CLAHE）同步应用于 `B0_fft_matched` 与 `B3b_fft_matched`，彻底剔除截止频率与显示处理混杂！

#### Diag-2：完备互斥全链路失败分桶 + SAM2 反事实拆解 + 总体净收益检验
- **9 桶完备互斥划分**（零遗漏，消除 `[0.30, 0.50)` 空档，严格标明每个桶的分母）：
  - `(1) 执行/解析异常`（含无效答复、缺失/损坏 SAM2 文件、异常崩溃）
  - `(2) 分类漏检 (FN)`
  - `(3) 分类误报 (FP)`
  - `(4) 分类真阴 (TN)`
  - `(5) TP 但无有效预测框`
  - `(6) TP 低框精度 (BBox_IoU < 0.30)`
  - `(7) TP 中框精度 (0.30 ≤ BBox_IoU < 0.50)`
  - `(8) TP 高框低掩码 (BBox_IoU ≥ 0.50 且 Pixel_F1 < 0.45)` ← **SAM2 核心嫌疑桶**
  - `(9) TP 高框高掩码 (BBox_IoU ≥ 0.50 且 Pixel_F1 ≥ 0.45)`
- **SAM2 反事实双分母对照（条件增益 + 总体净收益）**：
  - 仅评估桶 (8) 只能估计条件收益（存在对桶 9 造成回归的风险）；因此反事实对照（① `预测框 + SAM2 (box-only)`、② `预测框 + SAM2 (box + 2×2 grid，官方)`、③ `预测框直接矩形填充基线`，外加仅用于诊断上限的 `诊断 GT 框 + (box-only / box+grid)`）**必须同时在两套预定义集合上汇报**：(a) **全部桶 (8) 样本（条件增益）**；(b) **`diag_split` 全部 `Valid-BBox-TP` 样本（覆盖桶 6/7/8/9 的总体净 `ΔPixel_F1 / ΔPixel_IoU` 与 Cluster Bootstrap 95% CI）**，并按篡改面积分位、移除 vs 添加、单区域 vs 多区域分层汇报。
- **多区域定位补充指标**：扩展评测器同时报告：**实例级 Recall (@IoU≥0.5)**、**平均漏框数 / 冗余框数**、**多框并集像素 IoU**、原生/832 双尺度诊断 GT 评分以及按面积分层的定位表现。

#### Diag-3：100% 可复现、严格共享前缀与有限样本等预算的工具策略干预实验（直接检验毕设主问题！）
- **预算口径与 `zoom_in` 锁定**：逐图记录真实工具请求序列、成功/失败数（**工具失败照常计入预算并记录 `tool_error=true`，绝不静默重试**），严格拆分 **`K_forensic`（仅计 `ELA / NPP / FFT`）**、**`K_zoom`（单独计 `zoom_in`）** 与 **`K_total = K_forensic + K_zoom`**。为杜绝 `zoom_in` 混杂主预算比较，**Diag-3 主干预对照统一锁定 `K_zoom_max = 0`（使 `K_total == K_forensic` 严格等价）**，另附独立 `K_zoom_max = 1` 敏感性子对照记录完整 `K_total`。
- **同图固定条件工具干预对照**（在 `diag_split` 的 `MagicBrush Turn-1`、`OpenSDID Partial`、以及退化子集上，严格固定样本集、`(pair_id, seed) → prompt_id` 与解码种子）：
  1. `RGB-only (K_forensic=0, K_zoom=0)`：禁止任何工具，强制直接输出 Step-0 初判 `v_0 ∈ {real, fake, invalid}`；
  2. `Fixed Single Tool (K_forensic=1, K_zoom=0)`：强制首轮仅给 `ELA` / 仅给 `NPP` / 仅给 `FFT`；
  3. `Fixed Dual Tool (K_forensic=2, K_zoom=0)`：强制顺序提供 `ELA + NPP`（及 `ELA + FFT`）；
  4. `Fixed Triple Tool (K_forensic=3, K_zoom=0)`：在重点子集强制提供 `ELA + NPP + FFT`（专门检验 §5 触发条件 2：现有三工具全给时现代扩散局部编辑是否仍高漏检）；
  5. `Native ForgeryVCR Agent`：原模型自由调度（如实报告其 `K_forensic / K_zoom / K_total`）；
  6. **`Post-Probe-1 Triggered Second-Probe (Adaptive, K_forensic ≤ 2, K_zoom=0)`（冻结可复现协议）**：
     - **共享前缀（与臂 7 逐字节完全相同）**：先对每张样本 `i` 复用臂 1 的 `v_0`；再运行同一个首探针 `T_1(i)`（主协议采用模型首轮自然选择的取证工具 `T_1 ∈ {ELA, NPP, FFT}`；若模型首轮未调取证工具则默认 `T_1 = ELA`；同步在固定 `T_1 = ELA` 受控子臂上复验），获得首探针图 `M_1(i)` 与统一 Step-1 提示词下的中间判决 `v_1(i) ∈ {real, fake, invalid}`。
     - **精确可计算触发规则（零未来信息，含首探针失败分支，按逻辑或组合 `trigger_i = C1 OR C2`）**：
       - **首探针失败处置（唯一确定）**：若样本 `i` 调用 `T_1(i)` 失败（`tool_error=true`，无 `M_1(i)`），则 `K_forensic` 仍照常计 `+1`，`v_1(i)` 确定性回退为 `v_0(i)`，且**显式定义 `C2(i) = True`（缺失取证图视作零有效信噪比，从而 `trigger_i = True` 触发互补第二探针）**，样本留在其所属 `T_1` 桶内参与计数 `M_t`，确保两臂无歧义！
       - **C1（初判—首探针分歧或解析不稳）**：`v_1(i) != v_0(i)` 或 `v_1(i) == invalid`；
       - **C2（首探针物理低信噪比 / 平坦响应或工具失败）**：若 `M_1(i)` 缺失则为 `True`；否则直接计算于 `uint8` 灰度 `M_1(i)`：当 `T_1 == ELA` 时 `std(M_1) < 8.0` 或 `p99(M_1) < 25.0`；当 `T_1 == NPP` 时 `p99(M_1) - median(M_1) < 20.0`；当 `T_1 == FFT` 时 `std(M_1) < 10.0`。每样本落盘 `tool_error_t1 / c1_flag / c2_flag / snr_stat / trigger_i`。
     - **确定性互补第二探针映射**：`ELA → NPP`、`NPP → ELA`、`FFT → NPP`；未触发样本直接输出 `v_1(i)`，触发样本以统一 Step-2 融合提示词加入 `M_2(i)` 输出最终判决 `v_2(i)`（若 `T_2` 失败，照常计入 `K_forensic` 且 `v_2(i)` 回退为 `v_1(i)`）。
  7. **`Random-Matched-M Second-Probe (严格有限样本等预算公平对照)`**：
     - 与臂 6 **共享完全相同的 `(v_0, T_1, M_1, v_1)` 前缀**、相同硬上限 `K_max=2` 与 `K_zoom=0`。
     - 记臂 6 在 `N` 张样本上按首探针类型 `t ∈ {ELA, NPP, FFT}` 实际触发第二探针的精确样本数为 `M_t`（总计 `M = Σ M_t`，总取证调用量精确为 `N + M`）。臂 7 在每个 `T_1 == t` 桶内以固定种子（`seed=2026`）**无放回精确抽取 `M_t` 张样本**，调用与臂 6 完全相同的互补工具 `T_2(t)` 并**复用逐字节相同的 Step-2 融合提示词与解码种子**输出 `v_2(i)`（若 `T_2` 失败同样计入预算并回退 `v_1(i)`）；其余 `N - M` 张直接沿用 `v_1(i)`——确保两臂的**有限样本精确总调用量 `N + M`、精确平均预算 `1 + M/N`、每种 `(T_1 → T_2)` 工具对配额及 Step-2 融合提示词完全逐项相等**！
- **主终点、探索效力边界与确认集开封前锁定判据**：
  - 主终点：量化 **净挽回数 = 挽回原错判数 − 新增误判数** 及配对 `ΔBalanced_ACC / ΔFake_F1 / ΔPixel_F1`（组级配对 Cluster Bootstrap 95% CI）。
  - **统计效力边界声明**：以配对不一致率 10%、双侧 α=0.05、80% 效力为例，检出 2 pp 目标差需约 **1,960 个独立配对**；同一近似下，Phase 2 单域 **`250–350` 对**的独立配对 MDE 约为 **5.6–4.7 pp**（按 `source_group_id` 聚类后随实际设计效应更高）。因此 Phase 2 单域 `250–350` 图严格定位为 **机制探索与大效应筛查**，每组报告必须附**有效聚类组数 `G_eff` 与实际 MDE**。
  - **确认集（`confirm_split`，25%）解封前冻结统计判据（完备无空档四档分区 + 双终点联合规则）**：
    - **主门禁终点与非回归护栏（消除双终点分歧歧义）**：两项核心终点均为 `ΔBalanced_ACC`（分类）与 `ΔPixel_F1`（`all_qualified_tampered` 定位），每条主线锁定**唯一主门禁终点**与**副终点非回归护栏（`95% CI 上界 > -1.0 pp`，即不得出现超过 1 pp 的显著退化）**：
      - 主线 A / B（探针调度/扩展）：**主门禁 = `ΔBalanced_ACC`**，副护栏 = `ΔPixel_F1`（首要对照：主线 A → `Random-Matched-M`，主线 B → `Native Agent`）；
      - 主线 C / D（原生分辨率/SAM2 定位）：**主门禁 = `ΔPixel_F1`**，副护栏 = `ΔBalanced_ACC`（首要对照：主线 C → `B3b_fft_matched`，主线 D → `SAM2 box+2×2 grid`）。
    - **跨域与多平台汇总权重**：核心真假双类四域（`MagicBrush Turn-1`、`OpenSDID Partial`、`Korus`、`Columbia + Synthetic Degraded`）按**等域权重**汇总主检验（同步报各域明细）；纯假真平台 OSN（`OSN-DSO`、`OSN-Columbia`）按**等平台权重**独立汇总配对 `ΔFake_Recall` 与对齐后 `ΔPixel_F1`。
    - **单终点完备互斥四档分区（覆盖全实数域，零空档）**：预注册最小有意义差 **`Δ_min = +2.0 pp`**，按解封后配对 Cluster Bootstrap 95% CI `[ci_low, ci_high]`、点估计 `point_est` 与实测 80% 效力 `realized_mde` 严格判定：
      1. **`Confirmed (≥ Δ_min)`**：`ci_low > 0` 且 `point_est ≥ +2.0 pp`；
      2. **`Confirmed-Small (0 < Δ < Δ_min)`**：`ci_low > 0` 且 `0 < point_est < +2.0 pp`（统计显著为正但未达 +2.0 pp 工程阈值，如 `+1.5 pp, CI [+0.5, +2.5]`，如实标注为小幅显著正增益）；
      3. **`Underpowered / Inconclusive`**：`ci_low ≤ 0 < ci_high` 且 `point_est > 0` 且 `realized_mde > 2.0 pp`；
      4. **`Not Confirmed (Null / Negative)`**：`point_est ≤ 0` 或 `ci_high ≤ 0` 或（`ci_low ≤ 0 < ci_high` 且 `realized_mde ≤ 2.0 pp`）。
    - **整条主线最终联合判决**：先取主门禁终点的上述四档结论；再核查副终点非回归护栏（`ci_high ≤ -1.0 pp` 触发显著回撤）：① 若主门禁为 `Confirmed` 或 `Confirmed-Small` 且副终点触发显著回撤 → 降级标注为 **`Mixed / Trade-off（主终点为正但副终点显著回撤）`**；② 若主门禁为 `Underpowered / Inconclusive` 或 `Not Confirmed` 且副终点触发显著回撤 → 标注为 **`Not Confirmed (with Secondary Regression)`**；③ 若副终点未触发回撤 → 保持主门禁四档原结论。所有情形均完整并列展示两终点统计量。
- **`zoom_in` 坐标约定记录（Phase 0 实证更新）**：Phase 0 已确认模型在 `zoom_in` 中按输入主图 **0–832 像素坐标系**执行裁切（414/811 次最大坐标为 832，仅 1 例 `834` 越界回退），而最终 `<answer>` 框保持 `0–1000 → 832` 归一化规则。后续各集继续统计越界回退率与区域命中率；任何坐标变换对照均作为可选独立分支，绝不改动官方复现口径。

#### Diag-4：双场景 Prompt 锁定、硬预算曲线、组依赖统计与部署时延剖析
- **杜绝 Prompt 漂移（明确区分两类锁定）**：
  - ① **跨臂/跨条件配对比较**：构建确定性映射 **`(pair_id, trial_seed) → prompt_id`**，经 `run_fixed_prompt_inference.py` 绕过官方随机覆写并在轨迹首条 user 文本字节级核验；
  - ② **纯解码随机方差 3-seed 复跑（`COVERAGE`、`DSO-1`）**：锁定 **`pair_id → prompt_id`**（3 个 seed `42 / 100 / 2026` 复用**完全相同的 prompt 文本**，纯测解码随机波动，不被 prompt 切换混杂），另独立对比 `temperature=1.0` vs 贪心解码（`temperature=0.0`）。
- **组依赖统计检验**：所有主对比显著性一律采用按 `source_group_id` 分组的 **配对 Cluster Bootstrap 95% CI（原样本点估计 + 每折同组重采样内重算两臂指标差）**；普通独立 McNemar 仅限“一底图一配对、无跨平台/多编辑/多种子复用”的严格独立子集，涉及组依赖场景一律以 Cluster Bootstrap / 组校正检验为准。
- **显式硬预算干预曲线（`K_forensic = 0 / 1 / 2`，`K_zoom = 0` 主曲线 + `K_zoom ≤ 1` 附表）**：通过包装器在达到取证工具预算上限 `K_forensic ∈ {0, 1, 2}` 时以统一规则强制输出 `<answer>`（同时如实记录 `K_zoom` 与 `K_total`），绘制真实可控的 **Budget vs. Balanced ACC / F1 / Pixel F1** 曲线！
- **部署级算力与延迟剖析**：分别记录 **端到端与暖机单张延迟（p50 / p95）**、**批吞吐（img/s）**、**峰值显存（VRAM）**，拆分 **工具图计算 / Agent 推理 / SAM2 分割** 三段耗时，明确区分“离线三工具全预计算”与“按需实时调用工具（On-Demand）”两种延迟。

#### Diag-5：固定参数探索性证据忠实度案例审计与数据集捷径基线
- **探索性证据忠实度审计（Case-Level Mechanistic Audit，完全可复现冻结规格）**：明确定位为**探索性机理案例审计**（不作大样本统计推断）。从 `diag_split` 按以下冻结规则抽取 **20 例**：
  - **抽样种子与精确配额**：固定 `seed = 2026`，按 `sample_id` 排序后分层抽取：**4 例 B2 (FN) + 4 例 B3 (FP) + 4 例 B6/B7 (低中框) + 4 例 B8 (高框低掩码) + 4 例 B9/B4 (成功对照，2 假 + 2 真)**；
  - **冻结替换来源**：① 同数据集按**精确 L1 像素尺寸距离 `d(i, j) = |W_i - W_j| + |H_i - H_j|` 最小（平局按字典序最小 `sample_id` 破平）**选取的真实图对应工具图（`donor_real`）；② 中性均值灰图（`mean_gray`，像素值取当前工具图全局均值）；
  - **冻结目标区与等面积背景对照区（唯一确定扫描算法）**：假图目标区为 `GT Mask` 膨胀 8 px 区域（真图 FP/TN 目标区为模型预测框或无框时中心 25% 区域）；记目标区最小外接矩形尺寸为 `(w_t, h_t)`（钳位至 `[32, 416]` px）。等面积背景对照块按比例因子 `factor ∈ {1.0, 0.75, 0.50}` 依次扫描，每级候选像素尺寸精确取整为 **`w_k = max(16, int(math.floor(w_t * factor)))`、`h_k = max(16, int(math.floor(h_t * factor)))`**（如 `33×0.75 → 24 px`），在 832×832 网格上以固定步长 **`stride = 16 px`** 自上而下、自左向右扫描，选取**首个与目标区重叠像素为 0 的矩形块**；若三级比例均无合格块，标记 `bg_control_available=false` 并显式记录（绝不静默替代）；
  - **冻结遮蔽强度**：在目标区与对照区分别以 **50% 线性混合** 与 **100% 完整替换** 生成反事实工具图，固定原 prompt 与解码种子重跑 Agent，记录 verdict 翻转率与 bbox IoU 偏移。
- **低成本数据集捷径基线（Shortcut Audit，折内填充）**：对每个有真假双类的新测试集（`MagicBrush`、`OpenSDID`、`AutoSplice`、合成配对退化集），直接从原始编码载荷提取 **图像宽高、长宽比、文件字节数、封装格式、JPEG 量化表统计（缺失保持 `NaN`，`SimpleImputer(median)` 位于 `GroupKFold` 每折 Pipeline 内部）** 拟合轻量分类器。若 OOF AUC > 0.70，则在主结果旁强制增补 **同编码与几何分布匹配子集** 与排除明细表；对于**零真图纯假集（如 `OSN-DSO / OSN-Columbia`）**，门禁显式识别并放行 `estimable=false (pure_fake)` 状态，避免误阻塞。

---

## 3. 评测分母冻结、扩展评测器与工程执行合同（适配 4090 D + 150 GB 扩容数据盘）

### 3.1 冻结评测分母与双口径对账规则（解决 P0-6）

1. **分类与极小掩码分母冻结**：
   - 主实验**保留所有已核验标签的真假样本**，绝不因 `mask_to_bbox.py` 的形态学开运算或 `<0.05%` 面积阈值丢弃篡改样本而扭曲分类与定位分母。
   - 独立生成一份 **无开运算、无面积过滤的诊断 GT 框**，同步登记每张篡改图在 **原生分辨率** 与 **`832×832` 尺度**下的有效前景像素数与连通分量数；对“原生有效但缩放到 832 后消失”的样本，分类照常计入、在原生分辨率明确计分，并在 832 协议下登记状态。官方过滤口径分数与保留小目标口径分数**并列标注汇报**。
   - **`Korus` 三值 GT 规范**：原始 Korus 掩码含白（确定篡改）/灰（边界不确定）/黑（背景）三值，主口径须先核验官方 `korus_tp.zip` 已采用的二值化策略（是否合并灰白），并在报告中额外列出“仅白色语义变化”敏感性结果；所有数据集均须先审读源掩码编码与极性，再统一映射为 `0/255`，禁止无脑一刀切 `>127`。
2. **严谨解析与空掩码防畸变**：
   - 扩展评测器 `eval/run_extended_eval.py` 必须解析显式 `<answer>` 中的真实判决（修复官方 `evaluate.py` 把 `"not manipulated"` 误判为 `fake`、空答复默认落为 `real` 的漏洞），显式计数并隔离：`invalid_response`、`fake_without_valid_bbox`、`missing_sam2_mask_file`、`empty_pred_mask`、`invalid_gt_mask`。
   - **严格区分模型漏检与执行故障**：只有有效非空 GT 上的**分类 FN** 才按全黑掩码计 0 分；若模型已判 `fake` 且输出合法框但缺少预测掩码文件，判定为 **执行错误（阻断计分或自动补跑）**，严禁静默当全黑计分！彻底堵死“损坏 GT + 缺失预测图双全黑产生 `IoU=1.0, F1=0.0`”的畸变。
   - **回归对账门禁**：部署 `eval/run_extended_eval.py` 后，第一步必须在现有 1,720 条 `CASIA v1` 轨迹上与官方 `eval/evaluate.py` 做**逐样本对账**，将所有官方口径与扩展口径差异项逐条解释对齐后，方可评测新数据集。
3. **主表统计规范**：
   - 分类主报：`TP / FP / TN / FN`、无效输出数、`ACC`、`Balanced_ACC`、`Fake_F1`、`Fake_Recall (TPR)`、`Real_Spec (TNR)`、`FPR`，并列标出阳性率（Prevalence）；纯假图集仅报 `Fake_Recall` 与 `FN 率`；硬标签无连续分数，主表 **`AUC = N/A`**（若后续接入连续概率分基线，再在同口径冻结阈值对比）。
   - 定位主报：全部合格假图（`all_qualified_tampered`）上的单图宏平均 `Pixel_F1` / `Pixel_IoU` / `BBox_IoU`，并严格并列汇报 **`All-Classification-TP`**（含 B5 无有效框按 0 分计）与 **`Valid-BBox-TP`**（剔除 B5）两套子集均值及其分母 `n`（同步提供 832 官方框、832 诊断框与原生分辨率诊断评分）。
   - 显著性与多重比较：每类实验预注册主终点与最小有意义差异（同时汇报实际有效聚类组数及对应 80% 效力 MDE）；A/B 差值统一报 `source_group_id` 级 **配对 Cluster Bootstrap 95% CI（原样本点估计 + 折内同组重算指标差）**；细粒度分层均标明 `n` 并将探索性多次比较作标注或 FDR 校正。

### 3.2 外部数据集标准入口与防碰撞工程合同（解决 P0-7）

1. **禁止使用 `INFERENCE_DATASETS=all`**：所有新数据集运行均显式传递 `--datasets <ds1> <ds2> ...`，避免命中 `config_inference.py` 硬编码列表。
2. **显式清单驱动，不依赖 `config_eval.py` 静态列表**：
   - `eval/run_extended_eval.py` 从显式传入的 `--manifest` 与数据集映射表构建 GT 索引，明确区分 `official` 复现输出与 `extended` 诊断输出目录；不误以为 `check_setup.py` 会读取 `CONSOLIDATED_DATASET_PATH`（统一将独立套件的 manifest 置于该套件 `EVAL_DATA_ROOT/eval_dataset.json` 下，使 `check_setup.py` 原生生效）。
3. **套件内绝对防重名（Stem 全局唯一）**：
   - 适配脚本导出图片时，将稳定唯一 ID 编入文件名 stem：`<dataset>__<source_group_id>__<sample_id>.<ext>`，确保同一数据集下原图、3 套工具图、GT Mask 与 `pred_masks/<dataset>/<stem>.png` 严格 1-to-1 对应；校验工具图 JSON 索引全部使用规范化绝对/标准相对路径且映射唯一，彻底杜绝 `ToolMapLoader` 的 `basename` 回退串台。
4. **独立缓存键与故障注入冒烟测试**：
   - 每个 `(seed, condition, retry)` 使用独立输出目录；工具图缓存键包含 `(input_pixel_sha256, tool_name, tool_version, tool_params)`。
   - 正式跑批前运行**综合性冒烟测试**，显式覆盖：`TP / FN / FP` 路径、故意制造的重名源图、极小 GT 样本、无框全图假图、以及故意缺失某张工具图，断言成功分支与报错阻断分支行为完全符合预期。

### 3.3 单卡 4090 D + 150 GB 扩容盘（Phase 0 实测可用 `99.482 GiB`）磁盘规划估算、可执行 `df` 硬门禁与 GPU 串行隔离

1. **分阶段磁盘规划估算与运行时批前准入 + 写入前双底线 `df` 硬门禁（所有单图 `MB` 系数统一按十进制 `1 GB = 1,000 MB` 作工程规划估算，运行时由批前准入 + 写入前双底线可执行 `df -B1` 门禁 + 全类固定 FIFO 回收规则兜底，不以样本均值估算冒充绝对字节证明）**：
   - 经 Phase 0 最终冒烟实测（`smoke_benchmark.json`），`/root/autodl-tmp` 总容量 **150 GB（实测可用 `99.482 GiB ≈ 106.82 GB` 十进制，已含落盘的 `AutoSplice.zip` `473,548,367 B ≈ 0.474 GB` 与 `ImageForgeriesOSN_Dataset.zip` `3,012,678,913 B ≈ 3.013 GB / 2.806 GiB`）**，系统内存 **503 GiB**，`/` 系统盘余 29 GB。基于 Phase 0 实测均值（工具图均值 `2.393 MB`、预算规划系数取 `2.54 MB`；综合条件图规划系数取 `3.8 MB`；单条轨迹+预测掩码实测均值 `~13.8 KB`、规划系数取 `0.02 MB`），三阶段**全保留规划估算（Planning Estimates）**如下：
     - **Phase 1 规划估算（核算 `23.2968 GB`，规划目标 `≤ 26 GB`）**：4 核心集（`MagicBrush Turn-1` 1,070 + `OpenSDID Partial` 1,800 + `Korus` 440 + `Columbia` 363 = 3,673 图）+ 真实 OSN（`OSN-DSO` 100×5 + `OSN-Columbia` 160×5 = 1,300 图）+ 合成复合退化（仅 1 条复合链：`Columbia` 363 + `MagicBrush Turn-1` 分层 400 = 763 退化图，Clean 按缓存键复用）= `5,736 × 3.8 MB = 21.7968 GB` + `TruFor` 权重与缓存 `1.5000 GB` = **`23.2968 GB`**；
     - **Phase 2 规划估算（零缓存复用假设核算 `20.7407 GB`，规划目标 `≤ 22 GB`）**：`Diag-1` 样本硬上限严格锁定 `N_diag1 ≤ 630`（`Korus diag_split` 硬截断 `≤ 330` + `MagicBrush/AutoSplice Q75 diag_split` 硬截断 `≤ 300`），且**全部 5 套三工具完整分支（`B0 / B1 / B2 / B3a / B3b`）在 Phase 2 按综合规划系数 `3.8 MB/图/分支` 从零独立估算（零 Phase 1 缓存复用折扣，完整覆盖 `AutoSplice Q75` 等未在 Phase 1 生成工具图的源图导出、各分支中间图与全部三套工具图；其中 B1 原生无损 PNG 副本在校验落盘 B1 工具图后即时清理，其清理前瞬时峰值明确归入下方 12 GB 串行临时池）**：`630 × 5 × 3.8 MB = 11.9700 GB` + 2 组单图 FFT 对照分支 `B0_fft_matched / B3b_fft_matched`（单图按 `2.54 / 3 ≈ 0.85 MB/图` 规划估算：`630 × 2 × 0.85 MB = 1.0710 GB`，`Diag-1` 条件与工具图小计 `13.0410 GB`）+ **Phase 2 零复用折扣逐臂推理轨迹与掩码估算**：① Diag-1 全部 7 臂（`B0 / B1 / B2 / B3a / B3b / B0_fft_matched / B3b_fft_matched`：`≤ 630 × 7 = 4,410` 次）；② Diag-2 全部 5 组掩码配置（预测框 `box-only / box+grid / 矩形填充` + 诊断 GT 框 `box-only / box+grid`）× Phase 1 全部假图绝对上界（核心 4 集 `535+900+220+180=1,835` + OSN `500+800=1,300` + 合成 `180+200=380` = `3,515` 张，`diag_split` 有效框 TP 必 `≤ 3,515`：`5 × 3,515 = 17,575` 次）；③ Diag-3/4 全部 20 个逐一列举臂（10 个主对照 `RGB-only / ELA / NPP / FFT / ELA+NPP / ELA+FFT / Fixed Triple / Native / Adaptive(native T1) / Random-Matched-M(native T1)` + 固定 `T1=ELA` 2 子臂 + `K_zoom≤1` 敏感性 2 子臂 + `K_forensic ∈ {0,1,2}` 硬预算曲线在 `K_zoom=0` 与 `K_zoom≤1` 下的 6 档：`20 × 3 × 350 = 21,000` 次）——三项合计 **`≤ 42,985` 次**，按规划系数 `0.02 MB/次` 估算 **`42,985 × 0.02 MB = 0.8597 GB`** + 合成 9 档单因素（严格限定 `diag_split` 200 图子集：`1,800 × 3.8 MB = 6.8400 GB`）；合计 `11.9700 + 1.0710 + 0.8597 + 6.8400 =` **`20.7407 GB`**；
     - **Phase 3 规划估算（含可选 OSN 归档核算 `24.4226–26.7026 GB`，规划目标 `≤ 27 GB`）**：`MagicBrush Turn-2/3`（`518`）+ `AutoSplice`（600 基础配对 × Q100/Q75 两档 = `1,800–2,400` 条件图）+ `CocoGlide / COVERAGE / DSO-1`（`1,424`）+ `Full-AIGC`（`1,600`）= **`5,342–5,942` 条件图 × `3.8 MB` = `20.2996–22.5796 GB`** + **`confirm_split` 解封复跑预留 `3.5000 GB`**（~0.5 GB 轨迹/掩码 + 3.0 GB 留给 Phase 2 仅在 `diag_split` 生成的新增分支工具图重算）+ **3,250 次复用工具图额外推理产物**（`COVERAGE 第 2/3 种子 400 + DSO-1 第 2/3 种子 400 + COVERAGE/DSO-1 贪心解码 temp=0.0 对照 400 + OpenSDI Entire 第 2 套 Prompt 600 + Fixed Triple 450 + Tiny-GenImage 第 2 套 Prompt 1,000 = 3,250 次`，按 `0.02 MB/次` = **`0.0650 GB`**）+ **可选 `OSN-CASIA`（`920 × 5 = 4,600`）与 `OSN-NIST16`（`564 × 5 = 2,820`）共 `7,420` 份永久保留的轻量轨迹与掩码归档**（`7,420 × 0.02 MB =` **`0.1484 GB`**）+ **`Diag-5` 反事实遮蔽审计产物**（`20 例 × 2 替换源 × 2 区域 × 2 强度 = 160` 组反事实条件，`160 × 2.54 MB = 0.4064 GB` + 轨迹 `160 × 0.02 MB = 0.0032 GB` = **`0.4096 GB`**）；合计 **`24.4226–26.7026 GB`**（高端距 `27 GB` 目标尚余 `0.2974 GB`）；
     - **串行共享瞬时峰值池（独立硬配额 `≤ 12,000,000,000 B = 12 GB`，严禁并发叠加）**：以下三类临时产物通过独占文件锁 `/root/autodl-tmp/.fv_disk_gate.lock` 严格串行互斥、共享同一 **`12 GB` 串行临时池**：① **Phase 1–3 新增拉取的 HF 原始数据与模型权重归档（含 `MagicBrush / OpenSDI_test / Tiny-GenImage` Parquet、5 个锚点 ZIP 及 `TruFor_weights.zip` `260.88 MB`）**——全部由 `pinned_revisions.json` 固定 commit SHA 可重拉；严格单批拉取至临时池，其中数据集原包在完成样本导出与像素 SHA-256 校验落盘后立即删除临时池中的原包与 HF 缓存，**`TruFor_weights.zip` 在完成官方 MD5（`7bee48f3476c75616c3c5721ab256ff8`）校验、解包权重（`~281 MB`）迁入 Phase 1 的 `1.5000 GB` TruFor 稳态额度并登记解包权重 SHA-256（`results/phase1/trufor_weights_lock.json`）后，立即删除临时池中的 `TruFor_weights.zip` 与 HF 缓存副本**，绝不滞留；② **Diag-1 `B1` 原生尺寸无损 PNG 清理前瞬时副本**（Korus 1080p 未压缩 RGB 上界 `1920×1080×3 ≈ 6.22 MB × 330 ≈ 2.05 GB`，校验生成 B1 三工具图后即刻清理）；③ **可选 `OSN-CASIA / OSN-NIST16` 中间条件图**（单平台跑完并归档轻量轨迹/掩码后即刻清理）。任何时刻仅允许上述三类中的单一临时批次存在，完成后必须清理并经 `df -B1` 确认释放，方可进入下一临时批次。
     - **规划估算汇总与写入前可执行硬门禁（完全对账至 `106,818,383,872 B` 可用基线）**：
       - **新增永久原始压缩包增量 = `0 GB`**：永久保留的两份非 HF 外部原包（`ImageForgeriesOSN_Dataset.zip` `3,012,678,913 B ≈ 3.013 GB` 与 `AutoSplice.zip` `473,548,367 B ≈ 0.474 GB`，合计 `3.486 GB`）以及 `CASIA v1/v2` 原包**均已落盘并计入 Phase 0 已用空间，不占用剩余 `106,818,383,872 B` 可用空间**；Phase 1–3 所有新增 HF 数据集原包与 `TruFor_weights.zip` 均按上述生命周期在 `12 GB` 串行临时池内完成校验/导出/解包后即清（仅解包后的 TruFor 权重归入 Phase 1 稳态 `1.5000 GB`），因此**无未入账的新增永久原包**。
       - **总账核对**：三阶段稳态规划目标 `26 + 22 + 27 = 75 GB`（逐项估算 `68.4601–70.7401 GB`）+ 独立串行临时池配额 `12 GB` = **`87.000 GB`**；叠加 **`15 GiB = 16.106127360 GB`** 运行期安全水位底线，总需求 `87.000 + 16.106127360 =` **`103.106127360 GB ≤ 106.818383872 GB`**（在规划上限与 15 GiB 底线之上仍留 **`3.712 GB`** 净余量；相对逐项高端估算 `70.7401 + 12 + 16.1061 = 98.8462 GB` 留 **`7.972 GB`** 净余量）。
       - **批前准入 + 写入前（Pre-Write）双底线可执行 `df -B1` 硬门禁（互斥锁 + 实测块分配单位 + 完整产物清单）**：
         - **串行互斥锁与边界声明**：本评测流水线所有落盘步骤均持有 `/root/autodl-tmp/.fv_disk_gate.lock` 独占 `flock` 锁，消除流水线内部检查到写入（TOCTOU）期间的并发写竞争（注：宿主机内核或容器外非本流水线进程的突发占用由 `15 GiB` 安全底线吸收缓冲，不作操作系统级不可突破承诺）。
         - **批前准入预留与独立临时池配额**：每批启动前确定性计算**批前准入与回收目标** `batch_reserved_bytes = n_images * per_image_reserve_bytes`（普通 832 套件取 `12,000,000 B/图`，含 1080p 原生/B1 套件取 `32,000,000 B/图`），仅用于批前放行检查与触发 FIFO 回收，**不作为稳态写入期的硬拦截上限**（彻底消除极端病理掩码产生超大元数据在磁盘空间充足时被误拦截的可能）；临时池写入实行**独立配额账本 `temp_pool_used_bytes <= 12,000,000,000 B`**（不与稳态准入预留混算）。
         - **① 批前放行门禁**：在持有互斥锁状态下实测 `df -B1 /root/autodl-tmp`，必须满足 `avail_bytes >= 15 GiB (16,106,127,360 B) + batch_reserved_bytes + (12,000,000,000 B 若本批使用临时池，否则 0)`；
         - **② 写入前按实测分配单位对齐的逐块硬门禁（Pre-Write Allocation-Aligned Guard）**：启动时在目标盘 `/root/autodl-tmp` 写入 1 字节探针文件并 `fsync` 实测最小分配单位 **`A = max(os.statvfs("/root/autodl-tmp").f_frsize, probe_1B_st_blocks * 512)`**（已在远端 XFS `/root/autodl-tmp` 实测 `f_frsize = 4,096 B`、`1B_alloc_bytes = 4,096 B`，即 `A = 4,096 B`）。对导出、元数据落盘、下载、解压、工具图生成、工具索引写入、两路日志落盘与归档等一切落盘动作，**在执行实际写入前**按该写入单元包含的全部待写文件字节上界列表 `[s_1, ..., s_m]` 计算块分配上界 **`guarded_bytes = Σ_{j=1..m} (ceil(max(1, s_j) / A) * A + A) + ceil((Σ s_j) * 0.05)`**（每文件向上取整到实测分配单位 `A` 再额外预留 `1 × A` 目录项/extent 块开销；例如 64 个 128 B 小文件按 `A=4,096` 预留 `524,698 B ≥ 262,144 B` 实际块分配）。其中：已知文件/HTTP `Content-Length`/ZIP `file_size` 取精确字节；内存编码图像、全部 JSON/JSONL 元数据、**以及三份工具索引 JSON（`ela / fft / npp`）与 `tool_map_cache_keys.json` 均先在内存中序列化，按各文件精确 `len(buf)` 逐文件经写前门禁放行后再落盘**；调用外部工具图生成器前**确定性拆分为 `k = min(remaining_images, 64)` 张子批**，同时对**工具服务日志**与**生成器子进程日志**两路落盘**各自独立施加硬上限 `L_max_service = 10,485,760 B`（10 MiB）与 `L_max_generator = 10,485,760 B`（10 MiB）**（超额字节截断不写盘），将该子批产生的全部未提前序列化产物——`3k` 个工具图文件（单图未压缩 `W × H × 3`）以及两路日志独立上界 `L_max_service`、`L_max_generator`——完整纳入写前 `[s_1, ..., s_m]`（而三份工具索引与缓存键 JSON 在生成完成序列化后按精确 `len(buf)` 单独走写前门禁）！子批/写入完成后，使用 **`du -B1`（文件系统实际分配块字节，等价于逐文件 `st_blocks × 512`，严禁使用表观大小 `du -sb`）** 实测实际分配增量并更新账本（`temp_pool_used_bytes` 与诊断用稳态累计计数）。每次写入前实测 `df -B1` 并**同时强制断言两项真实物理底线**：
           - `avail_bytes - guarded_bytes >= 15 GiB (16,106,127,360 B)`（任何落盘均不可穿透 15 GiB 水位，即使极端病理掩码产生超大元数据，空间充足放行、空间不足则写前拦截）；
           - `temp_pool_used_bytes + guarded_bytes <= 12,000,000,000 B`（若写入目标位于临时池）。
           任一项不成立时，**在落盘之前立即拦截并返回非零退出码（`DISK_PREWRITE_GATE_BLOCKED`）**！
         - **③ 固定确定性回收顺序（单一主键 + 回退）与耗尽退出规则**：若批前门禁不达标，严格按以下唯一顺序逐目录回收已完成套件的可重建中间产物并在每项清理后复测 `df -B1`：`(a) 已完成套件的 B1 原生 PNG 临时目录与临时解压/HF 缓存目录` → `(b) 已完成更早套件的三套工具图目录` → `(c) 已完成更早套件的 832 缩放图副本`。上述 `(a)(b)(c)` 三类内部采用**完全统一的唯一排序键**：**主键 = 目录内 `.suite_complete.json` 记录的 `completed_at_utc`（升序 FIFO）；回退键（仅当 `.suite_complete.json` 缺失时启用）= 目录 `os.stat(path).st_mtime_ns`（升序 FIFO）；平局打破 = 绝对路径字典序（升序）**。**永久禁止删除两类资产**：① **轻量评测证据**（manifest、`tool_map_cache_keys.json`、推理轨迹、预测掩码与评测报告，全程估算 `< 3 GB`）；② **Phase 0 已落盘的非 HF 原始压缩包**（`ImageForgeriesOSN_Dataset.zip` `3.013 GB` + `AutoSplice.zip` `0.474 GB` 及 `CASIA` 原包，均已计入 Phase 0 已用空间、不占新增预算）。**若 `(a)(b)(c)` 全部可回收项耗尽后 `avail_bytes` 仍未满足批前门禁，启动器必须打印 `DISK_GATE_EXHAUSTED` 诊断表并以非零退出码终止，严禁强行启动！** 全部外部缓存强制落盘 `/root/autodl-tmp`（`HF_HOME` / `HF_HUB_CACHE` / `HF_DATASETS_CACHE` / `HF_XET_CACHE` / `TMPDIR`）。
2. **独立套件隔离与缓存键严格核验**：
   - 严格维持**每套件独立 `EVAL_DATA_ROOT`**；工具图复用或 `--skip-tool-maps` 前必须逐项验证 `tool_map_cache_keys.json` 中的 `(input_pixel_sha256, tool_name, tool_version, tool_params)` 与产物文件 SHA-256，不匹配直接非零阻断，杜绝按路径盲目跳过。
3. **严格 GPU 串行隔离与 Phase 0 两级 64 图容量门禁（24 GB VRAM，统一 `≤ 10 MiB 且 0 compute apps`）**：
   - Phase 0 实测 4090 D（24,564 MiB）峰值显存：工具服务 **4,974–5,142 MiB**、Agent (vLLM) **20,918 MiB**（仅余 **3,646 MiB ≈ 3.56 GiB**）、SAM2 **2,258 MiB**。
   - **Phase 0 两级容量门禁（均须在 Phase 0 闭环通过后方可进入 Step 1.0）**：
     - ① **Phase 0 门禁 A（Agent 批容量）**：64 图官方 `batch_size=64`（`cls_only`）实测峰值 `20,918 / 24,564 MiB`；
     - ② **Phase 0 门禁 B（定位全链路容量）**：在真实 PNG 导出格式、固定 Prompt、多轮轨迹与 **SAM2 开启** 的 64 图套件上完成完整 `Tools → Agent(batch=64) → SAM2 → Extended Eval (exit 0)` 验收，每阶段结束后强制断言 **`nvidia-smi` 查询成功且显存 `≤ 10 MiB` 且 `compute_apps == []`**（查询失败一律判非空闲并报错）。
   - **专属 PGID 与异常清理**：后台取证服务由当前套件独立 PGID 持有，通过 `try/finally` 与 `SIGTERM/SIGINT` 处理器确保无论正常完成或异常中断均精准回收进程组并释放端口与显存。
   - **Stage 1 / Stage 2 / Stage 3 串行铁律**：工具图服务彻底退出且实测 GPU 空闲（`≤ 10 MiB / 0 compute apps / query_ok=True`）后启动 vLLM（固定 prompt 走 `run_fixed_prompt_inference.py` 且缺失/空 `--prompt-map` 一律非零拒绝），Agent 退出且实测 GPU 空闲后再启动 SAM2。
4. **按 Split 严格隔离的可重建归档原则（独立证据包）**：
   - 每完成一个测试套件，在 `inference_outputs/ext_eval_<phase>_<suite>/` 归档完整轻量证据包（代码 commit/patch 哈希、固定 `sample_id` + `source_group_id` 清单及变换参数、原图与 GT Mask 像素 SHA-256 指纹、推理轨迹 JSON、预测掩码、逐样本指标明细表、双报告与案例图册）。**硬隔离条款（与 §1.2 一致）**：在 Phase 1–2 期间，上述常规证据包及案例图册**严格仅包含 `diag_split` 样本**；若同步生成了 `confirm_split` 原始推理轨迹/预测掩码，须在评测前直接打包移入 `results/phase1/_sealed_confirm_predictions.tar.gz` 并删除非密封副本，**绝不在 Phase 1–2 生成任何 `confirm_split` 或含其贡献的逐样本分数、汇总指标与案例图册**，直至 Phase 3 原型冻结后统一解封。在 Phase 0 实测 `99.482 GiB` 可用空间下按 §3.3 规划目标（≤75 GB 稳态 / ≤87 GB 叠加临时池，新增永久原包为 0 GB）与写入前按实测分配单位对齐的 `df -B1` 硬门禁（批前准入放行、写入前校验 `15 GiB` 底线并在写入目标位于临时池时同步校验独立 `12 GB` 临时池配额，否则拦截 `DISK_PREWRITE_GATE_BLOCKED`、全类固定 FIFO 回收排序与 `DISK_GATE_EXHAUSTED` 非零退出）保留核心原图、GT 与工具图。

---

## 4. 精确核算的分阶段执行路线图（小而尖优先 · 先验证后扩量）

> **样本数与推理次数精确区分**（修正初版估算误差）：下表严格区分 **唯一样本数（Unique Samples）** 与 **实际 Agent 推理总任务数（Inference Runs，含多条件/多种子/多提示词）**；具体单卡工时与磁盘峰值以 **Phase 0.5 冒烟实测系数** 为准，不作拍脑袋承诺。

| 阶段 | 执行范围与精确样本/任务核算 | 阶段核心验收门禁（Go / No-Go） |
| --- | --- | --- |
| **Phase 0：版本锁定、缓存定向、对账基线与两级容量验收** | ① 锁定远端源码哈希（含上游 `d99ed6b` 差异与 4 个权重 SHA-256）及生效 `HF_*/TMPDIR`；<br>② 完成 `CASIA v1`（1,720 张）↔ 公开 `CASIA v2` 归档（12,614 张）全量无截断审计；<br>③ 部署 `adapt_external_datasets.py`、`run_fixed_prompt_inference.py`、`run_extended_eval.py`、`run_suite_pipeline.py`、`shortcut_baseline.py`；<br>④ 在 1,720 条轨迹上完成**官方函数级逐样本回归对账**（非零退出）与 **800 组底图家族 Bootstrap CI**（含修正后的配对 Cluster Bootstrap）；<br>⑤ 跑通综合故障注入冒烟（含固定 Prompt 乱序子集真实轨迹、缺失/空映射 CLI 非零拒止、OpenSDID 严苛合同、原生分辨率 GT 评分、`≤10 MiB` GPU 空闲门禁、缓存键校验）以及 **64 图全链路定位（含 SAM2）容量验收**。 | ✅ 官方逐样本对账零偏差；<br>✅ 全部 P0 工程门禁与两级 64 图容量验收通过；<br>✅ `CASIA v1` 锁定为复现锚点，获准 push 并进入 Step 1.0。 |
| **Phase 1：前置全域冻结（Step 1.0）+ 核心基准评测（确认集严格密封）** | **Step 1.0（看结果前全域强制冻结）**：① 按 `pinned_revisions.json` 拉取/索引 Phase 1–3 全域数据与元数据（含 `MagicBrush`、`OpenSDID Partial+Entire`、`Korus`、`Columbia`、`DSO-1`、`COVERAGE`、`CocoGlide`、`AutoSplice Q100/Q75`、`Tiny-GenImage`、`OSN-DSO/Columbia` 及可选 `OSN-CASIA/NIST16`）并核验 OpenSDID 六层配额/底图联表、Korus 三值 GT 规则；② 按冻结四项机械阈值（EXIF + AR + NCC + 平移/裁边阻断）产出 `osn_alignment_audit.json`；③ 构建全域 `source_group_id` 联表（无法可靠映射样本记为单样本组写入 `unmapped_singleton_audit.json`），**SHA-256 冻结 75% `diag_split` / 25% `confirm_split`（`global_split_lock.json`）**；④ 在 **`diag_split`** 上完成 `TruFor` 20 图预验收（10 真假混合 + 10 纯假，核验双类输出、纯假 `null` 豁免与共同定位分母）。<br>**Step 1.1（零反推泄露基线运行：仅归档与展示 `diag_split`）**：<br>① **现代局部编辑**：`MagicBrush Turn-1`（1,070 样本）+ `OpenSDID Partial`（SDXL/SD3/Flux 各 300 真 + 300 假 = 1,800 样本）；<br>② **物理/高清锚点**：`Korus`（440）+ `Columbia`（363）；<br>③ **真平台纯假退化**：`OSN-DSO`（100×5 = 500）+ `OSN-Columbia`（160×5 = 800），主终点为配对 `ΔFake_Recall` 与共同配对分母下的对齐后 `Δ定位`；<br>④ **合成复合真假退化（答 FPR）**：`Columbia`（363）+ `MagicBrush Turn-1` 分层 400（1 条固定复合链 vs Clean 复用）；<br>⑤ 同协议外部基线 `TruFor`（固定 0.5 阈值；纯假集同合同输出 `null`）+ 折内填充捷径基线（纯假集放行 `estimable=false`）；<br>⑥ **按 split 隔离归档**：`confirm_split` 原始预测与掩码直接封存至 `_sealed_confirm_predictions.tar.gz` 并清理非密封副本，Phase 1 常规证据包、案例图册与报告绝不含任何 `confirm_split` 贡献！ | ✅ `global_split_lock.json` 在首条推理前已冻结；<br>✅ 输出 **`diag_split`（75%）基线主表与 9 桶拆解**（并列 `All-Classification-TP` 与 `Valid-BBox-TP`），`confirm_split` 零暴露、零反推泄露！ |
| **Phase 2：关键机制控制干预（仅在 `diag_split` 上收敛主线！）** | 基于 Phase 1 `diag_split` 暴露的真实短板，开展 3 组可证伪控制实验（严格锁定 prompt 与缓存键，**绝不触碰 `confirm_split`**）：<br>① **Diag-3（冻结可复现工具干预）**：在 `diag_split` 的 `MagicBrush Turn-1`、`OpenSDID Partial`、退化子集（每域 250–350 图，明示探索性效力 `MDE ≈ 4.7–5.6 pp` 及实际聚类 `G_eff`）上跑 `RGB-only` / `Fixed ELA` / `Fixed NPP` / `Fixed FFT` / `Fixed Dual` / **`Fixed Triple (ELA+NPP+FFT)`** / `Native Agent` / **`Post-Probe-1 Triggered Second-Probe (C1 OR C2, K_zoom=0)`** / **共享前缀且精确匹配 `M_t` 配额的 `Random-Matched-M`**（外加 `K_zoom ≤ 1` 敏感性子臂）；同步跑 `K_forensic=0/1/2` 硬预算曲线与 9 档合成单因素敏感性（仅在 `diag_split` 200 图子集）；<br>② **Diag-1（像素流水线解耦）**：`Korus`（`diag_split` 硬截断 `≤ 330`）+ `MagicBrush/AutoSplice Q75`（`diag_split` 硬截断 `≤ 300`，合计严格 `≤ 630`）五分支 A/B（原生 / PNG 阴性 / 等比 / 官方原格式 832 / 832 PNG，全部 5 分支在 Phase 2 独立计费、零 Phase 1 缓存复用折扣 + **双分支同步锁定显示动态范围的 `B0_fft_matched` vs `B3b_fft_matched` 对照**）；<br>③ **Diag-2（SAM2 反事实双分母）**：在 `diag_split` **全部 `Valid-BBox-TP` 与桶 (8)** 上同时跑 `box-only` / `box+grid` / `矩形填充`（同时评估条件增益与总体净收益）。 | ✅ **核心决策门禁（仅基于 `diag_split`）**：用配对 Cluster Bootstrap 95% CI 量化对比各候选主线的实测净收益，锁定局部篡改主线原型参数！ |
| **Phase 3：拓展补齐、全图 AIGC 边界探索与确认集最终解封验收** | **先在 `diag_split` 完成全部拓展补齐与原型最终冻结，最后一次性解封 `confirm_split`**：<br>① **`MagicBrush` 多轮补齐**：Turn-2/3 剩余 518 假图（合并共 1,588 唯一任务）+ 50–100 例终态变化复核；<br>② **`AutoSplice`**：官方全量包 **600 基础配对 × Q100/Q75 两档**（600 或 1,200 真图 + 1,200 假图条件图，核验真图编码历史）；<br>③ **其余校准锚点 + 多种子纯解码方差**：`CocoGlide`（1,024）+ `COVERAGE`（200 × 3 种子，同 `pair_id → prompt_id`）+ `DSO-1`（200 × 3 种子，同 `pair_id → prompt_id`）；<br>④ **全图 AIGC 双 Prompt + `Fixed Triple` 边界探索（在解封前先于 `diag_split` 完成）**：`OpenSDI Entire`（600 × 2 Prompt，另在 `diag_split` 450 样本上补跑 **`Task-Aligned + Fixed Triple (ELA+NPP+FFT)`** 检验预注册高漏检判据 `Fake_Recall < 0.70`）+ `Tiny-GenImage`（1,000 × 2 Prompt，均设 `INFERENCE_USE_SAM2=0`）；<br>⑤ **OSN 域内敏感性补齐**（严格在 §3.3 的 12 GB 串行瞬时池内逐平台单批跑 `OSN-CASIA` / `OSN-NIST16`，每平台跑完即清中间工具图）；<br>⑥ **Diag-5（冻结参数探索性案例审计）**：`diag_split` 上固定 `seed=2026`、明确 4/4/4/4/4 桶配额、L1 尺寸最近真实替换图与 `stride=16` 背景块扫描的 20 例工具图反事实遮蔽测试；<br>⑦ **最终解封 `confirm_split`（25%）与全集主表发布**：在全部原型与判据冻结后解封 `_sealed_confirm_predictions.tar.gz`（并在预留的 3.5 GB 确认集额度内补算获胜分支缺失的工具图），按 §2.5 Diag-3 预注册的完备四档分区与主门禁/副护栏联合判据执行最终配对验证，并汇总发布完整论文主表。 | ✅ 完成全景评测主表 + 密封 `confirm_split` 零泄露独立确认结论（含 `G_eff`、实测 MDE 与 Cluster Bootstrap 95% CI）；<br>✅ 输出最终诊断与毕设主线定稿报告。 |

---

## 5. 从实验证据到毕设创新主线的决策收敛规则

> **收敛铁律**：不预设答案，严格依据 **Phase 1–2 的控制干预实测净收益** 决定毕业论文（[backgr.md](./backgr.md)）的主攻方向；同时若路线涉及「多尺度物理线索纠偏 + SAM」，必须在论文相关工作与消融中明确界定与任务书参考文献 `[4]` **`Propose and Rectify`（IEEE TIFS 2026）** 的方法差异。

| 控制实验实测触发条件（须经独立底图检验） | 确认的核心根因 | 收敛的毕设主攻创新方向 |
| --- | --- | --- |
| **触发条件 1**：在 `Diag-3`（`diag_split`）中，**冻结的 `Post-Probe-1 Triggered Second-Probe (C1 OR C2, K_zoom=0)`** 在共享前缀、精确匹配有限样本调用配额 `M_t` 的 **`Random-Matched-M`** 对照下获得稳定正净挽回（Cluster Bootstrap 95% CI 下界 > 0），且显著优于 `Native Agent` 与单工具 | ForgeryVCR 策略存在严重**单探针短视与工具分布失衡**，面对退化或域偏移缺乏矛盾证据复核能力 | **主线 A（最契合任务书核心难点）**：**预算受限的自适应多探针调度与多源冲突消解框架** — 结合图像退化/域感知先验、首探针置信度/信噪比门控与二次主动核验 |
| **触发条件 2**：`Diag-3`（`diag_split`）中的 **`Fixed Triple (ELA + NPP + FFT)`** 分支显示即使强制给定全部三种现有工具，现代局部扩散（`OpenSDID Partial SD3/Flux`）漏检率依然居高不下（如 `Fake_Recall < 0.70`）；*附：全图 AIGC 边界问题将在 Phase 3 解封确认集前，通过在 `OpenSDI Entire diag_split` 上执行 `Task-Aligned + Fixed Triple` 独立补判（同样以 `Fake_Recall < 0.70` 为判据）* | 现有三工具物理特征对现代扩散/流匹配模型信噪比不足 | **主线 B**：**面向现代生成式伪造的轻量互补探针扩展** — 在单卡友好约束下引入针对扩散伪影的新型轻量物理/频域/重建差异探针，并与多探针调度结合 |
| **触发条件 3**：`Diag-1`（`diag_split`）中，在同步锁定 FFT 相对截止频率与固定显示动态范围（无逐图 CLAHE 混杂）的配对分支 **`B0_fft_matched` vs `B3b_fft_matched`** 上，原生像素取证在 `Korus` / 高清小篡改上带来大幅且显著提升（Cluster Bootstrap 95% CI 下界 > 0；另单独汇报 `B3b − B3a` 量化附加 JPEG 重编码效应） | 粗暴全局缩放在进入取证算子前就破坏了高频/微弱局部线索 | **主线 C**：**分辨率保真的由粗到精主动局部取证（Coarse-to-Fine Native-Res Probing）** — 解耦低清全局初筛与原图原生局部切片取证，修复多尺度坐标对齐（明确区别于 `Propose and Rectify` 的离线前向纠偏，突出主动多轮探测与预算控制） |
| **触发条件 4**：`Diag-2` 中 **桶 (8)（高框 IoU 但低 Pixel F1）** 占主导，且 SAM2 反事实对照在**桶 (8) 与全部 `Valid-BBox-TP` 总体上均证实** `box+2×2 grid` 显著劣于 `box-only` 或前景/背景引导提示（总体净收益 95% CI 下界 > 0） | 纯语义物体分割先验（SAM2 `box+grid`）与非物体/背景移除篡改存在机制冲突 | **主线 D**：**取证热力图引导的精细掩码解码（Forensic-Guided Prompting）** — 将生效取证探针的高响应/低响应极值点自动转化为 SAM2 正负点提示，攻克无前景物体移除类篡改的像素级分割瓶颈 |
| **触发条件 5**：上述技术主线稳固后，结合 `Diag-5` 证据忠实度审计 | 去文本化纯视觉推理牺牲了司法/内容审校所需的证据可追溯性 | **协同加分模块**：**视觉决策与事后证据对齐报告解耦** — 决策期保持低幻觉视觉推理，锁定证据框与生效探针后再生成受证据约束的结构化取证解释（用工具图遮蔽忠实度 + 人工双审评估） |

---

## 6. 附录：GPT-6.2-Sol (`xhigh`) 审核闭环修订记录

本 v2.0 方案已全面吸收 `gpt-6.2-sol (reasoningEffort=xhigh)` 独立深度审稿意见（7 项 P0、7 项 P1、2 项 P2 全部闭环落实）：

| 审稿编号 | 核心问题摘要 | v2.0 落实位置与修订动作 |
| :---: | --- | --- |
| **P0-1** | 严禁空称“严格 OOD”；`CASIA v1` 须全量核查重叠；按 `source_group_id` 去重切分并公开基座/NPP/SAM2 溯源 | **§1.1–§1.2**：重写数据独立性声明、组件训练来源表、`CASIA v1` 全量哈希+感知哈希+供体审计、COCO/底图 `source_group_id` 分组与冻结确认集 |
| **P0-2** | 重写 `MagicBrush`、`OpenSDID`、`AutoSplice` 建集合同；**`SID-Set` 在 arXiv v2 已测且 HF 仅含 train/val** | **§1.3 & §2.1**：将 `SID-Set` 移回论文已测组并移出 OOD 列表；补全 MagicBrush `535 会话 / 1,053 轮`、分辨率差异核验与三口径掩码；锁定 OpenSDID `key` 解析/真图池对照/SAM 掩码先验；厘清 AutoSplice 官方真图编码历史与 HF 镜像口径 |
| **P0-3** | OSN 须先建联表核对可配对性、仅在交集同条件重跑、核验 EXIF/裁边对齐；B2 改称合成复合退化 | **§2.2**：新增 `source_group_id` 平台联表、交集同条件重跑、分层叠图掩码校验与合成复合退化完整参数登记 |
| **P0-4** | `Diag-1` 锁定远端像素/扩展名路径与 FFT 相对截止频率；`Diag-4` 固定 `pair_id × seed → prompt_id` | **§2.5 (Diag-1 / Diag-4)**：设 4+ 分支控变量（含 PNG 阴性对照与 FFT 归一化对照）；固定跨分支 prompt 映射表并分离运行方差与样本 CI |
| **P0-5** | 全图 AIGC 不可走 `_tp` 掩码路径；追加任务对齐 prompt 对照；移除跨库因果衰减措辞 | **§2.3 & §2.1**：新增显式分类 manifest + `INFERENCE_USE_SAM2=0` + 双 prompt 对照；全图真图池共享 FPR 规范化；改为“跨基准描述性对比” |
| **P0-6** | 冻结分类与定位分母（不因 `mask_to_bbox` 丢小目标）；修复双空掩码与关键词误判；明确 Korus 三值 GT | **§3.1**：保留全量已验证样本，设无过滤诊断 GT 框、Korus 三值敏感性、显式 `<answer>` 解析、执行失败阻断计分及 1,720 条回归对账 |
| **P0-7** | 写清外部数据运行入口（禁 `all`、对齐 `check_setup.py`、套件内 stem 含唯一 `sample_id` 防重名、故障注入冒烟） | **§3.2**：显式 `--datasets`、`EVAL_DATA_ROOT/eval_dataset.json` 对齐、全局唯一 stem、缓存键规范与综合故障冒烟 |
| **P1-1~7** | 补全 9 桶互斥与 SAM2 反事实、工具因果干预实验、硬预算曲线 `K=0/1/2`、Cluster Bootstrap CI、加 `Columbia` 与外部同协议基线、按峰值排批与 GPU 串行隔离、修正样本计数与差值措辞 | **§0.1, §2.4, §2.5, §3.1, §3.3, §4, §5**：逐项吸收落地，精确重算各阶段唯一样本数与推理任务数，明确列出 ACC `−0.70 pp` / Pixel F1 `+2.86 pp` 及与 `Propose and Rectify` 的差异对齐 |
| **P2-1~2** | `Diag-5` 升级为工具图遮蔽/替换忠实度审计（含成功案例）；新增低成本元数据/编码捷径基线 | **§2.5 (Diag-5)**：补齐反事实工具图忠实度审计与低成本捷径分类基线 + 匹配子集门禁 |

### 6.1 v2.1 Phase 0 实证修订记录

1. **退化路线调整（§1.2 / §2.2 / §4）**：Phase 0 全量审计证实 `CASIA v1` 为原版 CASIA v1.0（784/800 真图精确重复、731/920 假图近重复、920/920 源图 ID 命中 v2，保守家族干净子集为 0）。据此将 `CASIA v1` 锁定为官方发行复现锚点，将 `OSN-CASIA` 降级为域内配对退化敏感性，独立零样本退化优先采用 `OSN-DSO-1 / OSN-Columbia` 或 `Columbia / MagicBrush Turn-1` 合成复合退化。
2. **`zoom_in` 坐标口径修正（§0.2 / §2.5 Diag-3）**：Phase 0 实证 `zoom_in` 直接在 **0–832 输入图像像素坐标系**执行（414/811 次最大坐标为 832，仅 1 例 `834` 越界），不再视作未缩放 Bug，仅留作可选独立分支，`<answer>` 定位框继续沿用官方 `0–1000 → 832` 规则。
3. **显存余量与固定 Prompt 入口加固（§0.2 / §3.3 / §4）**：针对实测 Agent 峰值显存 20,918 MiB（余 3.56 GiB）增设 64 图（官方批大小）显存容量门禁；针对 `eval/inference.py:467–471` 无条件覆写 `_eval_user_prompt`，要求固定 prompt 实验必须走独立推理入口并逐图核验轨迹首条 user 文本。

### 6.2 v2.2 → v2.17 终审闭环修订记录（针对 GPT-6.2-Sol `xhigh` 复审全部 P0/P1/P2 精确封口）

1. **零反推泄露确认集密封与全数据源 Step 1.0（§1.2 / §3.3 / §4）**：Phase 1–2 常规归档与案例图册严格按 split 隔离仅含 `diag_split`，`confirm_split` 原始预测/掩码直封 `_sealed_confirm_predictions.tar.gz` 并删除非密封副本；Step 1.0 全域覆盖 `Tiny-GenImage`、`COVERAGE`、`CocoGlide`、`OpenSDID Entire`、`AutoSplice` 及可选 OSN 分支，不可映射样本入册 `singleton` 审计。
2. **100% 唯一可复现二探针与有限样本等预算对照（主问题 / §2.5 Diag-3 / §5）**：首页主问题与正文对齐锁定主比较 `K_zoom=0` 与 `Random-Matched-M`；唯一定义首探针失败分支（`K_forensic += 1`、`v_1 = v_0`、`C2 = True`）；明确随机臂复用逐字节相同的 Step-2 融合提示词与解码种子。
3. **全图 AIGC 三工具补判（§4 / §5）**：Phase 3 解封前在 `OpenSDI Entire diag_split` 执行 `Task-Aligned + Fixed Triple`（判据 `Fake_Recall < 0.70`）。
4. **完备四档确认判据 + 精确联合判决文案（§2.5 Diag-3）**：新增 `Confirmed-Small (0 < Δ < Δ_min)` 消除判决空档；主门禁为 `Confirmed` 或 `Confirmed-Small` 且副终点触发回撤（`ci_high ≤ -1.0 pp`）时标 `Mixed / Trade-off`，主门禁为 `Underpowered / Inconclusive` 或 `Not Confirmed` 且副终点触发回撤时标 `Not Confirmed (with Secondary Regression)`。
5. **OSN 精确网格与合计裁边阻断 + Diag-1 冻结 `[p1_ref, p99_ref]` 来源 + Diag-5 `floor` 取整 + 批前准入与写入前双底线可执行 `df` 硬门禁闭环（§2.2 / §2.5 / §3.3）**：OSN 明确 `cv2.INTER_AREA` 整图网格至 `(W_osn, H_osn)`、二维相位相关 `≤2.0 px` 与水平/垂直合计裁边 `crop_x / crop_y ≤ 1%`；Diag-1 冻结 `[p1_ref, p99_ref]` 为该集 `diag_split` `B3b` 高通对数幅值谱的 1%/99% 分位数并双分支共用，将 `Korus diag_split` 硬截断 `≤ 330`、`MagicBrush/AutoSplice Q75 diag_split` 硬截断 `≤ 300`（合计硬上限 `N_diag1 ≤ 630`），且 B1 原生无损 PNG 清理前瞬时峰值、新增 HF 原包及 `TruFor_weights.zip` 均严格归入独立 `12 GB` 串行临时池（校验/导出/解包后即清，新增永久原包为 `0 GB`；已落盘的 OSN `3.013 GB` + AutoSplice `0.474 GB` 均已计入 Phase 0 已用空间）；Diag-5 冻结 `max(16, int(math.floor(尺寸 * factor)))`；§3.3 将规划总账（`75 GB + 12 GB + 16.106 GB = 103.106 GB ≤ 106.818 GB`，净余 `3.712 GB`）与**批前准入 + 写入前双底线 `df -B1` 硬门禁**彻底对齐：`batch_reserved_bytes` 仅作批前准入与 FIFO 回收目标，写入前按实测分配单位 `A = 4,096 B`（XFS 1B 探针实测）与 `du -B1` 块分配账本、将三份工具索引与缓存键按序列化 `len(buf)` 逐文件检查并将服务/生成器两路日志分别设硬上限 `L_max_service = L_max_generator = 10 MiB`，强制保护 `15 GiB` 底线及（适用临时池时）独立 `12 GB` 临时池配额，任一不达标即写前拦截 `DISK_PREWRITE_GATE_BLOCKED`；`(a)(b)(c)` 全类统一 `completed_at_utc → st_mtime_ns → 绝对路径字典序` FIFO 回收排序与 `DISK_GATE_EXHAUSTED` 非零退出。
