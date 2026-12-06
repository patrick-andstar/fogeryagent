# ForgeryVCR 跨数据集拓展评测 · Phase 0 总结报告（审核闭环修订版）

> 生成时间：2026-12-06（UTC）
> 远端：`ssh seeta-vcr` / `/root/autodl-tmp/ForgeryVCR` / RTX 4090 D 24 GB
> 本地：`/Users/partrick_star/Desktop/paper`
> 结论先行：**GPT-6.2-Sol `xhigh` 本轮终审残余的 P0-1~P0-6、P1-1~P1-2 已逐条闭环；24/24 冒烟分支、19 项适配器自测、17 条解析单测（另 CASIA 分组 3 + Cluster Bootstrap 4 + 配对 Bootstrap 7）、10 项对账检查与 64 图 `PNG + fixed prompt + batch=64 + SAM2` 全链路实跑全部通过，Phase 0 工程门禁为 Go。CASIA v1 仍只能作为官方管线复现背景值，不得作为独立零样本测试集。**

---

## 0. 审核闭环总览

本轮修订不修改任何官方源码（`eval/`、`data/prepare/`、`scripts/`、`tools/`）与权重；所有新逻辑位于 `scripts/` 并同步到远端 `ext_eval/`。两端文件 SHA-256 已逐文件比对一致。

| 编号 | 修复内容 | 闭环铁证 |
| :---: | --- | --- |
| P0-1 | 固定 Prompt 校验严苛共享 + 保留两次真实运行的逐样本首条 user 文本/SHA-256 | 新增 `scripts/prompt_contract.py`，两入口在启动推理前对 **manifest 每一个样本**强制：映射键必须存在、prompt 必须为非空字符串、与 manifest `_eval_user_prompt` 逐字节一致；缺失/空/缺样本/数字 `123`/纯空白 `"   "`/锁定冲突 6 类错误 × 2 入口真实 CLI 全部非零；`main_29_trajectory_first_user_prompts.json` 保留 29/29 首条 user 文本与 SHA-256；`shuffled_10_prompt_lock_verification.json` 保留 10 条两次实跑的 `main_run_sha256 == shuffled_run_sha256` 与文本相等证据 |
| P0-2 | Stage 1 信号清理同时覆盖服务 PGID 与生成器子进程 PGID | `run_suite_pipeline.py` 维护 `ChildProcessGroupTracker`，`Popen(start_new_session=True)` 返回瞬间注册；`SIGINT/SIGTERM`/`try/finally` 统一回收生成器与工具服务 PGID。真实生成器运行中注入 `SIGTERM`：父进程 exit **143**，生成器 `alive_at_stop=true` 后 `remaining_after_kill=[] / zombie_after_kill=[] / exitcode=-15`，服务 PGID 无残留，端口 5000 释放，GPU 1 MiB / 0 apps（`smoke_evidence/stage1_sigterm_cleanup.json`） |
| P0-3 | 普通 Stage 1 禁止静默复用无有效签名的旧工具图 | 生成前检测既有工具图：无 `tool_map_cache_keys.json` 或签名/像素 SHA/文件哈希不通过时**非零阻断**；仅 `--force-regenerate-tool-maps` 先清空旧图、旧索引/键文件再从零生成。真实夹具（87 张旧工具图 + 无键文件）实测 pipeline exit 2、`cache_key_written=false`、未启动服务、未覆写新键（`smoke_evidence/tool_cache_unsigned_reuse_block.json`） |
| P0-4 | 解析器修复强调句、让步从句与显式不确定句 | `not just clearly fake` → `fake`；`authentic, although it looks fake` → `real`；`Although it looks authentic, it is fake` → `fake`；`I cannot tell whether the image is actually fake` → `invalid (uncertain)`。显式不确定先于子句关键词；`although/though/even though` 取主句。`run_extended_eval.py --self-test` 解析用例 **17 条全部 PASS** |
| P0-5 | 配对 Cluster Bootstrap 共同分母与重采样数学一致性 | 每类指标唯一 `agg_fn`；点估计与每次整组重采样共用同一函数。分类指标以 `gt_is_tampered` 有效样本为共同分母，invalid 按非 TP/非 TN 计入；实测 3 假图 A 臂 2 TP+1 invalid、B 臂 3 TP 时 `ΔFake_Recall` 精确 `1/3`。`BBox_IoU` 只查 `bbox_iou`；数值模式拒绝 NaN/Inf；`Real_Spec/FPR` 零分母返回 `None` 并计入 `undefined_resamples`。自测新增 4 组精确回归，合计配对反例 **7 条 PASS** |
| P0-6 | 64 图定位容量门禁补齐 Stage 4 后 GPU 实测并严格拦截缺失检查 | `run_suite_pipeline.py` 在 Extended Eval 后写入真实 `gpu_checks.after_extended_eval`；`benchmark_batch64_loc.py` 固定检查 4/4 阶段，任一 `None`/缺失/`query_ok!=true`/显存 >10 MiB/`apps` 非空即非零退出。远端重跑 exit 0：4/4 阶段均 `query_ok=true, memory_mib=1, apps=[]`，Agent 峰值 21,020 MiB、余量 3,544 MiB |
| P1-1 | 重跑对账归档一致日志 + 报告与实测产物逐项对齐 | `reconcile_regression.log` 与 `casia1_regression_reconciliation.json` 来自同一次运行（exit 0，10/10 checks True）；三个自测日志重跑；`smoke_benchmark.json` `all_passed=true`、24 分支、最终可用 99.461 GiB、结果输出 347,332 B；本报告数字均按该 JSON/日志复核 |
| P1-2 | `shortcut_baseline.py` 小样本（`<4` 条）正常落盘门禁 JSON | 样本不足时写出完整 `--output` JSON：`estimable=false`、`gate_evaluable=false`、`gate_passed=false`、`reason="insufficient_samples"`、`samples=1`、`min_samples_required=4`；新增单条样本自测并验证返回值与落盘 JSON 完全一致 |


### 0.1 最终门禁

- `reconcile_regression.py`：`all_five_metrics_match=True`，`max_abs_diff=0.0`，逐样本差异 **0**，`checks` **10/10 True**，`all_checks_passed=True`，退出码 **0**。
- `smoke_fault_injection.py`：`all_passed=True`，`failures=[]`，**24/24** 分支 PASS；最终可用磁盘 **99.461 GiB**，结果输出 **347,332 B**。
- `adapt_external_datasets.py --self-test`：**19 项** PASS（含 4 项 OpenSDID 严苛反例 + 像素/感知聚簇）。
- `shortcut_baseline.py --self-test`：PASS（含单类不可估计门禁与 **1 条样本正常落盘 JSON**）。
- `run_extended_eval.py --self-test`：解析 **17 例** + CASIA 分组 3 例 + Cluster Bootstrap 边界 4 例 + 配对 Bootstrap 反例 **7 例** PASS。
- `benchmark_batch64_loc.py`：64 图（32 真 + 32 假）PNG + 固定 Prompt + `batch_size=64` + SAM2 全链路 exit 0；**4/4 阶段 GPU 检查点全部非空**，均 ≤10 MiB / 0 apps / `query_ok=True`。

---

## 1. 远端环境与版本锁定（P1-1）

产物：`results/phase0/remote_env_lock.json`

### 1.1 版本与硬件

| 项目 | 实测值 |
| --- | --- |
| Python | 3.12.16（Anaconda） |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| transformers | 4.57.6 |
| ms-swift | 3.11.2 |
| scikit-learn | 1.9.1 |
| GPU | NVIDIA GeForce RTX 4090 D，24,564 MiB |
| 数据盘 `/root/autodl-tmp` | 最终冒烟清理后可用 **99.461 GiB**（`smoke_benchmark.json["final_disk"]`） |

### 1.2 上游公开提交逐文件比对

远端仓库不是 git 仓库，因此以 `{eval,data/prepare,scripts,tools}` 下 21 个官方 `.py/.sh` 的 SHA-256 为指纹，并与 GitHub `youqiwong/ForgeryVCR` 的公开提交 `d99ed6b` tarball 逐文件比对：

- 上游 22 个文件；本地 21 个；**20 个完全相同**。
- **唯一代码修改**：`eval/config_inference.py` 第 ~28 行
  - 上游：`SAM2_CONFIG_NAME = "sam2_hiera_l.yaml"`
  - 本地：`SAM2_CONFIG_NAME = "configs/sam2/sam2_hiera_l.yaml"`
- 上游 tarball 还包含 `scripts/merge_lora.sh`，本部署未下载该文件；它不参与推理/评测，已单独记录为 `upstream_file_missing_locally`，不属于代码修改。
- 汇总字段：`only_config_inference_modified=true`、`only_config_inference_diff=true`。

### 1.3 权重 SHA-256

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00002.safetensors` | 4,990,497,880 | `c0ff159afdc518e097d1d120154f01a27b1e383885786bbc8bcffc4e78eeb331` |
| `model-00002-of-00002.safetensors` | 3,885,221,448 | `1a522c5d1ff110eb9b396c83bfdb3ad0ce0113d784d0e87f7c11d698241a7191` |
| `sam2_hiera_large.pt` | 897,952,466 | `7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b` |
| `noiseprint++.th` | 2,267,965 | `51c153596efecdfc9bdff1b961d63855b943e6a8fd37083cc7499e60b36dd8bf` |

全部权重为普通文件、非软链；`local_files_only=True` 的 `AutoConfig`/`AutoTokenizer` 加载成功。

### 1.4 生效缓存环境变量

```
HF_ENDPOINT=https://hf-mirror.com
HF_HOME=/root/autodl-tmp/hf-cache
HF_HUB_CACHE=/root/autodl-tmp/hf-cache/hub
HF_DATASETS_CACHE=/root/autodl-tmp/hf-cache/datasets
HF_XET_CACHE=/root/autodl-tmp/hf-cache/xet
HF_HUB_ENABLE_HF_TRANSFER=0
TMPDIR=/root/autodl-tmp/tmp
```

上述值同时来自 `os.environ` 与 `huggingface_hub.constants` 的解析结果，写入 `remote_env_lock.json["effective_environment"]`。

---

## 2. CASIA v1 ↔ CASIA v2 全量审计（P1-2 / P2）

产物：

- `results/phase0/casia_v2_overlap_audit_summary.json`（315,381 B，轻量、可 diff）
- `results/phase0/casia_v2_overlap_audit_full.json.gz`（924,390 B，SHA-256 `272818212188f5d781bad26ba4579da76fb773426dd4bb90bc63b2b529a2ed90`）
- 未压缩体积以 `gzip -dc ... | wc -c` 复核为 **12,695,978 B**；原 JSON 已删除。

### 2.1 口径区分（P1-2）

| 口径 | 真图 | 假图 | 说明 |
| --- | ---: | ---: | --- |
| CASIA v2 公开归档（本次审计） | **7,491** | **5,123** | 两个 zip 中实际存在的全部图像；审计采用更保守的超集口径 |
| ForgeryVCR 论文 SFT 平衡子集 | **5,123** | **5,123** | 论文训练清单；是公开归档的子集 |

结论：本审计不会低估重叠；论文 SFT 子集层面的重叠只会小于或等于本报告数字。

### 2.2 方法

- 精确重复：原始文件 SHA-256 + 统一解码 RGB 像素 SHA-256；
- 感知候选：dHash + pHash，Hamming ≤4/≤6/≤10；
- 全部候选逐对核实 MAD / SSIM（`--verify-limit 0`，无抽检）；
- 文件名源图/供体 ID 解析；
- 所有重复对列表稳定排序；`read_errors=0`。

### 2.3 结果

| 查询集 | raw/pixel 精确命中 | 内容级重叠 |
| --- | ---: | ---: |
| `casia1_au`（800） | 784 | **784 / 800** |
| `casia1_tp`（920） | 0 | **731 / 920** |

**731 的准确表述（P1-2）**：在指定阈值下检出的近重复查询共 **731** 张，其中 **663 张通过 SSIM ≥ 0.90**，**68 张仅通过 MAD ≤ 0.03**；验证通过的参考对共 4,002 对。字段见 `near_duplicate_detection`。

- 内容干净子集：Au 16 + Tp 189 = **205**；
- 家族级（源图/供体 ID）干净子集：**0**（1,720 张全部与 v2 有家族关联）。

### 2.4 轨迹指标

| 子集 | n | ACC | Balanced_ACC | Fake_Recall | Real_Spec | FPR | Pixel_F1 | BBox_IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全量 1,720 | 1,720 | 0.9110 | 0.9113 | 0.9076 | 0.9150 | 0.0850 | 0.7378 | 0.7184 |
| 内容干净 205 | 205 | 0.9366 | 0.8226 | 0.9577 | 0.6875 | 0.3125 | 0.8472 | 0.8350 |
| 家族严格干净 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

> 205 张内容干净子集只有 16 张真图，特异度下降只能作为敏感性提示，不能单独下结论。

---

## 3. 固定 Prompt 推理入口（P0-1）

根因：官方 `eval/inference.py` 在启动 worker 前无条件执行
`item["_eval_user_prompt"] = prompt_rng.choice(cfg.USER_PROMPTS)`，任何通过官方主入口注入的 manifest prompt 都会被覆写。

修复：新增 `scripts/run_fixed_prompt_inference.py`，**不修改官方源码**，而是导入官方
`agent_worker_process` / `run_batch_agent_inference` / `run_sam2_generation`，按 manifest 中精确锁定的
`_eval_user_prompt` 运行，并在推理结束后逐条核对保存轨迹的首条 `role=="user"` 文本。

强制校验实测：

- 新增共享模块 `scripts/prompt_contract.py`，`run_suite_pipeline.py` 与 `run_fixed_prompt_inference.py` 在启动推理前调用**同一**校验函数；对 manifest **每一个样本**（无论是否提供 `--meta-manifest`）检查映射键存在、trial 映射为 dict、`prompt` 为 `isinstance(str)` 且 `strip()!=""`，若 manifest 已带 `_eval_user_prompt` 则必须与映射文本 UTF-8 字节完全一致；
- 缺失文件、非法 JSON、空 `{}`、缺样本映射、数字值 `123`、纯空白 `"   "`、与 manifest 锁定文本冲突：**6 类错误在 2 个入口均实测非零退出**（`smoke_evidence/prompt_map_cli_rejection.json`，`all_rejected=true`）；
- 主冒烟集 29/29 条轨迹首条 user 文本与锁定 prompt **字节一致**，`mismatch=0/missing=0/extra=0`；逐样本原文与 SHA-256 永久保存于 `smoke_evidence/main_29_trajectory_first_user_prompts.json`（29/29 `main_run_byte_equals_expected=true`）；
- manifest 逆序 + 每 3 条取 1 条子集（10 条）重新注入后，在远端真实执行 `run_fixed_prompt_inference.py`（Agent 推理，未开 SAM2）；10/10 保存轨迹的首条 user 文本与主 29 条对应样本逐字节一致，`trajectory_mismatch_count=0`，证据落盘 `smoke_evidence/shuffled_10_prompt_lock_verification.json`，其中 10 条记录均含 `main_run_first_user_text`、`main_run_sha256`、`shuffled_run_first_user_text`、`shuffled_run_sha256` 且 `all_sha256_equal=true`、`all_first_user_text_equal=true`；
- 未锁 prompt 的 manifest 调用 `validate_locked_prompts` 直接 `SystemExit`；
- 报告中保留 `smoke_evidence/prompt_lock_verification.json`。

---

## 4. 扩展评测器（P0-4 / P0-5）

产物：`results/phase0/_regression_eval/extended_eval/{diag_report.json,per_sample_eval.jsonl,eval_metrics_*.tsv,diag_summary.csv}`

### 4.1 解析器加固（P0-4）

显式不确定检测现在先于任何子句关键词；`although/though/even though` 作为让步从句剥离，`but/however/yet/actually` 仍按后置主句处理：

- `"not just clearly fake"` → `fake`（`not just/only/merely/simply` 后的副词不构成否定）；
- `"authentic, although it looks fake"` → `real`；`"Although it looks authentic, it is fake"` → `fake`；
- `"Even though it looks authentic, the image is fake"` → `fake`；`"The image is real, though it looks manipulated"` → `real`；
- `"I cannot tell whether the image is actually fake"` → `invalid (uncertain)`；
- `"appears fake ... but is actually authentic"` → `real`；`"appears authentic, however it is actually fake"` → `fake`；
- 否定句、`<answer>` 缺失、空回复等继续分别归类。

`run_extended_eval.py --self-test` 当前 **17 条解析用例全部 PASS**（含上述 3 条原始缺陷句及反向对称句）。

### 4.2 双 TP 分母与纯假集

1720 回归实测：

| 分母 | n | 定义 |
| --- | ---: | --- |
| `all_qualified_tampered` | **920** | 假图 GT + 有效响应 + 可评分（GT 掩码有效、SAM2 掩码缺失/损坏不进入）；含 FN/B5 的 0 分 |
| `all_classification_tp` | **835** | 上述集合中预测为 fake；B5 无有效框保留在分母并按 0 分计 |
| `valid_bbox_tp` | **835** | 其中有至少一个有效预测框；剔除 B5 |

显式计数：`missing_result=0`、`invalid_response=0`、`invalid_gt=0`、`missing_sam2_mask=0`、`unreadable_sam2_mask=0`。
纯假集（`n_authentic==0`）严格合同：`ACC`、`Balanced_ACC`、`Fake_F1`、`Real_Spec`、`FPR`、`AUC` 全部 JSON `null`，并写 `inapplicable_reason="pure_fake_dataset_no_authentic_samples"`；仅 `Fake_Recall` / `FN_rate` / `Invalid_fake_rate` 为数值。9 px 单假图冒烟实测：
`ACC=None, Balanced_ACC=None, Fake_F1=None, FPR=None, Real_Spec=None, AUC=None, Fake_Recall=1.0, FN_rate=0.0, Invalid_fake_rate=0.0`。

**Recall/FN 分母对齐**：`Fake_Recall=TP/n_total_fake`、`FN_rate=FN/n_total_fake`、`Invalid_fake_rate=n_invalid_fake/n_total_fake`，三者严格相加为 `1.0`；并列输出 `Fake_Recall_valid_only=TP/(TP+FN)` 与 `FN_rate_valid_only=FN/(TP+FN)`，两者相加为 `1.0`。`official_compat` 仍保持官方 `0.0000` 差异。

### 4.3 cls_only 分类结局

全图 AIGC 不再把“无框但判 fake”塞进定位 B5。cls_only 使用独立分类桶：
`B1_exec_or_parse_error / B2_detection_fn / B3_detection_fp / B4_detection_tn / CLS_TP`。
冒烟实测 2 张：`B4=1, CLS_TP=1`，`B5` 不存在，定位 n=0。

### 4.4 诊断 GT 框实际评分

提供 `--meta_manifest` 时并列输出两套 BBox 指标：

1. 官方过滤口径（manifest `bbox_objects`）；
2. 无开运算、无面积过滤的诊断口径（`meta_manifest.diag_bboxes_832` / `native_diag_bboxes`）。

9 px 极小 GT 冒烟实测：

- 官方口径 `BBox_IoU = 0.0`（0 框，`official_filter_dropped=true`）；
- 诊断口径 `BBox_IoU = 0.285714`、`Instance_Recall@0.5 = 0.0`、`Union_Box_Pixel_IoU = 0.285714`；
- `diag_gt_bboxes = [[414,414,417,417]]`，原生与 832 状态一致；
- 汇总 `diagnostic_gt_official_bbox_empty_n=1`，证明极小 GT 在诊断口径下真正进入评分。

**原生分辨率诊断评分**：当 meta 提供 `native_gt_mask_path` / `native_diag_bboxes` / `native_size` 时，832 预测框线性映射回原生 `(W,H)`、SAM2 掩码以 `NEAREST` 映射回原生，真实计算 `native_diag_bbox_iou` / `native_diag_pixel_f1` / `native_diag_pixel_iou` 及汇总均值。冒烟双分支实测：

- 原生 2000×2000 含 **2×2=4 px** 目标，缩至 832 后前景归零（`at_832_foreground_pixels=0`）：`gt_vanished_after_832_resize=true`、`invalid_native_gt=false`、不触发执行故障（exit 0），832 官方 `Pixel_IoU=Pixel_F1=0.0`，原生诊断 `BBox_IoU=0.142857`、`Pixel_F1=0.25`、`Pixel_IoU=0.142857`；
- 原生即全黑空 GT 的假图：`invalid_native_gt=true`、`invalid_gt_mask_empty=1`、B1、strict exit 2。

### 4.5 执行故障阻断

- 存在但不可读/损坏的 SAM2 掩码：`unreadable_sam2_mask_file`，`loc_scored=false`，归入
  `B1_exec_or_parse_error`，不计入定位分母；strict 模式评测器 **exit 2**；
- 缺失预测掩码：`missing_sam2_mask_file` → B1 + exit 2；
- `missing_result`、`inference_error`、manifest/result GT 或 bbox 冲突、不可读/空 GT：全部
  `blocked_on_execution_faults=true`，strict 模式 exit 2；
- `run_suite_pipeline.py` 顶层传播非零：损坏掩码 eval-only 实测 pipeline **exit 2**；
- Stage 2 前无论是否 `--skip-tool-maps` 都执行 GPU 空闲与 manifest↔tool_maps 一一对应校验；
- 工具服务由本套件 `start_new_session=True` 的专属 PGID 管理：本次记录 pgid、5 个成员进程，
  SIGTERM 后 `remaining_after_kill=[]`、`port_5000_released=true`、GPU `1 MiB / 0 apps`。

---

## 5. Cluster Bootstrap 修复（P0-5）

根因：`Au_ani_0001` 曾被回退为完整 stem，而篡改图 `Sp_..._ani0001_...` 被映射为 `casia1:ani:1`，
把 527 个共源组拆成 1,327 组。

修复：统一解析 `Au_<cat>_<num>` 与 forged 的主源 ID。1720 回归实测
`bootstrap_group_check.n_groups=**800**`，`expected_groups=800`，`matches_expected_800=true`。

边界与统计：

- 单臂聚类组数 `<2`：`estimable=false`，`reason="fewer_than_2_groups"`；
- 每个指标输出 `valid_resamples` / `undefined_resamples`；单类重采样绝不填 0；
- 本次 9 个指标均 `valid_resamples=1000`、`undefined_resamples=0`；
- `paired_cluster_bootstrap()` 已按终审缺陷重构：每类指标唯一确定共同配对资格与聚合函数 `agg_fn`；原样本点估计直接 `agg_fn(arm_b)-agg_fn(arm_a)`，每次整组有放回重采样也调用**同一个** `agg_fn`；
- 1 个有效配对组 + 2 个全缺组 → `estimable=false, reason="fewer_than_2_valid_paired_groups"`；`[0]` vs `[1]*9` 配置点估计精确 `0.9`（`<1e-12`），bootstrap 均值另存；
- 分类指标（`ACC/Balanced_ACC/Fake_F1/Fake_Recall/FN_rate/Real_Spec/FPR`）以 `gt_is_tampered` 有效样本为共同分母，某臂 invalid response 按非 TP / 非 TN 计入；3 条匹配假图、A 臂 2 TP + 1 invalid、B 臂 3 TP 时点估计精确 `1/3`；
- 定位指标各自检查对应字段：`BBox_IoU` 只检查 `bbox_iou`（绝不误查 `pixel_f1`）；数值模式与所有浮点值严格 `val is not None and math.isfinite(float(val))`，拒绝 NaN/Inf；
- `Real_Spec/FPR` 无真图时零分母安全返回 `None` 并计入 `undefined_resamples`，绝不 `ZeroDivisionError`；自测新增共同分母、BBox 字段、NaN 数值、零分母 4 组精确回归，合计配对反例 **7 条 PASS**。

95% CI（1,000 次，seed 42）：

| 指标 | mean | CI low | CI high |
| --- | ---: | ---: | ---: |
| ACC | 0.9110 | 0.8978 | 0.9250 |
| Balanced_ACC | 0.9113 | 0.8984 | 0.9252 |
| Fake_F1 | 0.9159 | 0.9032 | 0.9301 |
| Fake_Recall | 0.9072 | 0.8872 | 0.9268 |
| Real_Spec | 0.9154 | 0.8963 | 0.9350 |
| FPR | 0.0846 | 0.0650 | 0.1038 |
| Pixel_F1 | 0.7377 | 0.7132 | 0.7621 |
| Pixel_IoU | 0.6775 | 0.6524 | 0.7024 |
| BBox_IoU | 0.7184 | 0.6947 | 0.7433 |

---

## 6. 1,720 条官方/扩展对账（P1-1）

产物：`results/phase0/casia1_regression_reconciliation.json`
日志：`results/phase0/reconcile_regression.log`

| 指标 | 官方 CLI（4 dp） | official_compat（4 dp） | 全精度 | 差异 |
| --- | ---: | ---: | ---: | ---: |
| Class_F1 | 0.9161 | 0.9161 | 0.916072408118486 | 0.0000 |
| ACC | 0.9110 | 0.9110 | 0.911046511627907 | 0.0000 |
| Pixel_F1 | 0.7378 | 0.7378 | 0.7378299840481443 | 0.0000 |
| Pixel_IoU | 0.6775 | 0.6775 | 0.6774912769251255 | 0.0000 |
| BBox_IoU | 0.7184 | 0.7184 | 0.7183635944345467 | 0.0000 |

覆盖率与守恒：`manifest=1720`、`matched=1720`、`per_sample=1720`、`loc_scored=920`；
9 桶求和 **1,720**；分类结局求和 **1,720**（`CLS_TP=835`）；逐样本定位分值 1,720 条全部落盘。

**官方函数级独立重算**：`reconcile_regression.py` 直接导入官方 `eval/evaluate.py`，用其
`parse_model_response_strict / normalize_bbox / calculate_bbox_miou / calculate_pixel_metrics`
独立重算 **1,720 条分类判决**、**920 条假图 BBox IoU** 与 **920 条假图 Pixel IoU/F1**，与
`per_sample_eval.jsonl` 的 official 块逐样本 0 差异（`classification/bbox/pixel_mismatch_count=0`，
`classification_checked=1720, localization_checked=920, pixel_checked=920`）。

`--audit-json` 默认值已修正为 `results/phase0/casia_v2_overlap_audit_summary.json`；
`clean_subset_metrics` 含 `full_1720 / clean_content / clean_family_strict` 三段且非空。
`checks` 现为 10 项全 True；任一失败返回非零退出码。本次退出码 **0**。

9 桶：B1 0；B2 85；B3 68；B4 732；B5 0；B6 90；B7 57；B8 6；B9 682。

---

## 7. 外部适配器与全局命名

### 7.1 MagicBrush

- 只读 `data/test-*.parquet`，**禁用任意 Parquet 回退**；
- 强制 `turn_index`：缺失或非整数直接抛错；`turn_index == 1` 严格筛选；
- 每会话唯一，重复会话直接抛错；
- `target_img.size == mask_img.size` 校验；
- 记录源图/编辑图分辨率、原生格式、字节数、JPEG 量化表、编码差异；
- 从 Parquet 原始 bytes 在 PIL RGB 转换前提取 `native_format/native_size_bytes/jpeg_qtable_*`。

### 7.2 OpenSDID

- 解析 `scope/generator/class`；**key 缺少 `real/fake` 路径分量立即 `ValueError`**（如 `partial/sdxl/opaque.png`）；
- `label` 必须严格 `isinstance(int) and not bool and in (0,1)`；字符串 `'1'/'0'`、浮点、布尔全部拒绝，且与 key 标签交叉校验；
- fake 必须有 mask 且 mask/image 几何尺寸一致；**real 行携带非空 mask 直接 `ValueError`**；
- 默认严格校验 `partial × {sdxl,sd3,flux} × {real,fake}` 六层全部存在且满足 `--per-generator-class` 配额；缺层/不足额直接报错，仅显式 `--allow-partial-quota` 允许小 fixture 放宽；
- 对导出/抽样集计算像素 SHA-256 + dHash/pHash（Hamming 阈值记录在 summary）并查集连通聚簇，跨生成器与真图池同底图合并到同一 `source_group_id`；抽样 summary 写入 `clustering`（clusters / merged_records / cross_generator_clusters / real_pool_connected_clusters / cluster_rows）；
- 自测新增 4 项严苛反例（无 real/fake 分量、字符串 `'1'`、real 带 mask、缺层/不足额）与 1 项跨生成器聚簇断言，共 19 项 PASS。

### 7.3 全局 Stem 防碰撞

- 唯一性键改为**无扩展名 stem**，`.jpg` 与 `.png` 不可能共享同一 stem；
- 截断时先截 base，再把 10 位短哈希追加到末尾，杜绝截断吞掉消歧后缀；
- `finalize()` 前断言输出 stem、图像路径、GT 掩码路径、三套工具图路径、预测掩码键全部唯一；
- `run_extended_eval.py` 遇 manifest 重名 stem **直接抛错非零退出**；
- 冒烟实测同 identity 的 jpg/png 得到
  `…same-f69c0d0fd0` / `…same-a4947e2f57`；重复 stem manifest 评测退出码 1。

### 7.4 合成退化与缓存键

`SyntheticCompositeAdapter` 支持显式 clean/degraded 联表，同时处理真图与假图；记录退化前后像素
SHA-256，`native_path` 指向实际退化后待测图并保留 `clean_source_path`。冒烟与自测均通过。

`run_suite_pipeline.py` 写出 `tool_map_cache_keys.json`，缓存键严格包含
`(input_pixel_sha256, tool_name, tool_version, tool_params)`；冒烟 29 图 × 3 工具 = **87 个键，87 个唯一**。
复用已有工具图或传 `--skip-tool-maps` 前，强制加载并逐条核对当前输入图 `input_pixel_sha256`、
`tool_name/tool_version/tool_params`、`cache_key` 与工具图文件本身 SHA-256；任一失配非零退出。
冒烟分别篡改缓存键与工具图文件字节，两个真实 CLI 子进程均被阻断，恢复后 SHA-256 回滚一致
（`smoke_evidence/tool_cache_tamper_block.json`）。

### 7.5 捷径基线（P1-2）

- 缺失 JPEG 量化表保持 `NaN`，不提前置 0；
- `SimpleImputer(strategy="median")` 位于每个模型、每一折的 sklearn Pipeline 内部；
- 保留 `has_jpeg_qtable` 指示列；
- 单类/不可训练/AUC 无定义时显式 `estimable=false`，顶层 `gate_passed=false`，不默认放行；
- 样本数 `<4`（含单条样本）不再抛异常漏写文件，而是写出完整 `--output` JSON：`estimable=false`、`gate_evaluable=false`、`gate_passed=false`、`reason="insufficient_samples"`、`samples`/`min_samples_required` 字段齐全。

自测覆盖：缺失 qtable 仍为 NaN、折内填充、单类数据集不可估计、**1 条样本正常落盘 JSON 且返回值与文件完全一致**。冒烟集（29 张）最大 OOF AUC
**0.6364**（Random Forest），未触发 >0.70 预警；`gate_evaluable=true`、`gate_passed=true`。

---

## 8. 综合冒烟与故障注入（P1-1）

产物：`results/phase0/smoke_benchmark.json`、`smoke_pipeline_benchmark.json`、
`smoke_aigc_pipeline_benchmark.json`、`batch64_pipeline_benchmark.json`、`smoke_evidence/`

**24/24 分支 PASS**：

| # | 分支 | 实测 |
| :---: | --- | --- |
| 1 | 正常 TP/FN/FP/TN + 唯一 stem | 真实 29 图：TP 18 / FP 3 / TN 8 / FN 0；受控 4 行 TP/FN/FP/TN 各 1 |
| 2 | 同名源文件不冲突 | 两个 `dup.png` → 两个唯一 stem，6 个工具图路径互异 |
| 3 | 极小 GT | 9 px；官方丢弃、诊断保留 |
| 4 | 全图 AIGC cls_only + SAM2 off | TP 4 / FP 0 / TN 2 / FN 0 / invalid 0；定位 n=0；返回框率 4/6 |
| 5 | 缺失 SAM2 掩码 | `missing_sam2_mask_file=1`，B1，exit 2 |
| 6 | 缺失工具图 | `check_setup` + pipeline 预检双重拦截 |
| 7 | 固定 Prompt 乱序+子集 | 29/29 一致；10 条子集 0 差异；缺映射/未锁 prompt 均拒绝 |
| 8 | **损坏不可读 SAM2 掩码** | `unreadable_sam2_mask_file=1`，B1，`loc_scored=false`，评测器 exit 2，**pipeline exit 2** |
| 9 | 缺失推理结果 | `missing_result=1`，B1，exit 2 |
| 10 | `.jpg`/`.png` 同 stem | 生成两个不同 stem；重名 manifest 评测退出 1 |
| 11 | 9 px 诊断 GT 评分 | 官方 0.0 vs 诊断 0.2857；纯假集仅 Fake_Recall/FN_rate |
| 12 | cls_only 无框 fake | `CLS_TP=1`、`B4=1`，**无 B5** |
| 13 | 同名源图双假图 | 2 个独立 stem / 2 张独立预测掩码，定位 n=2 |
| 14 | 29 条延迟列表 | warm n=28；warm p50 **0.8587 s**、p95 **1.3776 s**、mean 0.9983 s |
| 15 | 合成 clean/degraded 适配器 | 自测 PASS |
| 16 | **Agent 批容量门禁（cls_only）** | 64 图；峰值 **20,982 MiB / 24,564 MiB**，余量 **3,582 MiB**；无 OOM；Agent 后 GPU 归零 |
| 17 | 工具图缓存键 | 87/87 唯一 |
| 18 | Prompt map 缺失/空/缺样本/数字/空白/锁定冲突 | 2 个入口 × 6 类输入全部非零（exit 1），stderr 明确 |
| 19 | GPU 空闲门禁 ≤10 MiB + 查询失败 | 20 MiB → `idle=false, reason=gpu_not_idle`；`nvidia-smi` 模拟失败 → `query_ok=false, idle=false, reason=gpu_query_failed` |
| 20 | Stage 1 注入异常 PGID 清理 | exit 1；服务 PGID `remaining_after_kill=[]`、`port_5000_free=true`、GPU 1 MiB / 0 apps |
| 21 | 工具图缓存篡改阻断 | 缓存键与工具图文件两种篡改均非零阻断；恢复后 SHA-256 一致 |
| 22 | 原生分辨率 GT 诊断 | 2000×2000 2×2 目标：832 归零但 exit 0，原生 BBox IoU 0.1429 / Pixel F1 0.25；全黑原生 GT 仍 B1 + exit 2 |
| 23 | **Stage 1 生成器运行中真实 SIGTERM** | 父进程 exit **143**；生成器 `alive_at_stop=true`，`remaining_after_kill=[] / zombie_after_kill=[] / exitcode=-15`；服务 PGID 无残留，端口 5000 释放，GPU 1 MiB / 0 apps |
| 24 | **无签名旧工具图阻断** | 87 张旧图但无 `tool_map_cache_keys.json`：pipeline exit **2**、`cache_key_written=false`、未启动服务、未覆写新键；`--force-regenerate-tool-maps` 清理路径实测删除旧图/索引/键 |

### 8.1 主定位集实测

| 阶段 | 耗时 | 峰值显存 |
| --- | ---: | ---: |
| 工具图生成 + 停服务 | 11.72 s | 4,118 MiB |
| Agent 推理（29 图） | 80.86 s（0.359 samples/s，2.788 s/样本） | 20,920 MiB |
| SAM2 | 18.77 s | 2,258 MiB |
| 扩展评测 | 2.44 s | — |
| 全图 AIGC Agent | — | 20,918 MiB |

阶段间 GPU 检查：工具图后 / Agent 前 / Agent 后 / 延迟探针后 / SAM2 后 / **扩展评测后** 均为 `zero=true`（1 MiB，0 compute apps，`query_ok=true`）。

### 8.3 64 图定位全链路容量门禁（PNG + 固定 Prompt + batch=64 + SAM2）

产物：`results/phase0/batch64_loc_pipeline_benchmark.json`、`results/phase0/batch64_loc_pipeline.log`

真实适配器导出 **32 真 + 32 假**，输入与 GT 掩码均为 **PNG**，64/64 固定 Prompt 注入成功；完整执行
Stage 1 Tools → Stage 2 Fixed-Prompt Agent（`batch_size=64`）→ Stage 3 SAM2 → Stage 4 strict evaluator（exit 0）。
`INFERENCE_USE_SAM2=1`，Agent 结果计数 `batch64loc_tp=32 / batch64loc_au=32`，SAM2 产出 32 张预测掩码。

| 阶段 | 耗时 | 峰值显存 | 24,564 MiB 余量 | 阶段后 GPU 门禁 |
| --- | ---: | ---: | ---: | --- |
| Stage 1 Tools | 14.92 s | 4,098 MiB | 20,466 MiB | idle, 1 MiB, 0 apps, query_ok |
| Stage 2 Agent batch=64 | 81.59 s | 21,020 MiB | **3,544 MiB** | idle, 1 MiB, 0 apps, query_ok |
| Stage 3 SAM2 | 20.53 s | 2,258 MiB | 22,306 MiB | idle, 1 MiB, 0 apps, query_ok |
| Stage 4 Extended Eval | 2.87 s | — | — | **idle, 1 MiB, 0 apps, query_ok**；strict exit 0 |

**两级门禁分列**：

| 门禁 | 规模/模式 | Agent 峰值 | 余量 | 状态 |
| --- | --- | ---: | ---: | :---: |
| ① Agent 批容量门禁（cls_only） | 64 图，`batch=64`，SAM2 off | 20,982 MiB | 3,582 MiB | ✅ |
| ② Phase 1 定位全链路容量门禁（loc + SAM2） | 64 图 PNG + fixed prompt + `batch=64`，SAM2 on | 21,020 MiB | 3,544 MiB | ✅ |

### 8.2 单图磁盘占用

| 组成 | 每张平均 |
| --- | ---: |
| 原图 native | 540,529 B |
| 832×832 图 + GT | 733,020 B |
| 3 套工具图 | 2,393,280 B |
| 预测掩码 | 1,995 B |
| 结果 JSON/评测输出（29 张合计） | 347,332 B |

---

## 9. Phase 0 门禁核查

| # | 门禁 | 结果 | 证据 |
| :---: | --- | :---: | --- |
| 1 | 上游 `d99ed6b` 逐文件比对，仅 SAM2 YAML 路径差异 | ✅ | `remote_env_lock.json["upstream_compare"]` |
| 2 | 全部权重 SHA-256 + 离线加载 | ✅ | 同上 |
| 3 | 生效 `HF_* / TMPDIR` 记录 | ✅ | 同上 |
| 4 | CASIA 公开归档/SFT 口径区分 | ✅ | `casia_v2_overlap_audit_summary.json` |
| 5 | 731 = 663 SSIM + 68 MAD-only | ✅ | 同上 |
| 6 | 重复对稳定排序 + read_errors | ✅ | `read_errors.count=0` |
| 7 | 大 JSON 拆分 + 删除原文件 | ✅ | summary 308 KB + full 903 KiB gzip（解压 **12,695,978 B**） |
| 8 | 固定 Prompt 不被官方覆写 + 严苛映射 | ✅ | 29/29 与 10/10 两次真实运行逐样本文本+SHA-256 一致；2 入口 × 6 类 CLI 全非零 |
| 9 | 外部适配器选样/重名/严苛 OpenSDID | ✅ | 19 项自测 + parquet fixture + 4 项反例 + 聚簇 |
| 10 | 损坏掩码进入 B1 且双端 exit 2 | ✅ | 分支 8 |
| 11 | 缺失结果/工具图非零阻断 | ✅ | 分支 6/9 |
| 12 | 解析器不确定/让步/强调句 | ✅ | 17 条单测（not just clearly fake / although / cannot tell 等） |
| 13 | 双 TP 分母 + 纯假集全 null | ✅ | 920/835/835 + 分支 11（Fake_F1/AUC 亦为 null） |
| 14 | Recall/FN/Invalid 分母严格对齐 | ✅ | 三项和 = 1.0；`_valid_only` 双口径 |
| 15 | cls_only `CLS_TP` 而非 B5 | ✅ | 分支 12 |
| 16 | 诊断 GT + 原生分辨率实际评分 | ✅ | 分支 11/22；2000×2000 2×2 原生 >0 |
| 17 | CASIA 800 组 Bootstrap | ✅ | `bootstrap_group_check` |
| 18 | 配对 Bootstrap 共同分母与重采样一致性 | ✅ | 点估计=重采样同一 agg_fn；3 假图 `1/3` 精确；BBox 字段正确；NaN/零分母安全 |
| 19 | 捷径基线折内填充/NaN/不可估计门禁 | ✅ | 自测 + `imputation` 字段 |
| 20 | Parquet 原始编码元数据 | ✅ | 适配器 meta + shortcut 读取 |
| 21 | 官方函数逐样本独立重算 | ✅ | 1720/920/920，三类 mismatch = 0；对账 10 checks 全 True |
| 22 | 24 条冒烟全过 | ✅ | `smoke_benchmark.json`（`all_passed=true`, `failures=[]`） |
| 23 | GPU 空闲门禁 ≤10 MiB + 查询失败阻断 | ✅ | 分支 19；`query_ok=false` 不伪装空闲 |
| 24 | Stage 1 异常/信号 PGID 清理（含生成器） | ✅ | 分支 20/23；生成器与服务 PGID 均无残留、端口释放、GPU 归零 |
| 25 | 工具图缓存键/文件/无签名旧图复用前校验 | ✅ | 分支 21/24；篡改与无签名旧图均阻断，force 清理路径验证 |
| 26 | 64 图定位全链路（PNG+fixed+batch64+SAM2） | ✅ | 8.3 节；21,020 MiB，余 3,544 MiB，exit 0；**4/4 阶段 GPU 检查非空且 PASS** |
| 27 | CASIA v1 可作独立零样本证据 | ❌ **No-Go** | 家族级干净子集 = 0 |
| 28 | 进入 Phase 1（独立底图数据集） | ✅ **Go** | 工程门禁全部通过 |
| 29 | 捷径基线小样本落盘门禁 JSON | ✅ | 分支自测 1 条样本；`estimable/gate_evaluable/gate_passed=false` |

---

## 10. 产物索引

| 文件 | 说明 |
| --- | --- |
| `results/phase0/remote_env_lock.json` | 上游比对、权重 SHA-256、环境变量、硬件/包版本 |
| `results/phase0/casia_v2_overlap_audit_summary.json` | 轻量汇总 + overlap/clean 名单 + 全量包 SHA-256 |
| `results/phase0/casia_v2_overlap_audit_full.json.gz` | 全量明细（per_sample、精确/感知对、ID 明细） |
| `results/phase0/casia1_regression_reconciliation.json` | 5 指标对账、逐样本定位分、9 桶守恒、800 组 Bootstrap |
| `results/phase0/smoke_benchmark.json` | 24 分支故障注入、延迟、显存、最终磁盘、结果字节、捷径基线 |
| `results/phase0/smoke_pipeline_benchmark.json` | 主定位集四阶段原始记录（含工具服务 PGID/端口/显存） |
| `results/phase0/smoke_aigc_pipeline_benchmark.json` | 全图 AIGC 原始记录 |
| `results/phase0/batch64_pipeline_benchmark.json` | ① Agent 批容量门禁（cls_only）原始记录 |
| `results/phase0/batch64_loc_pipeline_benchmark.json` | ② 64 图定位全链路容量门禁（PNG+fixed+batch64+SAM2）；4/4 阶段 GPU 检查非空且 PASS |
| `results/phase0/batch64_loc_pipeline.log` | 64 图定位全链路原始日志 |
| `results/phase0/evaluator_selftest.log` | 解析 17 + CASIA 3 + 聚类 Bootstrap 4 + 配对反例 7 自测 |
| `results/phase0/adapter_selftest.log` | 19 项适配器自测（含 OpenSDID 4 反例 + 聚簇） |
| `results/phase0/shortcut_selftest.log` | 捷径基线自测（含不可估计门禁与单条样本落盘 JSON） |
| `results/phase0/reconcile_regression.log` | 对账运行日志 |
| `results/phase0/smoke_evidence/prompt_lock_verification.json` | 29/29 固定 prompt 字节校验证据 |
| `results/phase0/smoke_evidence/shuffled_10_prompt_lock_verification.json` | 10 条逆序子集真实推理轨迹逐字节校验 |
| `results/phase0/smoke_evidence/prompt_map_cli_rejection.json` | 6 类错误映射 × 2 入口的退出码/stderr |
| `results/phase0/smoke_evidence/main_29_trajectory_first_user_prompts.json` | 主 29 条真实运行逐样本首条 user 原文 + SHA-256 |
| `results/phase0/smoke_evidence/stage1_sigterm_cleanup.json` | 生成器运行中 SIGTERM 的 PGID/端口/GPU 清理证据 |
| `results/phase0/smoke_evidence/tool_cache_unsigned_reuse_block.json` | 无签名旧工具图阻断与 force 清理证据 |
| `results/phase0/smoke_evidence/tool_cache_tamper_block.json` | 缓存键/文件哈希篡改阻断证据 |
| `results/phase0/smoke_evidence/native_gt_diagnostics.json` | 原生 2×2 GT 与全黑原生 GT 双分支证据 |
| [故障注入逐文件产物](https://github.com/patrick-andstar/fogeryagent/tree/0d18c021445306c999c233dcaf630ce4dd336bbb/results/phase0/faults) | 受控 TP/FN/FP/TN、损坏掩码、缺失结果、极小 GT 和 cls_only 等证据，保存在 Phase 0 提交中 |
| `results/phase0/_regression_eval/` | 1720 条官方/扩展评测四件套 |
| `results/phase0/_audit_eval/` | 全量/内容干净/家族严格子集评测 |
| `scripts/*.py` | 全部基础设施脚本；与远端 `ext_eval/` SHA-256 一致 |

---

## 11. 结论与 Phase 1 注意事项

1. **工程门禁全部通过**：固定 prompt、适配器、故障阻断、解析器、双 TP 分母、诊断 GT、800 组 Bootstrap、捷径基线折内填充、缓存键与 gitignore 均已闭环。
2. **CASIA v1 仍为背景校准集**：784/800 真图精确重复；731/920 假图近重复（663 SSIM + 68 MAD-only）；家族级干净子集为 0。不得作为独立零样本证据。
3. **Phase 1 主表使用独立底图数据集**（MagicBrush、OpenSDID、Korus、Columbia 等），并继续按 `source_group_id` 做家族级去重。
4. **batch=64 定位全链路余量 3,544 MiB**（Agent 21,020 / 24,564 MiB）：4/4 阶段 GPU 检查（含 Stage 4 后）全部 `query_ok=true, 1 MiB, 0 apps`；高分辨率/长轨迹时保持监控，必要时降 batch 或限制 `max_model_len`；工具服务/SAM2 继续严格串行。
5. **外部真实 Parquet 尚未全量导出**：适配器已通过严格 schema fixture 自测；Phase 1 首次真实运行时仍应记录 HF revision 与抽样联表。
6. **日志现在可入库**：`.gitignore` 已放行 `results/**/*.log`，根目录临时 `*.log` 仍忽略。未执行任何 `git commit/push`。
