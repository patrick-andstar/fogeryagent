# ForgeryVCR 主动取证实验

本仓库记录图像篡改检测毕设的跨数据集摸底与定向对照。当前执行方案为 [v3.0](test_fogeryVCR_plan.md)。

| 阶段 | 范围 | 结果 |
| --- | --- | --- |
| Phase 0 | CASIA v1 复现、训练集重叠审计、推理与评测验收 | [验收报告](results/phase0/phase0_report.md) |
| Stage 1 | ForgeryVCR 与 TruFor 同批六域评测，共 1,400 张 | [体检总表](results/fast_probe/summary_report.md) |
| Stage 2 | OpenSDID 固定探针与 MagicBrush SAM2 配对诊断 | [诊断报告](results/fast_probe_stage2/summary_report.md) |

两阶段的对比图、分桶和错例汇总在 [交互报告](results/stage1_stage2_report.html)。下载 HTML 后可直接用浏览器打开。旧方案见 [v2.17 归档](docs/archive/test_fogeryVCR_plan_v2.17.md)。

## 实验入口

- 快速抽样与导出使用 [fast_probe_export.py](scripts/fast_probe_export.py)，数据版本见 [pinned_revisions.json](results/pinned_revisions.json)。
- Stage 1 使用 [run_fast_probe.sh](scripts/run_fast_probe.sh) 串行执行两模型，再用 [report_fast_probe.py](scripts/report_fast_probe.py) 汇总。
- Stage 2 使用 [run_stage2_probe.sh](scripts/run_stage2_probe.sh) 复用 Stage 1 的预测、清单和工具图，再用 [report_stage2_probe.py](scripts/report_stage2_probe.py) 生成报告。

脚本部署在 ForgeryVCR 上游仓库的 `ext_eval/`。远端数据源、权重、环境和评测目录见 [执行计划](test_fogeryVCR_plan.md) 和 [Phase 0 环境记录](results/phase0/remote_env_lock.json)。
