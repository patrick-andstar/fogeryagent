# ForgeryVCR 跨数据集快速摸底

固定种子 2026，双模型同一批 **1,400 张**。分类及定位分数以 0–100 表示，差值为百分点。

| 数据集 | 真/假 | ForgeryVCR BalACC / Recall / FPR / PixF1 / BoxIoU | TruFor BalACC / Recall / PixF1 | Δ BalACC / PixF1 | ELA / NPP / FFT / Zoom / 双探针 | 主要失分桶 |
| --- | ---: | --- | --- | --- | --- | --- |
| Columbia | 100/100 | 88.5 / 100.0 / 23.0 / 81.9 / 92.1 | 99.5 / 100.0 / 81.3 | -11.0 / +0.6 | 142 / 61 / 0 / 70 / 1.5% | B3 误报 23、B8 框对、掩码偏 5 |
| Korus | 100/100 | 67.0 / 56.0 / 22.0 / 29.9 / 18.2 | 64.0 / 29.0 / 22.4 | +3.0 / +7.5 | 126 / 79 / 0 / 87 / 2.5% | B2 漏检 44、B3 误报 22 |
| MagicBrush T1 | 100/100 | 80.0 / 93.0 / 33.0 / 27.1 / 23.3 | 81.5 / 74.0 / 30.1 | -1.5 / -3.0 | 138 / 69 / 0 / 80 / 3.5% | B6 低框 IoU 55、B3 误报 33 |
| OpenSDID Partial | 150/150 | 58.3 / 27.3 / 10.7 / 10.3 / 8.0 | 58.7 / 28.7 / 13.6 | -0.3 / -3.3 | 172 / 144 / 0 / 132 / 5.3% | B2 漏检 109、B6 低框 IoU 24 |
| AutoSplice Q75 | 100/100 | 81.5 / 81.0 / 18.0 / 42.4 / 36.8 | 62.0 / 54.0 / 25.7 | +19.5 / +16.7 | 114 / 88 / 0 / 111 / 1.0% | B6 低框 IoU 31、B2 漏检 19 |
| OSN-DSO | 0/300 | — / 66.3 / — / 47.4 / 37.8 | — / 52.0 / 43.5 | — / +3.9 | 225 / 83 / 0 / 130 / 2.7% | B2 漏检 100、B6 低框 IoU 57 |

| OSN-DSO | 假图/定位 | FVCR Recall / PixF1 / BoxIoU | TruFor Recall / PixF1 | ΔClean Recall / PixF1（FVCR，TruFor） | ELA / NPP / FFT / Zoom / 双探针 |
| --- | ---: | --- | --- | --- | --- |
| Clean | 100/100 | 72.0 / 53.8 / 44.5 | 97.0 / 88.7 | — | 75 / 26 / 0 / 46 / 1.0% |
| Wechat | 100/100 | 57.0 / 40.5 / 31.1 | 21.0 / 15.4 | -15.0 / -13.3；-76.0 / -73.3 | 71 / 35 / 0 / 40 / 6.0% |
| Weibo | 100/100 | 70.0 / 47.9 / 37.8 | 38.0 / 26.4 | -2.0 / -5.8；-59.0 / -62.3 | 79 / 22 / 0 / 44 / 1.0% |

| OpenSDID Partial 分组 | 真/假 | FVCR Recall / PixF1 | TruFor Recall / PixF1 | 主要失分桶 |
| --- | ---: | --- | --- | --- |
| flux | 50/50 | 24.0 / 9.3 | 24.0 / 13.8 | B2 漏检 38、B6 低框 IoU 7 |
| sd3 | 50/50 | 38.0 / 18.1 | 34.0 / 19.0 | B2 漏检 31、B6 低框 IoU 9 |
| sdxl | 50/50 | 20.0 / 3.4 | 28.0 / 8.0 | B2 漏检 40、B6 低框 IoU 8 |

| MagicBrush T1 分组 | 真/假 | FVCR Recall / PixF1 | TruFor Recall / PixF1 | 主要失分桶 |
| --- | ---: | --- | --- | --- |
| Add | 16/16 | 100.0 / 29.8 | 93.8 / 39.4 | B6 低框 IoU 8、B3 误报 6 |
| Attribute | 21/21 | 85.7 / 23.1 | 66.7 / 29.4 | B6 低框 IoU 11、B3 误报 6 |
| Other | 26/26 | 96.2 / 20.6 | 73.1 / 23.7 | B6 低框 IoU 20、B3 误报 13 |
| Remove | 15/15 | 86.7 / 17.3 | 46.7 / 11.2 | B6 低框 IoU 10、B3 误报 5 |
| Replace | 22/22 | 95.5 / 43.4 | 86.4 / 44.4 | B7 中等框 IoU 9、B6 低框 IoU 6 |

PixF1 在有 GT 的假图上逐图平均，分类漏检或无法解析计零。TruFor 按源图尺寸推理，图级和像素阈值均为 0.5。仅套用像素阈值的结果记为 pixf1_ungated。BoxIoU 使用无面积过滤的诊断框。工具列为执行次数，双探针为每图调用至少两种取证工具的比例。

Columbia 真图以不同发布裁片计数，部分裁片共享相机和拍摄帧。OSN 三版共享 100 个底图，平台差值以同底图的 Clean 为参照。[Columbia 数据说明](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/)

MagicBrush 掩码以原始 RGBA 的透明区域为编辑区，类别按指令文本分组。100 张假图原始尺寸均为 1024×1024，98 张真图为 500×500，尺寸及其重采样痕迹可能影响分类。TruFor 在该域作参考。[MagicBrush 数据说明](https://huggingface.co/datasets/osunlp/MagicBrush)

OpenSDID 每个生成器从一个含 Partial 真假图的固定分片内抽样。Korus 按四种相机各抽 25 对，使用 1920×1080 TIFF，掩码合并灰白区域。[OpenSDID 数据说明](https://huggingface.co/datasets/nebula/OpenSDI_test) · [Korus 数据说明](https://www.pkorus.pl/downloads/dataset-realistic-tampering)

[典型错例拼图](failure_cases.png) · [完整指标与分桶](summary_metrics.json)
