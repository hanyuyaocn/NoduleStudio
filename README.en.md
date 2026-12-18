# Nodule Studio Lite

[![切换到简体中文](docs/lang-zh.svg)](README.md) [![English (current)](docs/lang-en-active.svg)](README.en.md)

Nodule Studio Lite is a Windows x64 research tool for lung nodule segmentation and manual review. Image import, inference, evaluation and export run locally. For research and teaching only. Predictions may include false positives and missed nodules.

## Quick start

Download `NoduleStudioLite-x.y.z.exe` from the private repository’s Releases page. Run it from a writable local folder. Users of earlier versions must manually install 4.2.1 or later to receive automatic notifications by default.

| Mode in the app | Input | When to use it |
| --- | --- | --- |
| 扩展复核 · Expanded review | PNG, JPEG, NIfTI, DICOM | Retain more candidates in continuous series, with potentially more false positives |
| 严格筛选 · Strict filtering | PNG, JPEG, NIfTI, DICOM | Keep only high-scoring candidates in continuous series, with a greater risk of missed nodules |
| Phase 4 · 3D 复核 | NIfTI or a folder containing one DICOM series | Review a full chest CT with original Hounsfield units and slice spacing |

1. Select a mode, then drag in the images or click **打开文件夹** (Open folder). Extract archives first. Store reference masks separately from the input images.
2. For a complete series from one patient with consistent orientation and dimensions, verify the order and select **连续切片** (Continuous slices). Choose **逐张分析** (Independent images) for scattered images or missing slices. Single and independent images use the base model without series thresholds.
3. Click a candidate ID to inspect its contour. Edit with the brush, eraser or polygon tool. Press **Ctrl + S** to export. Source images are excluded by default.
4. If you have independent reference masks, select **选择参考掩膜并评估** (Evaluate with reference masks). Supply one matching binary PNG per image with the same base filename, or a spatially aligned binary NIfTI for a CT volume. Dice, precision and recall measure the original predictions before editing. Accuracy cannot be measured without reference labels.

## Point-guided ground-glass annotation

Select **磨玻璃 · 点选勾画**, then click the center of a suspected region. Review adjacent slices, edit with the brush or undo with Ctrl+Z. Existing labels are protected against overlap. A proposed contour does not establish a diagnosis.

[ggn.py](ggn.py) averages four flipped Axis64 predictions on CT volumes and selects a nearby 3D component. PNG/JPEG uses local contrast on the current slice only. The user supplies the location. Automatic evaluation still measures the original unedited predictions. No external clinical validation.

## Updates and publishing

Automatic checks run at most once every 12 hours. Right-click **检查更新** to disable them. Images stay local. The updater reads public GitHub Releases directly, without tokens or a separate bulletin. Anonymous checks cannot access a private repository. Confirm to download, verify size and SHA-256, then launch the new file manually.

Commit VERSION and NOTES changes in version.py. Run python release_lite.py --build and attach the EXE and checksum to a stable release tagged v plus the version against the same commit. Alternatively run python publish.py on a clean main branch. The script does not change repository visibility.

## Source review

| Area | Files |
| --- | --- |
| Desktop UI, slice ordering, annotation and export | [studio_lite.py](studio_lite.py), [series_io.py](series_io.py), [studio_series.py](studio_series.py) |
| Local ONNX inference | [studio_engine.py](studio_engine.py), [studio_phase4.py](studio_phase4.py), [model files](NoduleStudio/Data/) |
| Evaluation against independent reference masks | [studio_metrics.py](studio_metrics.py) |
| Training and research code, excluding the full raw dataset | [scale](scale/), [auto_train.py](auto_train.py) |
| Updates, tests, packaging and publishing | [UpdateCheck.cs](UpdateCheck.cs), [tests](tests/CheckUpdates.cs), [release_lite.py](release_lite.py), [publish.py](publish.py) |

Build on Windows x64 with Python 3.13, the dependencies in [requirements-studio4.txt](requirements-studio4.txt) and the .NET Framework compiler. Run `python studio_lite.py` for development. The update button appears only in packaged builds.

[Data sources and license](NoduleStudio/Data/CREDITS.txt) · [简体中文](README.md)
