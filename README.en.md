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

## Updates and privacy

The separate `UpdateCheck.exe` helper checks when the last attempt occurred eight seconds after startup and periodically while the app is open. Automatic requests occur at most once every 12 hours. Checks are deferred during analysis. Network failures are silent and the next scheduled check will retry. No update service stays installed after you close the viewer.

To disable update requests, choose **软件更新 → 关闭联网检查** (Software updates → Disable online checks). To start offline from the first launch, place an empty file named `.NoduleStudio-offline` beside the outer EXE before running it.

Standard mode requests only a public version bulletin from GitHub. GitHub receives normal connection metadata such as the IP address. The helper does not send file paths, images or annotations. When a newer stable version is available, **Yes** opens the GitHub release page. **No** postpones the same reminder for 24 hours. Private downloads require an authorized GitHub account. Otherwise, ask the publisher for the new EXE.

Advanced mode can query private Releases directly using your own fine-grained GitHub token. Limit it to read-only Contents access for this repository. Windows DPAPI encrypts the stored token for the current user beside the application. Distribute only the outer EXE. The helper verifies download size and SHA-256 before you open the new file manually. Disabling online checks removes the saved token.

## First release for maintainers

1. Keep `hanyuyaocn/NoduleStudio` private. Commit reviewed source to `main` and create a stable release for that commit. Match the tag to [version.py](version.py), for example `v4.2.1`. Attach the matching EXE and `.exe.sha256` file from `Releases`.
2. If publishing the version number is acceptable, create a separate public repository named `hanyuyaocn/NoduleStudio-Updates`. Keep the source repository private.
3. Upload **only** `Releases/latest.json` to the root of the bulletin repository’s `main` branch. Verify the [version bulletin](https://raw.githubusercontent.com/hanyuyaocn/NoduleStudio-Updates/main/latest.json) is readable while signed out.
4. In the viewer, select **软件更新 → 开启并立即检查** (Software updates → Enable and check now). A manual check should report when the version is current. Automatic checks stay silent in that case.

If you cannot disclose the version number, skip steps 2 and 3 and use advanced mode. Anonymous clients cannot check private releases.

## Subsequent releases

Update `VERSION` in [version.py](version.py) and commit the source. Choose one of the following workflows. Check for existing artifacts first because the builder refuses to overwrite an existing version.

- **Manual** — Run `python release_lite.py --build` on a configured Windows machine. Publish the release in the main repository, then replace the bulletin’s `latest.json`. It contains only the `tag_name` field.
- **Automated** — From a clean `main` checkout with Git, GitHub CLI and the build environment configured, run `python publish.py --announce`. This builds the EXE, pushes the commit, creates the release, verifies the source revision and artifact digest, then updates the existing public bulletin. Omit `--announce` to leave the bulletin unchanged.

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
