# Nodule Studio Lite

[![简体中文（当前）](docs/lang-zh-active.svg)](README.md) [![Switch to English](docs/lang-en.svg)](README.en.md)

Windows x64 肺结节分割与人工复核研究工具。影像导入、推理、评估与导出均在本机运行。仅供科研与教学，结果可能漏检或误报。

## 快速上手

从私有仓库的 Releases 获取对应版本的 NoduleStudioLite-x.y.z.exe。复制到本地可写目录后启动。旧版需要手动换到 4.2.1 或更高版本才能使用默认自动提醒。

| 分析模式 | 输入 | 适用场景 |
| --- | --- | --- |
| 扩展复核 | PNG、JPEG、NIfTI、DICOM | 对连续序列保留更多候选，可能增加误报 |
| 严格筛选 | PNG、JPEG、NIfTI、DICOM | 对连续序列仅保留高分候选，可能增加漏检 |
| Phase 4 · 3D 复核 | NIfTI 或单个 DICOM 序列文件夹 | 使用有原始 HU 值与层间距的完整胸部 CT |

1. 选择模式，再拖入影像或点击「打开文件夹」。使用压缩包时先解压，原图和参考掩膜分开存放。
2. 多张图片属于同一患者、方向与尺寸一致且层序完整时，核对排序并选「连续切片」。零散或缺层图片选「逐张分析」。单张及逐张分析使用基础模型，不应用序列筛选阈值。
3. 点击候选编号跳转并复核轮廓。可用画笔、橡皮擦或多边形工具修订，按 **Ctrl + S** 导出结果。默认不附带原图。
4. 如有独立参考掩膜，点击「选择参考掩膜并评估」。图片组需每张对应一张同名黑白 PNG，完整 CT 需空间对齐的二值 NIfTI。Dice、查准率和检出率针对原始预测计算。没有参考标注时无法计算真实准确率。

## 磨玻璃区域辅助勾画

导入影像后，点击「磨玻璃 · 点选勾画」，再单击可疑区域中心。系统新增一个独立编号。滚轮逐层检查，画笔修订，Ctrl+Z 撤销。若与已有标注重叠，将保留原有标注。点击并不确认病变性质。

[ggn.py](ggn.py) 对完整 CT 使用 Axis64 加四种翻转方向的概率平均，选择靠近点击位置的三维区域。PNG/JPG 使用单层局部对比度，不能恢复物理尺寸。该功能需要人工定位，自动评估仍仅针对原始自动预测。未经外部临床验证。

## 更新与发布

自动检查最多每 12 小时一次。右键「检查更新」可关闭。影像始终本机处理。通过 GitHub 公开 Releases 读取正文，不需要令牌或独立公告仓库。仓库保持私有期间匿名更新不可用。确认安装后下载并核验大小与 SHA-256，再手动打开新版。

修改 version.py 中的 VERSION 和 NOTES 并提交。手动运行 python release_lite.py --build 后将 EXE 与校验文件附到对应提交的正式 Release，标签为 v 加版本号。也可在干净的 main 分支上用 python publish.py 构建和发布。两种方式选其一。发布脚本不改变仓库可见性。

## 审阅入口

- studio_lite.py、series_io.py、studio_series.py 负责桌面交互、切片排序、标注和导出。
- studio_engine.py、studio_phase4.py、NoduleStudio/Data 负责本地 ONNX 推理。
- studio_metrics.py 使用独立参考掩膜评估原始预测。
- scale/ 与 auto_train.py 等提供训练和研究代码，不包含完整原始训练数据。
- UpdateCheck.cs、tests/CheckUpdates.cs、release_lite.py 与 publish.py 负责更新、测试、打包和发布。

构建使用 Windows x64、Python 3.13、requirements-studio4.txt 和 .NET Framework 编译器。开发运行可用 python studio_lite.py。更新按钮仅在打包版显示。

[数据来源与许可](NoduleStudio/Data/CREDITS.txt) · [English](README.en.md)
