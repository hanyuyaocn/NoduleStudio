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

## 更新与隐私

默认检查由独立的 UpdateCheck.exe 执行。启动 8 秒后及运行中定时核对上次尝试时间，自动联网最多每 12 小时一次。分析繁忙时延后。网络失败静默跳过，下一轮再试。关闭程序后没有常驻更新服务。要完全断网，点「软件更新 → 关闭联网检查」。部署前也可在外层 EXE 同目录放置名为 .NoduleStudio-offline 的空文件。

普通模式仅向 GitHub 请求公开公告。请求会产生常规网络元数据，例如 IP 地址，不上传输入路径、影像或标注。检测到更高的正式版本后，选“是”打开固定的 GitHub 发布页，选“否”推迟同一版本提醒 24 小时。私有下载仍需有权限的 GitHub 账号。如果没有访问权限，向发布者索取新版 EXE。

高级模式可使用个人细粒度令牌直接访问私有 Releases，仅授权目标仓库 Contents 只读。凭据用当前用户的 Windows DPAPI 加密并保存在程序旁。仅分发外层 EXE。下载经大小与 SHA-256 校验，新文件由用户手动打开。关闭联网检查将清除已保存的授权。

## 发布者首次设置

1. 保持 hanyuyaocn/NoduleStudio 私有。将审阅通过的源码提交到 main，再对该提交创建正式 Release。标签与 version.py 一致，例如 v4.2.1。附件选 Releases 中同版本的 EXE 和 .exe.sha256。
2. 若允许公开版本号，在 GitHub 新建独立的公开仓库 hanyuyaocn/NoduleStudio-Updates。不要变更主仓库的可见性。
3. 仅上传 Releases/latest.json 到公告仓库 main 分支的根目录。不要上传整个 Releases 文件夹。浏览器未登录时应能访问 https://raw.githubusercontent.com/hanyuyaocn/NoduleStudio-Updates/main/latest.json 。
4. 在软件里点「软件更新 → 开启并立即检查」。没有新版本时，手动检查应提示当前没有更新。自动检查在此情况下静默。

如果不允许公开任何信息，跳过第 2、3 步，改用高级模式，普通用户无法匿名获得私有版本号。

## 后续发布

先修改 version.py 中的 VERSION，再提交源码。手动方式在已配置依赖的 Windows 机器运行 python release_lite.py --build，发布主仓库 Release，最后替换公告仓库的 latest.json。公告文件只含 tag_name。

也可在配置好 Git、GitHub CLI 和构建环境的干净 main 分支执行 python publish.py --announce。此命令会构建、推送提交、创建 Release、验证对应提交与附件摘要，再更新已经存在的公开公告文件。省略 --announce 时不更新公开公告。两种发布方式二选一。已构建的版本不能重复构建，需先确认版本号和现有产物。

## 审阅入口

- studio_lite.py、series_io.py、studio_series.py 负责桌面交互、切片排序、标注和导出。
- studio_engine.py、studio_phase4.py、NoduleStudio/Data 负责本地 ONNX 推理。
- studio_metrics.py 使用独立参考掩膜评估原始预测。
- scale/ 与 auto_train.py 等提供训练和研究代码，不包含完整原始训练数据。
- UpdateCheck.cs、tests/CheckUpdates.cs、release_lite.py 与 publish.py 负责更新、测试、打包和发布。

构建使用 Windows x64、Python 3.13、requirements-studio4.txt 和 .NET Framework 编译器。开发运行可用 python studio_lite.py。更新按钮仅在打包版显示。

[数据来源与许可](NoduleStudio/Data/CREDITS.txt) · [English](README.en.md)
