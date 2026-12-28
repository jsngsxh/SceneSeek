# SceneSeek · 一句话找视频片段

**用自然语言在本地视频中查找对应的时间区间，而不是逐帧拖动进度条。**

![Android](https://img.shields.io/badge/Android-10%2B-3DDC84)
![Version](https://img.shields.io/badge/release-v0.3.7-blue)
![Local inference](https://img.shields.io/badge/inference-local-green)

[Android 安装包（下载 APK）](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/SceneSeek-0.3.7-Offline.apk) · [电脑端使用](#电脑端linuxmacoswindows) · [技术细节](docs/TECHNICAL.md) · [训练与评测](docs/TRAINING.md) · [英文简介](README.en.md)

## 功能介绍

- 输入一段本地视频和一句中文描述，返回零个、一个或多个相关片段的时间戳。
- 手机端：离线搜索、预览、手动调整起止点，导出 MP4 到相册；可标记弱证据结果为「待确认」。无需将视频上传至服务器。
- 电脑端：使用本机 Qwen3-VL 模型，输出结构化 JSON，支持后处理和评测。
- 自适应抽帧：短片密集搜索，长片减少初筛帧数；候选边界再细查。支持本机模型推理、查询与视频时间戳对齐。
- 可选的标注工作台、冻结特征训练、时序定位与重排实验源代码。

## 示例

![咖啡视频示例](examples/espresso-preview.jpg)

输入：「找出从上往下拍白色杯子里已经盛有浓缩咖啡的镜头，每次出现都单独返回。」

历史电脑端实测返回：

| 片段 | 开始 | 结束 |
| --- | --- | --- |
| 1 | 00:02.269 | 00:04.396 |
| 2 | 00:43.510 | 00:46.405 |

[输入视频](examples/espresso-input.compact.mp4) · [结果片段 1](examples/espresso-match-01.compact.mp4) · [结果片段 2](examples/espresso-match-02.compact.mp4) · [JSON](examples/espresso-result.json)。

高清视频：[原片](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/espresso-input.mp4) · [结果 1](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/espresso-match-01.mp4) · [结果 2](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/espresso-match-02.mp4)。

示例为原素材静音转码及历史预测区间裁剪，不是新一轮模型推理。素材作者 Rosatrieu，CC BY-SA 3.0，详见 [示例许可](examples/README.md)。

## Android 手机直接安装

1. 下载 [SceneSeek-0.3.7-Offline.apk](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/SceneSeek-0.3.7-Offline.apk)（约 486 MiB），或访问 [v0.3.7 Release](https://github.com/jsngsxh/SceneSeek/releases/tag/v0.3.7)。原 APK 的签名及 GitHub 服务端 SHA-256 均已校验。
2. 支持 Android 10+、ARM64（arm64-v8a）。确保有至少约 1.5 GB 空闲存储；首次搜索会解包模型，耗时因手机而异。允许浏览器/文件管理器安装未知来源应用后安装。
3. 打开 App → 从相册选视频 → 输入描述 → 搜索 → 选中结果预览 → 手调边界 → 导出。
4. APK 为原开发版 debug 签名；非应用商店发布，系统出现常规安装提示属正常。先核对 SHA-256。此签名只用于历史测试版，不代表生产密钥。

原文件 SHA-256：`37f6ca4f87455fbdbd8ee6b3e6696b60e28b3071ed8cde2586eee69b388e767b`。

## 电脑端（Linux/macOS/Windows）

安装 Python 3.11 或 3.12，安装与操作系统匹配的 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12898) 程序。另需 Qwen3-VL 4B Instruct 的 GGUF 量化语言模型与对应 mmproj 视觉投影文件。CPU 能运行，但有兼容 GPU 更快。

```bash
git clone https://github.com/jsngsxh/SceneSeek.git
cd SceneSeek
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 使用 `py -3.11 -m venv .venv`，然后 `.\.venv\Scripts\Activate.ps1`。将模型及 mmproj 文件下载到本地后替换下面两个路径：

```bash
llama-server --model /path/to/qwen3-vl-4b-instruct-q4_k_m.gguf \
  --mmproj /path/to/mmproj.gguf --alias qwen3-vl:4b-instruct \
  --host 127.0.0.1 --port 11435 --ctx-size 8192 --parallel 1 --cache-ram 0
```

GPU 加速参数按 [llama.cpp 官方文档](https://github.com/ggml-org/llama.cpp) 与实际设备选择。另开终端：

```bash
python -m sceneseek "/path/to/video.mp4" "找出有人喝咖啡的片段"
python -m sceneseek --help
```

输出 JSON 中含 `clips`、`start_ms`、`end_ms`、`reason`、`needs_review` 和复核信息。仅连接本机模型端口。桌面基线和 Android 端采用不同架构，不承诺二者结果完全一致。

## 从源码构建 Android

JDK 17/21，Android SDK 34，Build Tools 35.0.0，Gradle Wrapper 已附带（8.11.1）。在 Linux/macOS 或 Windows WSL 中：

```bash
bash scripts/prepare-android-assets.sh
cd android
./gradlew :app:assembleDebug
```

生成 `android/app/build/outputs/apk/debug/app-debug.apk`。详见 [构建说明](docs/BUILD.md)，含从原 APK 提取校验资源的可复现途径。

## 技术架构

```text
Android 本机视频 → 时间自适应抽帧 → 冻结图文编码器 → 归一化向量相似度
                → 时间轴候选 + 镜头变化 → 首尾密集复核 → 预览/剪辑/导出
Desktop 视频 → 窗口采样 → 本机 Qwen3-VL 初筛 → 候选复核与连续性检查 → JSON
Research 标注 → 缓存冻结特征 → 岭回归重排 / 时序逻辑回归 → 独立评估
```

- Android：Java、Media3、MediaPipe 与 LiteRT-LM、EmbeddingGemma 2 Text Vision 440M。
- Desktop：Python、PyAV、Pillow、llama.cpp、Qwen3-VL 4B。
- Research：NumPy、MediaPipe，数据集按原片隔离，时间交并比评估。下游重排和时序头属于独立实验，**不将它们宣传为 0.3.7 APK 已部署权重**。
- 可选标注工作台：[platform](platform/README.md)。

## 公开范围与局限

本仓库整理了历史原始源码、公开示例和可复现训练代码；原 APK 已找回并在 v0.3.7 Release 发布。恢复后的源码经过单元测试；原实验用私有原片、账号、密钥、未确认再分发权的训练数据与未找回的云端权重均不公开。0.3.7 只依据视频画面，不能保证复杂因果、声音查询、极短动作或所有题材的准确性；长视频的采样间隔可能漏过短事件。

[技术文档](docs/TECHNICAL.md) · [训练/评测](docs/TRAINING.md) · [构建和验证](docs/BUILD.md) · [第三方许可](third_party/README.md)
