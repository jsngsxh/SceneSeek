# 本机构建与验证

原始 ARM64 安装包由作者保留并重新提供。包名 app.sceneseek，versionCode 10 / versionName 0.3.7，minSdk 29，debug 签名已验证，未增加联网权限。其 SHA-256 见 README。

源码从项目原有编辑记录及保留的训练文件恢复，重建使用官方 Gradle 8.11.1 wrapper，Java 和 Python 核心测试已通过。已成功执行 :app:assembleDebug，重建 APK 与原版的 375 个内部文件名完全一致，其中 374 个文件的大小和 CRC 相同；唯一不同的 classes3.dex 包含相同 104 个类，10,130 条反汇编指令逐项匹配（忽略引用索引和地址）。不是逐字节相同的 APK。

本机准备 Android SDK 34、Build Tools 35.0.0、JDK 17 或 21，设置 ANDROID_HOME。执行 `bash scripts/prepare-android-assets.sh`，它使用经过校验的原版 APK 提取必要模型、native 库与许可；如已经持有原 APK，直接执行 `bash scripts/prepare-android-assets.sh /path/to/SceneSeek-0.3.7-Offline.apk`。不会通过脚本安装应用或执行 APK 内的二进制。

```bash
cd android
./gradlew :app:assembleDebug
```

如只需要原版 App，无须重新构建；从 [v0.3.7 Releases](https://github.com/jsngsxh/SceneSeek/releases/tag/v0.3.7) 下载安装，GitHub 返回的 SHA-256 已确认与本地原 APK 完全一致。

运行 Java 纯逻辑测试（根目录）：

```bash
mkdir -p .runtime/java-tests
javac -d .runtime/java-tests android/app/src/main/java/app/sceneseek/{OfflineTimeline,ClipBoundary,SearchQuery,SearchSampling}.java android/tests/{OfflineTimelineChecks,SearchQueryChecks,SearchSamplingChecks}.java
for t in OfflineTimelineChecks SearchQueryChecks SearchSamplingChecks; do java -cp .runtime/java-tests app.sceneseek.$t; done
```

桌面命令 `python -m sceneseek --help`，研究单测见 TRAINING.md。需要 Android 真机评估实际推理耗时、内存和不同素材效果。
