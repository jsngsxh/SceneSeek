# 第三方组件

SceneSeek 自有代码和第三方模型、库及媒体分别遵守各自许可。

- EmbeddingGemma 2 Text Vision 440M LiteRT-LM: Apache-2.0, [官方模型](https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm), [许可文本](EmbeddingGemma-APACHE-2.0.txt)。
- llama.cpp: MIT, [官方发布](https://github.com/ggml-org/llama.cpp/releases/tag/b12898), [许可文本](llama.cpp-LICENSE.txt)。
- MediaPipe, Media3, LiteRT-LM 等 Android 依赖由 Gradle 解析，遵循原库许可。
- Pose Landmarker / EfficientDet Lite0 模型为官方 MediaPipe 模型；原 APK 包含上述资源和许可，构建时下载或从原 APK 校验提取。
- Qwen3-VL 模型单独获取，适用对应模型卡许可。
- Youku 数据集 CC BY-NC-SA 4.0，训练数据不随仓库发布。
- 公开视频 CC BY-SA 3.0（见 examples/README.md），不适用代码许可证。
