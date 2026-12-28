# SceneSeek

Offline natural-language video moment retrieval.

SceneSeek accepts a local video and a Chinese natural-language query, and returns candidate timestamp ranges. Android v0.3.7 performs image/text matching on-device with EmbeddingGemma 2 Text Vision 440M, adaptive temporal sampling, scene-aware candidate generation, boundary refinement, preview and clip export. The desktop baseline uses local Qwen3-VL 4B through llama.cpp, PyAV and Python.

- [Download Android APK](https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/SceneSeek-0.3.7-Offline.apk) · [video examples](examples/)
- [Installation and usage (Chinese)](README.md)
- [Technical design](docs/TECHNICAL.md)
- [Training and evaluation](docs/TRAINING.md)

Research code includes a frozen multimodal encoder, ridge-regression candidate reranking and temporal logistic heads. These experimental heads are not represented as deployed Android weights. Private training videos and unavailable cloud checkpoints are not distributed. The restored source and original APK are distinguished in the release notes.
