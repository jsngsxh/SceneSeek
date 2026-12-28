# 技术设计

## Android 端生产流程（0.3.7）

1. Android MediaMetadataRetriever 基于源视频时间戳读取画面；SearchSampling 根据视频时长计算 250ms 的整数步长，10 秒内约 1 秒、1 分钟约 1.25 秒、2 分钟约 1.5 秒；30 分钟约 15 秒。首轮样本预算 120 帧，窗口中点取样。
2. EmbeddingGemma 2 Text Vision 440M（270M 文本骨干 + 170M 视觉编码器）为冻结预训练模型，输出 768 维共享语义向量。MediaPipe Universal Embedder / LiteRT-LM 在本机执行图文编码，归一化向量点积给出匹配信号。缓存当前视频的采样向量，同片重复查询可以复用。
3. OfflineTimeline 结合相邻画面变化进行分数平滑；当变化很大时不跨镜头平滑。以约第 40 百分位数估计背景，结合最小阈值 0.690、相对显著度 0.04；聚合高分时间区间，弱证据或镜头边缘不稳定的候选标为待确认。
4. ClipBoundary 对候选向前后复查，每侧最多扩展 12.5 秒，细查约 250ms；使用语义分数和参考画面相似度判定边缘，对短空档进行连续性核验。如果缺乏证据则不强制合并。
5. MainActivity 提供区间预览与手调；MediaTaskService 在 Android 前台服务中执行搜索/导出，可通知、取消和恢复 UI 状态；Media3 导出原视频时间范围至相册。联网权限在 manifest 中被移除。长时停机或系统强制终止需重新搜索。
6. 0.3.7 的统一搜索入口不调用此前针对俯卧撑的专用识别分支或双表述实验；历史类保留用于研究。

代码入口：`android/app/src/main/java/app/sceneseek/`（SearchSampling、OfflineSearch、OfflineTimeline、ClipBoundary、MediaTaskService、MainActivity）。模型 [官方说明](https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm)。

## 桌面基线

PyAV 按原时间戳解码/抽帧、Pillow 生成带帧编号画面，Qwen3-VL 4B Instruct 量化模型经 llama.cpp 本机 HTTP 接口处理。初筛每秒 1 帧，20 帧窗口、10 帧重叠。复查候选附近每 250ms 抽帧，模型给出确认、拒绝、待确认并修正边界。连续性复核检查相邻窗口及空档，避免重复区间。输出为可机器读取的 JSON。代码 `sceneseek/search.py`、`video.py`、`__main__.py`。

## 训练实验不是生产模型

冻结共享图文编码器，离线提取视频帧和查询向量。重排器基于相关性及邻近分数统计等特征训练岭回归线性权重，重新评分候选，不直接训练大型视觉语言模型。独立时序实验用逻辑回归的内部、起点、终点三个 sigmoid 输出学习片段边界。训练和推理复查彼此独立；无候选召回时重排不能恢复漏检。

完整实验代码见 benchmark；训练方法、历史报告范围和评估约束见 [TRAINING.md](TRAINING.md)。
