# 训练与评估

安装 Python 3.11 环境与 JDK，`pip install -r requirements-training.txt`。

- 数据集：[Youku Dense Caption](https://github.com/OpenSearch-AI/Youku-Dense-Caption)，作者发布的 CC BY-NC-SA 4.0。遵守其当前授权；只发布训练工具，不重新分发视频或标注数据。
- 同一原片只能出现在一个数据分区；以不同原片隔离训练、调参和评测。部分标注并不等于全片穷举，未匹配预测不能一律称为误报。
- `benchmark/prepare_youku.py`、`youku_corpus.py` 做切分、数据清单、SQLite 进度与特征缓存。
- `benchmark/temporal_features.py` 冻结模型抽帧，构建查询/帧向量。
- `benchmark/train_youku_ranker.py` 学习线性岭回归重排；`train_temporal.py` 试验时序头；`compare_ranker_replay.py` 等复用统一候选和同样时间帧进行对照。
- 区间一对一匹配，时间 IoU ≥ 0.5；分别记录漏检、未匹配预测、待确认和起止误差。

```bash
bash scripts/prepare-offline-model.sh
python -m benchmark.youku_corpus --inventory-output /path/to/inventory.json
python -m benchmark.youku_corpus --root /path/to/work --workers 4 --sample-ms 2000 --vision-delegate cpu --max-videos 48
python -m benchmark.train_youku_ranker --root /path/to/work
python -m unittest benchmark.test_quality_gate benchmark.test_train_temporal benchmark.test_youku_corpus
```

历史开发回放中，32 条中文验收的 0.3.5 双表述复核保持 17 个确认命中，确认误报由 18 至 14；这只是该回放的精度/待确认取舍，不是通用准确率。0.3.7 自适应采样在 7 条短片查询、6 个参考事件中，确认命中由旧粗搜 3 至 5；长片报告只模拟抽帧覆盖机会。原始完整云端报告、最终训练权重未从删除目录中找回，不宣称独立复现了这些数字，不发布私有数据。

开发基线与其他试验请自行准备合规原片和标注；视频数据不随仓库分发。历史基线素材来源：Rosatrieu 的 [Espresso video](https://commons.wikimedia.org/wiki/File:Espresso_video.ogv)（CC BY-SA 3.0）及 NASA 的 [Crew-1 launch](https://commons.wikimedia.org/wiki/File:Liftoff_of_NASA%27s_SpaceX_Crew-1_Mission.webm)（来源页标注美国公有领域）。
