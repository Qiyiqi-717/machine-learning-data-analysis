# MovieLens 电影推荐中的时间信号与长尾覆盖

本项目按全局时间切分 MovieLens 1M，预测下一观察窗口内哪些未评分电影会收到用户至少四星的评分。实验比较累计热门、近期热门、用户近邻、逻辑回归和限制热门电影数量的重排策略。

两段测试包含 1,236 名去重用户和 1,719 个用户窗。UserKNN 的 NDCG@20 为 0.18673。加入时间特征的逻辑回归为 0.18596，与去掉时间特征的差值未显示稳定增益。限制每个推荐列表最多 16 部热门电影后，长尾 Recall@20 从 0 升至 0.02774，NDCG@20 降至 0.17654。

## 复现

需要 Python 3.11 或以上版本。正式结果使用 Python 3.12.14 和 NumPy 2.3.5 生成。

```sh
python -m pip install -r requirements.txt
python run_experiment.py
```

首次运行会从 GroupLens 下载约 6 MB 的数据。也可在 [GroupLens 下载页](https://grouplens.org/datasets/movielens/1m/) 下载 `ml-1m.zip`，用 `python run_experiment.py --archive 路径` 指向该文件。脚本验证 ZIP 的 SHA-256，遇到数据版本变化会提示校验不符。原始数据归 GroupLens 管理，使用时请参阅 [数据许可](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)。

`results/metrics.json` 包含运行环境、散列、样本量、时间窗、各验证配置、模型系数、测试集指标和配对置信区间。如需对照二次运行，可加 `--output results/recheck.json`。下载哈希对应于 [TensorFlow Datasets 的公开校验记录](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/movie_lens.txt)。

## 实验设计

- 候选资格以每个时间窗开始前至少有一次评分的电影为准。用户此前评分过的电影全部屏蔽。
- 每个窗口用同一个全局时间截点。按评分时间分位点划出预热、五个训练窗、一个验证窗和两个测试窗。同秒评分成组保留。训练窗用截点前历史生成特征，窗内四星及以上评分构成正例。在历史候选集中按每个正例最多八个样本采负，排除窗口内的全部正例。
- 特征为累计热度、180 天半衰期热度、平滑好评率、用户近邻分数、影片类型偏好及近期类型偏好。用户近邻用正例余弦相似度和重叠收缩，取最多 40 个邻居。逻辑回归使用带 L2 正则的二元交叉熵。每个训练窗和预测窗的特征都只使用当时已知的评分。两种逻辑回归变体分别用验证窗的 NDCG@20 选 L2 系数。
- 热门组为各截点按历史评分次数排序的前 20% 可候选电影，同分按电影 ID 排序。重排从逻辑回归排序中依次选取最多 `c` 部热门电影。在验证集 NDCG@20 至少保留原模型 95% 的配置里，选择长尾 Recall@20 最高的 `c`。选定后用训练和验证样本重新拟合模型，冻结系数与重排规则。第二测试窗用当时已观测到的历史更新特征。
- 指标包括全候选的 Recall@20、NDCG@20、长尾正例召回、热门曝光占比、目录覆盖率与按用户历史长度分层的 NDCG。长尾召回只在存在长尾正例的用户窗口上平均。覆盖率使用推荐去重电影数除以符合候选资格的电影数。测试池化以用户窗口为单位，置信区间用 4,000 次按用户聚类的配对 bootstrap。

观察窗口内的喜欢记录来自自选评分行为。结果描述离线排序表现，适用对象为已有至少三条历史评分并有可排名正例的用户。采用的 MovieLens 版本适合课程开发与分析，结论限于该归档和设定。

## 参考资料

- Harper and Konstan, *The MovieLens Datasets: History and Context*. [DOI](https://doi.org/10.1145/2827872)
- Ji et al., *A Critical Study on Data Leakage in Recommender System Offline Evaluation*. [全文](https://arxiv.org/abs/2010.11060)
