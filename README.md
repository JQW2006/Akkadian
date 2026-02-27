# Deep Past Initiative - Machine Translation

这个目录已经初始化成一个可复用的 Kaggle 竞赛工程，目标是做 Old Assyrian transliteration -> English 的机器翻译。

当前状态：
- 已确认 Kaggle 凭证存在，`kaggle` CLI 可用。
- 当前账号还没有正式加入比赛，因此官方数据下载会返回 `403 Forbidden`。
- 已拉取多份高票公开 notebook 源码到 `research/kernels/`，可直接本地分析。

建议工作流：
1. 先在浏览器里进入比赛并点击 `Join Competition` / 接受规则。
2. 然后运行下载脚本：

```bash
python scripts/download_data.py --competition deep-past-initiative-machine-translation
```

3. 下载完成后做准备：

```bash
python scripts/prepare_competition_data.py
python scripts/eda_competition.py
```

4. 之后再按需要补训练脚本、实验配置和推理集成。

目录说明：
- `src/akkadian_mt/`: 可复用核心模块
- `scripts/`: 命令行脚本
- `configs/`: baseline 配置草案
- `research/`: 调研材料、公开 notebook、方案总结
- `data/`: 原始数据、中间产物、处理后数据

核心发现见 [research/solution_survey.md](/staff/jiaqiwei/kaggle/Akkadian/research/solution_survey.md)。
