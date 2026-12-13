# Akkadian · 古亚述语机器翻译

**Old Assyrian transliteration → English**　｜　Kaggle Deep Past Initiative

训练集按整篇文档配对，测试时却常常只给一小段。怎样让模型从长篇译文里学会翻译短句？这里从句级对齐入手，提供可检查的样本、ByT5 训练脚本和公开方案调研。

[阅读方案调研](research/solution_survey.md)　·　[查看对齐逻辑](src/akkadian_mt/alignment.py)　·　[训练配置](configs/byt5_small_baseline.yaml)　·　[比赛页面](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)

## 先看数据怎样配对

| 情况 | 处理方式 | 输出标记 |
| --- | --- | --- |
| 转写拆成多段，段数和英文句数相同 | 按顺序配对，过滤过短的片段 | `line_to_sentence` |
| 只有一段，或两侧段数不同 | 默认保留整篇文档及译文 | `document_fallback` |

这是一种启发式方法。段数相等也可能错位，建议先抽查导出的样本，再决定是否在训练中启用 `use_sentence_alignment`。

## 跑通基线

### 1. 准备环境和比赛数据

[Conda 环境](environment.yml)包含 CUDA 12.4 依赖。下载前先配置 Kaggle CLI，并确认账号有比赛数据访问权限。在仓库根目录运行以下命令。

```bash
conda env create -f environment.yml
conda activate akkadian-kaggle
python scripts/download_data.py --competition deep-past-initiative-machine-translation
python scripts/prepare_competition_data.py
python scripts/eda_competition.py
```

### 2. 导出样本，检查分词

```bash
python scripts/build_sentence_aligned_data.py
python scripts/train_byt5_baseline.py --dry-run
```

第一条命令生成 `data/processed/train_sentence_aligned.csv`，并统计两类样本的数量。第二条命令从原始训练表重新读取数据，按配置完成对齐、划分和分词，写出 `run_summary.json`。首次运行需要获取 `google/byt5-small` 的分词器。

### 3. 启动训练

```bash
python scripts/train_byt5_baseline.py --config configs/byt5_small_baseline.yaml
```

[训练脚本](scripts/train_byt5_baseline.py)默认将结果写入 `models/byt5_small_baseline/`。要比较文档级与句级训练，可以关闭配置中的 `use_sentence_alignment`，并用 `--output-dir` 指定不同的输出目录。

## 继续阅读

- [调研笔记](research/solution_survey.md)整理了比赛数据、评测方式和不同的翻译方案。
- [公开 Notebook](research/kernels/)保留了调研时参考的社区实现，供对照阅读。
- [核心模块](src/akkadian_mt/)包含文本规范化、句级对齐、数据读写和评测工具。
