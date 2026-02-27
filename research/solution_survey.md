# Deep Past Initiative - Machine Translation 调研

更新时间：2026-02-27

## 1. 比赛关键信息

- 竞赛链接：https://www.kaggle.com/competitions/deep-past-initiative-machine-translation
- 截止时间：2026-03-23 23:59:00
- 当前 public leaderboard 头部已经到 `40.2`。
- 官方评测是 `BLEU` 与 `chrF++` 的几何平均。
- 提交方式是 `Notebook-only`，且 CPU / GPU notebook 单次运行都必须 `<= 9 小时`，提交环境要求 `Internet disabled`。
- 原始训练集是文档级对齐，测试集更接近句级/短片段翻译，这直接决定了“句级重建”会成为强 baseline。

## 2. 已观察到的数据结构

通过 `kaggle competitions files -c deep-past-initiative-machine-translation` 可见当前官方文件包括：

- `train.csv`
- `test.csv`
- `sample_submission.csv`
- `OA_Lexicon_eBL.csv`
- `Sentences_Oare_FirstWord_LinNum.csv`
- `eBL_Dictionary.csv`
- `published_texts.csv`
- `publications.csv`
- 以及若干 bibliographic / resource 文件

这说明比赛不仅给了平行语料，还给了词典、lexicon、出版文本和句子级辅助资源。这个信号很重要：高分方案不应只盯着 seq2seq 微调，词表约束、exact-match retrieval、术语修补都值得系统做。

## 3. Kaggle 公开方案现状

我已把多份高票 notebook 源码下载到 `research/kernels/`。核心路线非常集中。

### 3.1 主干模型

主流公开方案几乎都采用：

- `google/byt5-small`
- `ByT5` 衍生 finetuned checkpoint
- 少量 `mT5/T5` 风格思路，但主流依然是 `ByT5`

原因很直接：

- 输入是转写文本，不是标准自然语言。
- 存在大量缺损符号、下标数字、稀有专名、非规则拼写。
- 字节级模型对 OOV 和拼写噪声更鲁棒。

### 3.2 最常见的增益项

#### A. gap / 缺损符号规范化

几乎所有高票方案都会把：

- `...`
- `……`
- `xx`
- 独立 `x`
- 某些 `.3 .3 ...` 形式

统一映射为类似：

- `<gap>`
- `<big_gap>`

这是最稳定、最便宜、最不可省略的增益项之一。

#### B. 文档级 -> 句级重建 / 对齐扩充

公开 baseline 普遍会对 `train.csv` 做句级拆分：

- 源端按换行、line segment 切分
- 目标端按英文标点切分
- 条件满足时做 1:1 对齐
- 更进一步的版本会允许 monotone merge / 长度启发式对齐

这是因为训练集多为文档级，而测试集更短；如果直接拿整篇训练，模型会学到不匹配的长度分布。

#### C. checkpoint averaging / model ensemble

公开高分方案大量使用：

- 两个或三个 ByT5 checkpoint 的权重平均
- 或多个 submission 的输出层面 ensemble
- 权重常按 public LB / CV 表现加权

从公开 notebook 的描述看，`32+` 到 `35+` 之间，集成几乎已经是标配。

#### D. 保守后处理

公开方案里后处理不再是自由改写，而是“尽可能不改词，只修表面形式”：

- whitespace / punctuation 清洗
- 去除重复词
- 括号补全
- 专名大小写修正
- 利用 `OA_Lexicon_eBL.csv` 做保守专名替换
- 利用 train exact match 做 translation memory

有 notebook 尝试用 Gemma-3 做 post-edit，但 prompt 被刻意限制成“绝不改写，只允许最小编辑”。这恰恰说明自由生成式后处理很容易伤到 BLEU / chrF。

## 4. 公开 notebook 关键信息提炼

### `takamichitoda/dpc-starter-train`

- 用 `google/byt5-small`
- 做简易 sentence alignment
- 训练时把 `Akkadian -> English` 和 `English -> Akkadian` 双向数据拼接
- 指标直接按 `sqrt(BLEU * chrF)` 计算

启发：
- 双向训练值得保留为 ablation
- 但更重要的还是 alignment 质量和输入规范化

### `qifeihhh666/deeppast-byt5-sentencealign-baseline`

- 明确把 baseline 定位为 `ByT5 + Sentence-Level Reconstruction`
- 用 monotone alignment / merge 做更细句级配对

启发：
- 句级重建不是可选项，而是第一批实验必须做的主线

### `jiexusheng20bz/byt-ensemble`

- 直接做 ByT5 checkpoint averaging
- 生成时用 beam search

启发：
- 这个比赛上，权重平均比复杂花活更常见、更稳

### `hanifnoerrofiq/dpc-weight-averaging-clean-repetition`

- 继续走权重平均
- 输入清洗更 aggressive
- 输出后处理加入重复词压缩、非法字符删除、gap 相关规则

启发：
- 输出层“保守清洗”对指标确实有效

### `takamichitoda/dpc-infer-with-post-processing-by-llm`

- 三个 checkpoint 权重平均
- `num_beams=10`
- `length_penalty=1.08`
- 加入 `OA_Lexicon`、translation memory、极保守 LLM polish
- 历史版本从 `26.6 -> 28.9 -> 30.3 -> 32.6+`

启发：
- 真正有效的不是 LLM 本身，而是它被限制在一个极小编辑空间内
- 词典 / translation memory 是后续可继续深挖的强方向

### `baidalinadilzhan/lb-35-2-ensemble`

- 重点在推理工程优化
- 更快的预处理 / postprocess
- bucket batching
- mixed precision / BetterTransformer

启发：
- 如果要大规模做 test-time ensemble，多模型推理效率很重要

## 5. 和学术文献的对应关系

### PNAS 2023: Translating Akkadian to English using neural machine translation

- 说明 Akkadian -> English 已经被验证可以用 NMT 解决
- 但这类学术工作更偏“可行性证明”和通用建模，不完全针对 Kaggle 指标与噪声细节

### 2025: Evaluating transformer models for low-resource Akkadian translation

- 说明 transformer 家族在 Akkadian 低资源翻译上已有系统评估
- 对我们最有价值的是：这个题并不是“LLM prompt 一把梭”的问题，仍然是低资源 NMT + 数据工程主导

## 6. 我对当前解题空间的判断

### 第一梯队必须做的

- `ByT5` baseline
- 输入规范化：subscript、gap、空白、特殊符号
- 文档级到句级的对齐扩充
- 本地 CV，指标与 Kaggle 一致
- beam search / length penalty 搜索

### 第二梯队高性价比提分

- 多 checkpoint 平均
- 不同数据清洗策略训练出的模型做 ensemble
- train exact match retrieval
- `OA_Lexicon` 专名修正
- 输出最小编辑后处理

### 第三梯队可能拉开差距的方向

- 更强句对齐：动态规划 / monotone alignment / embedding-assisted alignment
- 检索增强翻译：从 train / published_texts 中检索相似 line 作为 side context
- 术语约束解码：对人名、地名、神名做 constrained replacement
- self-training / pseudo labeling
- 对 `published_texts.csv` 等辅助文件做弱监督构造

## 7. 不建议一开始就投入太多的方向

- 直接上超大 instruction LLM 做 end-to-end 翻译
- 激进 paraphrase 式后处理
- 复杂 agent / multi-step prompting
- 过早追求超大模型训练，而忽略 alignment 和规范化

这类方向很可能让英语更“顺”，但不一定更接近 reference，反而掉 BLEU / chrF。

## 8. 面向当前目录的执行建议

短期优先级：

1. 先网页端加入比赛，解锁下载。
2. 运行本地下载与准备脚本，生成 manifest 和 EDA。
3. 先做一个干净的 `ByT5-small + gap normalization + sentence alignment` baseline。
4. 再做两条并行实验线：
   - 更强对齐
   - checkpoint averaging + 后处理

## 9. 当前阻塞

唯一真实阻塞是：当前 Kaggle 账号尚未在网页端接受比赛规则，因此官方数据不能直接下载到本地。

一旦你加入比赛，我这里可以立刻继续：

- 下载全部数据
- 跑 EDA
- 补训练脚本
- 建立本地 CV
- 开始第一轮 baseline 训练

## 10. 参考来源

- 官方比赛页：https://www.kaggle.com/competitions/deep-past-initiative-machine-translation
- 比赛概览归档：https://archive.ph/2025.12.18-013536/https%3A/www.kaggle.com/competitions/deep-past-initiative-machine-translation
- PNAS Nexus 2023：https://pmc.ncbi.nlm.nih.gov/articles/PMC10153418/
- ACL Anthology 2025：https://aclanthology.org/2025.r2lm-1.5/
- Deep Past Initiative 关于中期榜单观察：https://www.linkedin.com/posts/deep-past-initiative_deep-past-challenge-translate-akkadian-activity-7422651457159692289-Z78E
