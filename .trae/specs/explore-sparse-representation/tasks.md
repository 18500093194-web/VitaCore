# Tasks
- [ ] Task 1: 搭建真实的 LLM 推理与特征提取流水线 (Inference & Feature Extraction Pipeline)
  - [ ] SubTask 1.1: 编写 `src/extract_features.py`，使用 HuggingFace `transformers` 库加载一个微型的预训练模型（如 `gpt2`，约 124M 参数，非常适合本地 CPU 运行）。
  - [ ] SubTask 1.2: 使用一小段真实的自然语言数据集（如内置的样例句子或维基百科的几段文字）。
  - [ ] SubTask 1.3: 对输入句子执行前向传播（`output_hidden_states=True`），并记录模型在**每一层 (Layer)** 每一个 Token 上的隐藏状态张量 (Hidden States)。
- [ ] Task 2: 建立元认知 Ground Truth (Calculate Ground Truth Entropy)
  - [ ] SubTask 2.1: 提取模型最后一层输出的 `logits`。
  - [ ] SubTask 2.2: 对 `logits` 应用 Softmax 得到完整的词表概率分布 $P(x_{t+1}|x_{<t})$。
  - [ ] SubTask 2.3: 计算并保存每个 Token 处的真实香农信息熵 (Shannon Entropy) $H = -\sum p \log p$。
- [ ] Task 3: 训练与验证线性探测器 (Train & Evaluate Probing Classifiers)
  - [ ] SubTask 3.1: 编写 `src/probing_experiment.py`，使用 `scikit-learn` 的 `Ridge` 回归器作为线性探针。
  - [ ] SubTask 3.2: 对于模型的每一层（Layer 0 到 Layer 11），使用提取出的 Hidden States 作为输入 $X$，真实信息熵作为预测目标 $Y$，划分训练集和测试集进行拟合。
  - [ ] SubTask 3.3: 记录并在终端输出每一层探针在测试集上的皮尔逊相关系数（Pearson Correlation Coefficient, $r$）和决定系数（$R^2$ Score）。

# Task Dependencies
- [Task 2] depends on [Task 1]
- [Task 3] depends on [Task 2]
