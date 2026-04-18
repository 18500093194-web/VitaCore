# 探寻真实大语言模型中的元认知表征 (Probing Meta-Cognition in Real LLMs) Spec

## Why
在 Toy Model 上的能量受限退火实验确凿地证明了：物理约束能够逼迫出 Transformer 评估“预测不确定性（信息熵）”的元认知能力。但这引出了下一个更重大的问题：
**这种元认知能力，是否已经天然地存在于目前千亿参数的开源大模型（如 LLaMA, Mistral, Qwen）中？**

真实大模型并未受到硬性能量约束的显式训练，但它们可能在海量数据和海量参数的长期优化中，隐式地将“对未来的不确定性”编码到了自身的深层隐藏状态（Hidden States）中。如果我们能证明这一点，这意味着智能的萌芽不是我们“教”的，而是我们“发现”的。

此外，由于真实大模型权重极其庞大，在本地设备（或有限算力下）重训一个“能量受限版本”或训练复杂的“自适应早退（Early Exit）控制器”都是不切实际的。
**Probing（线性探测器）** 完美解决了这个硬件困境：冻结预训练模型的全部权重，只提取其前向传播产生的中间状态，训练一个极其轻量级的单层分类器去预测目标。这完全可以在本地或单张消费级 GPU 上完成。

## What Changes
- **范式跃迁：从“训练约束”到“观测探针”**：不再从头训练模型，而是加载一个真实的开源预训练模型（为了本地测试，可以先使用 `gpt2` 或 `Qwen2.5-0.5B`）。
- **定义 Ground Truth：Token级信息熵**：给定一段真实语料（如 WikiText），通过模型最后一层的输出概率分布 $P(x_{t+1}|x_{<t})$，计算下一个 Token 预测的真实香农信息熵（Shannon Entropy）。
- **训练 Probing Classifier**：在模型的每一层（如 Layer 1 到 Layer 12）的输出残差流（Hidden State $h_t^l$）上，挂载一个简单的线性回归器（Linear Regressor）。它的任务是：仅根据第 $l$ 层在第 $t$ 个位置的隐藏状态，预测最终输出层在第 $t$ 个位置将要产生的信息熵大小。

## Impact
- Affected specs: 实验从“合成数据集上的约束演化”升级为“真实预训练模型上的表征探测 (Representation Probing)”。
- Affected code: 新增 `src/probing_experiment.py` (加载 HuggingFace 模型、提取隐藏状态、计算熵与训练探针)。

## ADDED Requirements
### Requirement: 预训练模型的前向特征提取
脚本必须能够加载真实的预训练语言模型，并在前向传播时保留每一层（Layer）输出的隐藏状态（Hidden States）。

### Requirement: 真实语料下的熵计算
在真实语料上进行无梯度的推理（Inference），收集模型在每一个 Token 处的完整词表 Logits，并计算出归一化后的概率分布，进而求得严格的信息熵 $H(X) = - \sum P(x) \log P(x)$，作为探测器训练的 Ground Truth 标签。

### Requirement: 逐层的线性探测器训练
冻结大模型的全部参数。对于每一层，训练一个独立的线性回归模型（例如使用 Scikit-Learn 的 Ridge Regression 或简单的 PyTorch Linear 层），输入是该层的 Hidden State，目标是上述计算出的信息熵。

#### Scenario: 揭开 LLM 元认知的面纱
- **WHEN** 我们在不同层（如第 2、6、12 层）训练的 Probing Classifier 在未见过的测试集上进行预测时
- **THEN** 如果我们发现，甚至在模型较浅的层（如第 6 层），简单的线性探针就能以极高的皮尔逊相关系数（Pearson Correlation, $r > 0.7$）准确预测出最终层（第 12 层）面临的信息熵大小，这就无可辩驳地证明了：**大模型内部天然存在对“预测难度”的隐式表征。它早就“知道”这句话有多难，只是我们一直没有设计控制器去“解锁”并利用这个信号来节省算力。**
