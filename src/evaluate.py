import torch
import torch.nn as nn
from model import SparseTransformer

def generate_synthetic_data(batch_size, seq_len, vocab_size):
    # 与 train.py 中的数据生成函数保持一致
    return torch.randint(0, vocab_size, (batch_size, seq_len))

def evaluate_model(model_name, batch_size=256, seq_len=16, vocab_size=100):
    """
    对已训练的模型在合成数据上进行评估。
    主要测量两个指标：重构损失和激活稀疏度（神经元输出 > 0 的比例）。
    """
    model = SparseTransformer(vocab_size=vocab_size)
    model_path = f"checkpoints/{model_name}.pt"
    
    try:
        model.load_state_dict(torch.load(model_path))
    except FileNotFoundError:
        print(f"错误: 找不到 {model_path}，请先运行训练脚本。")
        return
        
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        # 生成验证数据
        x = generate_synthetic_data(batch_size, seq_len, vocab_size)
        y = x.clone()
        
        # 前向传播
        logits, all_hidden_acts = model(x)
        
        # 1. 重构损失
        recon_loss = criterion(logits.view(-1, vocab_size), y.view(-1)).item()
        
        # 2. 计算激活率（用于衡量稀疏度）
        # 我们将激活率定义为 FFN 输出层中神经元输出值大于 0 的百分比
        total_neurons = 0
        active_neurons = 0
        
        for acts in all_hidden_acts:
            active_neurons += (acts > 0).float().sum().item()
            total_neurons += acts.numel()
            
        activation_rate = active_neurons / total_neurons if total_neurons > 0 else 0
        sparsity_rate = 1.0 - activation_rate
        
        print(f"========== {model_name} 的评估结果 ==========")
        print(f"  重构损失 (Recon Loss) : {recon_loss:.4f}")
        print(f"  激活率 (Neurons > 0)  : {activation_rate * 100:.2f}%")
        print(f"  稀疏度 (Sparsity)     : {sparsity_rate * 100:.2f}%")
        print("-" * 48 + "\n")

if __name__ == "__main__":
    print("开始评估模型，对比“标准稠密表示”与“稀疏表示”的效果...\n")
    
    # 评估 Task 1 中的基线模型
    evaluate_model("baseline_model")
    
    # 评估 Task 2 中的稀疏模型
    evaluate_model("sparse_model")
