import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer
from qwen_wakeup_dataset import generate_qwen_needle_data, MemoryDecisionHead
import numpy as np

def compute_contrastive_loss(v_t, needle_indices, margin=0.5):
    """
    对比损失：强迫“密码”周围的 Token 获得比“噪音”更高的 $v_t$ 打分。
    """
    batch_size, seq_len = v_t.shape
    total_loss = 0.0
    
    for b in range(batch_size):
        idx_k1, idx_k2 = needle_indices[b][0], needle_indices[b][1]
        
        # Semantic Key score
        v_key_mean = (v_t[b, idx_k1] + v_t[b, idx_k2]) / 2.0
        
        # Noise score (everything else except the key and immediate surroundings)
        noise_mask = torch.ones(seq_len, dtype=torch.bool, device=v_t.device)
        noise_mask[idx_k1] = False
        noise_mask[idx_k2] = False
        if idx_k2 + 1 < seq_len:
            noise_mask[idx_k2 + 1] = False
        noise_mask[-5:] = False # Exclude the query at the end
        
        v_noise_mean = v_t[b, noise_mask].mean()
        
        loss = torch.relu(v_noise_mean - v_key_mean + margin)
        total_loss += loss
        
    return total_loss / batch_size

def run_wakeup_experiment():
    print("Starting Meta-Cognition Wakeup Experiment on Qwen2.5-0.5B...")
    
    model_id = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # 1. 冻结主干权重 (Freeze Backbone)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
    for param in model.parameters():
        param.requires_grad = False
    model.eval() # 始终保持 Eval 模式
    
    # 2. 外挂决策头 (Active Memory Decision Head)
    # 我们选择第 15 层的输出作为元认知特征的来源（基于之前 Probing 实验 99.10% 准确率的结论）
    target_layer = 15
    hidden_size = model.config.hidden_size
    decision_head = MemoryDecisionHead(hidden_size=hidden_size)
    decision_head.train()
    
    # 3. 生成数据与优化器
    X_train, needle_indices, target_labels = generate_qwen_needle_data(tokenizer, num_samples=50, max_len=48)
    
    optimizer = optim.Adam(decision_head.parameters(), lr=1e-3)
    
    epochs = 15
    lambda_cost = 0.01  # 容量惩罚
    lambda_aux = 1.0    # 对比损失权重
    margin = 0.5        # 强制分差
    
    print("\nTraining Memory Decision Head (Wakeup Phase)...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # 前向推理（主干无梯度）
        with torch.no_grad():
            outputs = model(X_train, output_hidden_states=True)
            # 提取第 15 层 (索引为 target_layer，因为 outputs.hidden_states[0] 是 embedding)
            h_15 = outputs.hidden_states[target_layer]
            
        # 决策头前向传播（有梯度）
        v_t = decision_head(h_15) # [batch_size, seq_len]
        
        # Meta-Loss 计算
        loss_memory = lambda_cost * v_t.mean()
        loss_aux = lambda_aux * compute_contrastive_loss(v_t, needle_indices, margin=margin)
        
        loss = loss_memory + loss_aux
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1:02d}/{epochs} | Total Loss: {loss.item():.4f} (Mem Penalty: {loss_memory.item():.4f}, Contrastive Aux: {loss_aux.item():.4f})")

    # 4. 验证“唤醒”结果
    print("\n--- Wakeup Results: Probing v_t Distribution ---")
    decision_head.eval()
    with torch.no_grad():
        outputs = model(X_train, output_hidden_states=True)
        h_15 = outputs.hidden_states[target_layer]
        v_t_eval = decision_head(h_15) # [batch_size, seq_len]
        
        key_vts = []
        noise_vts = []
        
        for b in range(X_train.size(0)):
            idx_k1, idx_k2 = needle_indices[b][0], needle_indices[b][1]
            key_vts.extend([v_t_eval[b, idx_k1].item(), v_t_eval[b, idx_k2].item()])
            
            noise_mask = torch.ones(X_train.size(1), dtype=torch.bool)
            noise_mask[idx_k1] = False
            noise_mask[idx_k2] = False
            if idx_k2 + 1 < X_train.size(1):
                noise_mask[idx_k2 + 1] = False
            noise_mask[-5:] = False
            
            noise_vts.extend(v_t_eval[b, noise_mask].tolist())
            
        print(f"-> Average Active Memory Score (v_t):")
        print(f"   Semantic Key Tokens: {np.mean(key_vts):.4f}")
        print(f"   Background Noise Tokens: {np.mean(noise_vts):.4f}")
        print("\nConclusion: If Key Score >> Noise Score, it proves that the pre-trained LLM's implicit meta-cognition has been successfully awakened into an active, explicit decision score (v_t) using just a lightweight head!")

if __name__ == "__main__":
    run_wakeup_experiment()
