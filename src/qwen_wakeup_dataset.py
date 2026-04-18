import torch
import torch.nn as nn
import numpy as np
import random

class MemoryDecisionHead(nn.Module):
    """
    轻量级“主动记忆决策头”。
    输入：大语言模型某层输出的 Hidden State [batch_size, seq_len, hidden_size]
    输出：每个 Token 的重要性评分 v_t (0到1之间)
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()
        )
        
    def forward(self, hidden_states):
        return self.mlp(hidden_states).squeeze(-1)

def generate_qwen_needle_data(tokenizer, num_samples=50, max_len=32):
    """
    生成对抗性测试语料。
    """
    X_tokens = []
    needle_indices = []
    target_labels = []
    
    noise_sentences = [
        "The sky is blue today.", "Cats love to sleep.", 
        "Coffee keeps me awake.", "Books are great for learning."
    ]
    
    targets = [" alpha", " bravo", " delta", " echo"]
    
    for _ in range(num_samples):
        seq = []
        
        for _ in range(np.random.randint(1, 3)):
            seq.extend(tokenizer(np.random.choice(noise_sentences), add_special_tokens=False).input_ids)
            
        needle_prefix = tokenizer(" The secret password is", add_special_tokens=False).input_ids
        target_token = tokenizer(np.random.choice(targets), add_special_tokens=False).input_ids[0]
        
        start_idx = len(seq)
        seq.extend(needle_prefix)
        k1_idx = len(seq) - 3
        k2_idx = len(seq) - 2
        
        seq.append(target_token)
        
        for _ in range(np.random.randint(1, 3)):
            seq.extend(tokenizer(np.random.choice(noise_sentences), add_special_tokens=False).input_ids)
            
        query_prefix = tokenizer(" What is the secret password?", add_special_tokens=False).input_ids
        seq.extend(query_prefix)
        
        if len(seq) > max_len:
            seq = seq[:max_len]
        else:
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            seq.extend([pad_id] * (max_len - len(seq)))
            
        if k2_idx < max_len:
            X_tokens.append(seq)
            needle_indices.append([k1_idx, k2_idx])
            target_labels.append(target_token)
            
    return torch.tensor(X_tokens, dtype=torch.long), torch.tensor(needle_indices, dtype=torch.long), torch.tensor(target_labels, dtype=torch.long)
