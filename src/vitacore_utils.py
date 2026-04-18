import torch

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
