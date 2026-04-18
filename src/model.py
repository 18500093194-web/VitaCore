import torch
import torch.nn as nn
import math

class EnergyTracker:
    """
    Tracks and enforces global energy budget (activation count) across the network.
    No penalty functions, only hard cutoffs. The network must compete for this pool.
    """
    def __init__(self, budget_ratio=1.0):
        self.budget_ratio = budget_ratio
        
    def set_budget(self, ratio):
        self.budget_ratio = max(0.01, min(ratio, 1.0))

class CompetitiveFFN(nn.Module):
    """
    A Feed-Forward Network that competes for a global energy budget.
    Only the Top-K strongest activations across the ENTIRE sequence survive.
    L0 Norm is strictly enforced and tracked.
    """
    def __init__(self, d_model, d_ff, tracker: EnergyTracker):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.tracker = tracker
        
    def forward(self, x):
        B, L, D = x.shape
        
        h = torch.relu(self.w1(x))
        
        total_neurons = L * self.w1.out_features
        budget = max(1, int(total_neurons * self.tracker.budget_ratio))
        
        if budget >= total_neurons:
            h_routed = h
            mask = torch.ones_like(h)
        else:
            h_flat = h.view(B, -1)
            
            kth_values, _ = torch.kthvalue(h_flat, total_neurons - budget + 1, dim=-1, keepdim=True)
            mask_flat = (h_flat >= kth_values).float()
            mask = mask_flat.view(B, L, -1)
            
            h_routed = h * mask
            
        out = self.w2(h_routed)
        
        return out, mask.sum(dim=-1) # L0 Norm per token

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, d_ff, tracker: EnergyTracker):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn = CompetitiveFFN(d_model, d_ff, tracker)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)
        
        ffn_out, ffn_energy = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x, ffn_energy

def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

class ToySparseTransformer(nn.Module):
    def __init__(self, vocab_size=100, d_model=64, nhead=2, d_ff=256, num_layers=2, seq_len=31):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.tracker = EnergyTracker(budget_ratio=1.0)
        
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, nhead, d_ff, self.tracker) 
            for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        seq_len = x.size(1)
        mask = generate_square_subsequent_mask(seq_len).to(x.device)
        
        x = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        
        energy_logs = []
        for layer in self.layers:
            x, energy = layer(x, mask=mask)
            energy_logs.append(energy)
            
        logits = self.fc_out(x)
        
        return logits, torch.stack(energy_logs, dim=1) # [B, layers, seq_len]
