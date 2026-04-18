import torch
import torch.nn as nn

class TopKSTE(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) for Top-K operation.
    Forward pass: Hard Top-K (returns binary mask: 1 for Top-K, 0 for others)
    Backward pass: Soft gradient flows through the continuous inputs as if no hard threshold occurred.
    """
    @staticmethod
    def forward(ctx, v_t, k):
        # v_t shape: [batch_size, seq_len]
        ctx.save_for_backward(v_t)
        
        batch_size, seq_len = v_t.shape
        # If sequence length is less than K, keep everything
        actual_k = min(k, seq_len)
        
        # Get the threshold (the K-th largest value)
        if actual_k < seq_len:
            # kthvalue returns the (seq_len - k + 1)-th smallest value, which is the k-th largest
            thresholds, _ = torch.kthvalue(v_t, seq_len - actual_k + 1, dim=1, keepdim=True)
            mask = (v_t >= thresholds).float()
        else:
            mask = torch.ones_like(v_t)
            
        return mask

    @staticmethod
    def backward(ctx, grad_output):
        v_t, = ctx.saved_tensors
        # Straight-Through Estimator: copy gradients from output directly to input
        # We can also multiply by derivative of sigmoid if v_t was passed before sigmoid, 
        # but here we assume v_t is already sigmoid(MLP(h))
        grad_v_t = grad_output.clone()
        
        return grad_v_t, None

class ActiveMemoryDecisionHead(nn.Module):
    def __init__(self, d_model, capacity_k):
        super().__init__()
        # Simple MLP to score importance: [d_model] -> [1]
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )
        self.capacity_k = capacity_k
        self.ste = TopKSTE.apply

    def forward(self, h):
        """
        h: Hidden states from Transformer layers, shape [batch_size, seq_len, d_model]
        Returns:
            v_t: Continuous importance scores [batch_size, seq_len, 1]
            hard_mask: Binary mask using STE [batch_size, seq_len, 1]
            memory_states: The masked hidden states ready to be stored
        """
        # Calculate continuous importance scores (0 to 1)
        # Shape: [batch_size, seq_len, 1]
        v_t = torch.sigmoid(self.mlp(h))
        
        # Squeeze to [batch_size, seq_len] for TopK operation
        v_t_sq = v_t.squeeze(-1)
        
        # Get hard binary mask using STE
        # Forward is discrete (1 or 0), Backward is continuous
        hard_mask = self.ste(v_t_sq, self.capacity_k).unsqueeze(-1)
        
        # In a real recurrent setting, we would push these into a fixed-size FIFO/LRU buffer.
        # For this PoC, we apply the mask to the entire sequence to simulate "what survived".
        # Note: We multiply by v_t * hard_mask so gradients flow cleanly into MLP.
        memory_states = h * (v_t * hard_mask)
        
        return v_t, hard_mask, memory_states

class ToyActiveMemoryTransformer(nn.Module):
    def __init__(self, vocab_size=50, d_model=64, nhead=2, num_layers=2, capacity_k=10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        # For simplicity in PoC, standard positional encoding (fixed max length)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 2048, d_model)) 
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # The new Active Memory Head
        self.memory_head = ActiveMemoryDecisionHead(d_model, capacity_k)
        
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x):
        seq_len = x.size(1)
        causal_mask = self.generate_square_subsequent_mask(seq_len).to(x.device)
        
        h = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        
        # Pass through standard transformer layers
        h = self.transformer(h, mask=causal_mask, is_causal=True)
        
        # Decision Time: What to keep in memory?
        # For this PoC, we apply the memory bottleneck right before the final prediction to force the model
        # to predict the target using ONLY the surviving memory states.
        v_t, hard_mask, memory_states = self.memory_head(h)
        
        # Final prediction based ONLY on the surviving memory states
        logits = self.fc_out(memory_states)
        
        return logits, v_t, hard_mask
