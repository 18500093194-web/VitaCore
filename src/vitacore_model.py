import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

class MemoryDecisionHead(nn.Module):
    """
    VitaCore 主动记忆决策头 (从 qwen_wakeup_experiment 中复用)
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
