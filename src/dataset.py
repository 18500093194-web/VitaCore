import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class ControlledEntropyDataset(Dataset):
    """
    Orthogonal Control Experiment Dataset.
    Variables:
    - Frequency: High (10%) vs Low (1%)
    - Entropy (Complexity): Low (Deterministic) vs High (Stochastic 1-of-10)
    - Constant: Dependency Distance is ALWAYS 5 tokens back.
    
    Pseudo-Tokens (Vocabulary size = 100):
    - T_HF_LE (High Freq, Low Entropy): ID 90
    - T_LF_LE (Low Freq, Low Entropy): ID 91
    - T_HF_HE (High Freq, High Entropy): ID 92
    - T_LF_HE (Low Freq, High Entropy): ID 93
    """
    def __init__(self, num_samples=10000, seq_len=32, vocab_size=100):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.data = []
        self.labels = []
        
        # Token IDs
        self.T_HF_LE = 90
        self.T_LF_LE = 91
        self.T_HF_HE = 92
        self.T_LF_HE = 93
        
        # Background vocab is 0-89
        self.bg_vocab = 90
        
        # Fixed Dependency Distance
        self.k_dist = 5
        
        self.generate_dataset()
        
    def generate_dataset(self):
        for _ in range(self.num_samples):
            # Generate background noise
            seq = np.random.randint(0, self.bg_vocab, size=self.seq_len)
            
            # Plant pseudo-tokens (avoiding the first k_dist positions)
            for i in range(self.k_dist, self.seq_len - 1):
                rand_val = np.random.rand()
                
                # High Frequency: 10%, Low Frequency: 1%
                if rand_val < 0.10:
                    token_type = self.T_HF_LE if np.random.rand() < 0.5 else self.T_HF_HE
                    seq[i] = token_type
                elif rand_val < 0.11:
                    token_type = self.T_LF_LE if np.random.rand() < 0.5 else self.T_LF_HE
                    seq[i] = token_type
                    
            # Generate labels based on STRICT rules
            label = np.zeros_like(seq)
            # Default label is shift left
            label[:-1] = seq[1:]
            
            # Apply Rules for the tokens IMMEDIATELY AFTER the pseudo-tokens
            for i in range(self.k_dist, self.seq_len - 1):
                context_token = seq[i - self.k_dist]
                
                if seq[i] == self.T_HF_LE or seq[i] == self.T_LF_LE:
                    # Low Entropy: Deterministic mapping (e.g., context_token % 10)
                    label[i] = context_token % 10
                elif seq[i] == self.T_HF_HE or seq[i] == self.T_LF_HE:
                    # High Entropy: 10 possible choices.
                    # We create a stochastic target by randomly picking from a valid set
                    base = (context_token % 10) * 10
                    # The true label in the dataset will be one of these 10,
                    # forcing the model to learn a flat probability distribution to minimize CrossEntropy
                    label[i] = base + np.random.randint(0, 10)
            
            self.data.append(torch.tensor(seq[:-1], dtype=torch.long))
            self.labels.append(torch.tensor(label[:-1], dtype=torch.long))
            
        self.data = torch.stack(self.data)
        self.labels = torch.stack(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloaders(batch_size=64):
    train_dataset = ControlledEntropyDataset(num_samples=8000)
    test_dataset = ControlledEntropyDataset(num_samples=2000)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader
