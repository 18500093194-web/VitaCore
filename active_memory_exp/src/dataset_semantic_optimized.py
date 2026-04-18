import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SimplifiedSemanticNeedleDataset(Dataset):
    """
    Simplified Adversarial Curriculum Dataset:
    - NO SINGLE TRIGGER TOKEN.
    - Needle (Semantic Signal): A 2-token "Key" followed by a 1-token "Value".
      e.g., [k1, k2, v].
    - Query: At the very end, [k1, k2, QUERY] -> predict [v].
    
    We return the `needle_key_indices` so the training loop can apply the 
    Contrastive Loss (L_aux) to directly guide the v_t scores.
    """
    def __init__(self, num_samples=5000, seq_len=64, vocab_size=50):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.data = []
        self.labels = []
        self.needle_indices = [] # Stores the exact position of the planted key [pos, pos+1]
        
        self.QUERY = 41
        self.bg_vocab = 40
        
        self.generate_dataset()
        
    def generate_dataset(self):
        for _ in range(self.num_samples):
            seq = np.random.randint(0, self.bg_vocab, size=self.seq_len)
            label = np.zeros_like(seq)
            
            # Simplified: 2-token Key
            key = np.random.randint(0, self.bg_vocab, size=2)
            val = np.random.randint(0, self.bg_vocab)
            
            # Plant needle in the first half
            pos = np.random.randint(0, self.seq_len // 2 - 3)
            seq[pos:pos+2] = key
            seq[pos+2] = val
            
            # Query at the end
            seq[-3:-1] = key
            seq[-1] = self.QUERY
            
            label[-1] = val
            
            self.data.append(torch.tensor(seq, dtype=torch.long))
            self.labels.append(torch.tensor(label, dtype=torch.long))
            # We record the position. Note: when shifted in training, 
            # pos will correspond to index `pos` in x.
            self.needle_indices.append(torch.tensor([pos, pos+1], dtype=torch.long))
            
        self.data = torch.stack(self.data)
        self.labels = torch.stack(self.labels)
        self.needle_indices = torch.stack(self.needle_indices)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # We return the shifted versions directly
        return self.data[idx][:-1], self.labels[idx][1:], self.needle_indices[idx]

def get_dataloaders(seq_len=64, batch_size=64):
    train_dataset = SimplifiedSemanticNeedleDataset(num_samples=8000, seq_len=seq_len)
    test_dataset = SimplifiedSemanticNeedleDataset(num_samples=1000, seq_len=seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader
