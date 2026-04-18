import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SemanticNeedleDataset(Dataset):
    """
    Adversarial Curriculum Learning Dataset: "Semantic Needle in a Haystack"
    - NO SINGLE TRIGGER TOKEN (Removed NEEDLE_START).
    - Haystack (Noise): Random sequences.
    - Needle (Semantic Signal): A 3-token "Key" followed by a 1-token "Value".
      e.g., [k1, k2, k3, v]. The combination of [k1, k2, k3] is the "semantic statement".
    - Query: At the very end, the model sees [k1, k2, k3, QUERY] and must predict [v].
    
    The model must learn that the 4-token sequence [k1, k2, k3, v] is "important"
    purely based on its structural repetition at the end, not a hardcoded signal.
    """
    def __init__(self, num_samples=5000, seq_len=64, vocab_size=50):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.data = []
        self.labels = []
        
        # Special Tokens
        self.QUERY = 41
        
        # Background vocab
        self.bg_vocab = 40
        
        self.generate_dataset()
        
    def generate_dataset(self):
        for _ in range(self.num_samples):
            # Fill with random haystack noise
            seq = np.random.randint(0, self.bg_vocab, size=self.seq_len)
            label = np.zeros_like(seq) # 0 means we don't care about predicting noise
            
            # The semantic key (3 tokens) and value (1 token)
            key = np.random.randint(0, self.bg_vocab, size=3)
            val = np.random.randint(0, self.bg_vocab)
            
            # Plant the semantic needle somewhere in the first half
            pos = np.random.randint(0, self.seq_len // 2 - 4)
            seq[pos:pos+3] = key
            seq[pos+3] = val
            
            # The query is at the very end
            seq[-4:-1] = key
            seq[-1] = self.QUERY
            
            # The model must predict the value token right after the query
            label[-1] = val
            
            self.data.append(torch.tensor(seq, dtype=torch.long))
            self.labels.append(torch.tensor(label, dtype=torch.long))
            
        self.data = torch.stack(self.data)
        self.labels = torch.stack(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # We need the full sequence to compute properly, we shift inside the training loop
        return self.data[idx][:-1], self.labels[idx][1:]

def get_dataloaders(seq_len=64, batch_size=64):
    train_dataset = SemanticNeedleDataset(num_samples=8000, seq_len=seq_len)
    test_dataset = SemanticNeedleDataset(num_samples=1000, seq_len=seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader
