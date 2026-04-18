import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class NeedleInHaystackDataset(Dataset):
    """
    Curriculum Learning Dataset: "Needle in a Haystack"
    - Haystack (Noise): Random sequences that do not contribute to the final answer.
    - Needle (Signal): A crucial logic statement inserted at a random position.
      e.g., "The key is [X]." where [X] is a random target token.
    - Query: At the very end of the sequence, the model must predict [X].
    
    The model must learn to assign a high `v_t` score to the [X] token so it survives 
    the Top-K memory bottleneck, while letting the Haystack tokens die.
    """
    def __init__(self, num_samples=5000, seq_len=128, vocab_size=50):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.data = []
        self.labels = []
        
        # Special Tokens
        self.NEEDLE_START = 40
        self.QUERY = 41
        
        # Background vocab
        self.bg_vocab = 39
        
        self.generate_dataset()
        
    def generate_dataset(self):
        for _ in range(self.num_samples):
            # Fill with random haystack noise
            seq = np.random.randint(0, self.bg_vocab, size=self.seq_len)
            label = np.zeros_like(seq) # 0 means we don't care about predicting noise
            
            # The secret target token to memorize
            target_token = np.random.randint(0, self.bg_vocab)
            
            # Plant the needle somewhere in the first half of the sequence
            # Format: [NEEDLE_START, target_token]
            needle_pos = np.random.randint(0, self.seq_len // 2)
            seq[needle_pos] = self.NEEDLE_START
            seq[needle_pos + 1] = target_token
            
            # The query is at the very end
            seq[-2] = self.QUERY
            # The model must predict the target token right after the query
            label[-2] = target_token
            
            self.data.append(torch.tensor(seq[:-1], dtype=torch.long))
            self.labels.append(torch.tensor(label[:-1], dtype=torch.long))
            
        self.data = torch.stack(self.data)
        self.labels = torch.stack(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloaders(seq_len=128, batch_size=64):
    train_dataset = NeedleInHaystackDataset(num_samples=8000, seq_len=seq_len)
    test_dataset = NeedleInHaystackDataset(num_samples=1000, seq_len=seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader
