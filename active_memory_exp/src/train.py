import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dataset import get_dataloaders
from model import ToyActiveMemoryTransformer

def train_epoch(model, dataloader, optimizer, criterion_ce, lambda_cost):
    model.train()
    total_loss = 0
    total_ce_loss = 0
    total_mem_loss = 0
    correct = 0
    total_queries = 0
    
    for x, y in dataloader:
        optimizer.zero_grad()
        
        logits, v_t, hard_mask = model(x)
        
        valid_indices = (y > 0)
        
        if valid_indices.sum() > 0:
            loss_ce = criterion_ce(logits[valid_indices], y[valid_indices])
            loss_memory = lambda_cost * v_t.mean()
            
            loss = loss_ce + loss_memory
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_ce_loss += loss_ce.item()
            total_mem_loss += loss_memory.item()
            
            preds = logits[valid_indices].argmax(dim=-1)
            correct += (preds == y[valid_indices]).sum().item()
            total_queries += y[valid_indices].numel()
            
    return (total_loss / len(dataloader), 
            total_ce_loss / len(dataloader), 
            total_mem_loss / len(dataloader), 
            correct / total_queries)

def evaluate_vt_distribution(model, dataloader, name):
    model.eval()
    needle_vts = []
    noise_vts = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y in dataloader:
            logits, v_t, _ = model(x)
            v_t_sq = v_t.squeeze(-1)
            
            valid = (y > 0)
            if valid.sum() > 0:
                preds = logits[valid].argmax(dim=-1)
                correct += (preds == y[valid]).sum().item()
                total += y[valid].numel()
            
            for b in range(x.size(0)):
                # NEEDLE_START is 40
                needle_idx = (x[b] == 40).nonzero(as_tuple=True)[0]
                if len(needle_idx) > 0:
                    idx = needle_idx[0].item()
                    if idx + 1 < x.size(1):
                        # The password token is at idx + 1
                        needle_vts.append(v_t_sq[b, idx + 1].item())
                    
                    noise_mask = torch.ones(x.size(1), dtype=torch.bool)
                    noise_mask[idx] = False
                    if idx + 1 < x.size(1):
                        noise_mask[idx+1] = False
                    # query is at -2, padding/end is at -1
                    noise_mask[-2:] = False 
                    
                    noise_vts.extend(v_t_sq[b, noise_mask].tolist())
                    
    acc = correct / total if total > 0 else 0
    avg_needle_vt = np.mean(needle_vts) if needle_vts else 0
    avg_noise_vt = np.mean(noise_vts) if noise_vts else 0
    max_needle_vt = np.max(needle_vts) if needle_vts else 0
    max_noise_vt = np.max(noise_vts) if noise_vts else 0
    
    print(f"[{name}] Final Accuracy: {acc:.4f}")
    print(f"  -> Avg v_t | Password: {avg_needle_vt:.4f} | Noise: {avg_noise_vt:.4f}")
    print(f"  -> Max v_t | Password: {max_needle_vt:.4f} | Noise: {max_noise_vt:.4f}")
    return acc

def run_experiment():
    # --- CheckList Params ---
    lambda_cost = 0.001
    seq_len = 32
    lr = 1e-3
    capacity_k = 5 # 32 length, allow 5 tokens in Top-K memory
    # ------------------------
    
    print(f"Starting Toy Model Tuning: Lambda={lambda_cost}, SeqLen={seq_len}, LR={lr}, Top-K={capacity_k}")
    vocab_size = 50
    
    model = ToyActiveMemoryTransformer(vocab_size=vocab_size, d_model=64, capacity_k=capacity_k)
    
    train_loader, test_loader = get_dataloaders(seq_len=seq_len, batch_size=64)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    epochs = 20
    
    for epoch in range(epochs):
        loss, ce_loss, mem_loss, acc = train_epoch(model, train_loader, optimizer, criterion, lambda_cost)
        print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {loss:.4f} (CE: {ce_loss:.4f}, Penalty: {mem_loss:.4f}) | Acc: {acc:.4f}")
        
    print("\n--- v_t Distribution Probing ---")
    evaluate_vt_distribution(model, test_loader, f"Trained Length ({seq_len})")

if __name__ == "__main__":
    run_experiment()
