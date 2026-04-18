import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dataset_semantic_optimized import SimplifiedSemanticNeedleDataset
from torch.utils.data import DataLoader
from model import ToyActiveMemoryTransformer

def get_fast_dataloaders(seq_len=64, batch_size=64, num_samples=2000):
    """
    Fast dataloaders for quick iterations.
    """
    train_dataset = SimplifiedSemanticNeedleDataset(num_samples=num_samples, seq_len=seq_len)
    test_dataset = SimplifiedSemanticNeedleDataset(num_samples=500, seq_len=seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def compute_contrastive_loss(v_t, needle_indices, margin=0.5):
    batch_size, seq_len, _ = v_t.shape
    v_t_sq = v_t.squeeze(-1)
    
    total_loss = 0.0
    for b in range(batch_size):
        idx_k1, idx_k2 = needle_indices[b][0], needle_indices[b][1]
        
        v_key_mean = (v_t_sq[b, idx_k1] + v_t_sq[b, idx_k2]) / 2.0
        
        noise_mask = torch.ones(seq_len, dtype=torch.bool, device=v_t.device)
        noise_mask[idx_k1] = False
        noise_mask[idx_k2] = False
        if idx_k2 + 1 < seq_len:
            noise_mask[idx_k2 + 1] = False 
        noise_mask[-3:] = False 
        
        v_noise_mean = v_t_sq[b, noise_mask].mean()
        
        loss = torch.relu(v_noise_mean - v_key_mean + margin)
        total_loss += loss
        
    return total_loss / batch_size

def train_epoch(model, dataloader, optimizer, criterion_ce, lambda_cost, lambda_aux, margin):
    model.train()
    total_loss = 0
    total_ce_loss = 0
    total_mem_loss = 0
    total_aux_loss = 0
    correct = 0
    total_queries = 0
    
    for x, y, needle_indices in dataloader:
        optimizer.zero_grad()
        
        logits, v_t, hard_mask = model(x)
        valid_indices = (y > 0)
        
        if valid_indices.sum() > 0:
            loss_ce = criterion_ce(logits[valid_indices], y[valid_indices])
            loss_memory = lambda_cost * v_t.mean()
            loss_aux = lambda_aux * compute_contrastive_loss(v_t, needle_indices, margin)
            
            loss = loss_ce + loss_memory + loss_aux
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_ce_loss += loss_ce.item()
            total_mem_loss += loss_memory.item()
            total_aux_loss += loss_aux.item()
            
            preds = logits[valid_indices].argmax(dim=-1)
            correct += (preds == y[valid_indices]).sum().item()
            total_queries += y[valid_indices].numel()
            
    return (total_loss / len(dataloader), 
            total_ce_loss / len(dataloader), 
            total_mem_loss / len(dataloader), 
            total_aux_loss / len(dataloader),
            correct / total_queries)

def evaluate_semantic_vt_distribution(model, dataloader):
    model.eval()
    needle_key_vts = []
    noise_vts = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        for x, y, needle_indices in dataloader:
            logits, v_t, _ = model(x)
            v_t_sq = v_t.squeeze(-1)
            
            valid = (y > 0)
            if valid.sum() > 0:
                preds = logits[valid].argmax(dim=-1)
                correct += (preds == y[valid]).sum().item()
                total += y[valid].numel()
            
            for b in range(x.size(0)):
                idx_k1, idx_k2 = needle_indices[b][0], needle_indices[b][1]
                idx_val = idx_k2 + 1
                
                needle_key_vts.extend([v_t_sq[b, idx_k1].item(), v_t_sq[b, idx_k2].item()])
                
                noise_mask = torch.ones(x.size(1), dtype=torch.bool)
                noise_mask[idx_k1] = False
                noise_mask[idx_k2] = False
                if idx_val < x.size(1):
                    noise_mask[idx_val] = False
                noise_mask[-3:] = False
                
                noise_vts.extend(v_t_sq[b, noise_mask].tolist())
                    
    acc = correct / total if total > 0 else 0
    avg_nk_vt = np.mean(needle_key_vts) if needle_key_vts else 0
    avg_noise_vt = np.mean(noise_vts) if noise_vts else 0
    
    return acc, avg_nk_vt, avg_noise_vt

def run_fast_iteration():
    lambda_cost = 0.001
    lambda_aux = 1.0
    margin = 0.5
    seq_len = 64
    capacity_k = 10
    lr = 1e-3
    vocab_size = 50
    epochs = 20
    
    train_loader, test_loader = get_fast_dataloaders(seq_len=seq_len, batch_size=64, num_samples=2000)
    criterion = nn.CrossEntropyLoss()
    
    # Iteration configs
    configs = [
        {"layers": 4, "d_model": 128},
        {"layers": 6, "d_model": 128},
        {"layers": 8, "d_model": 128}
    ]
    
    for config in configs:
        num_layers = config["layers"]
        d_model = config["d_model"]
        
        print(f"\n=======================================================")
        print(f"Testing Scale: {num_layers} Layers, d_model={d_model}")
        print(f"=======================================================")
        
        model = ToyActiveMemoryTransformer(vocab_size=vocab_size, d_model=d_model, nhead=4, num_layers=num_layers, capacity_k=capacity_k)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        for epoch in range(epochs):
            loss, ce_loss, mem_loss, aux_loss, acc = train_epoch(
                model, train_loader, optimizer, criterion, lambda_cost, lambda_aux, margin)
            
            # Fast fail check: If we are halfway and loss isn't dropping much, print it but keep going
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1:02d}/{epochs} | Loss: {loss:.4f} (CE: {ce_loss:.4f}, Aux: {aux_loss:.4f}) | Acc: {acc:.4f}")
                
        # Evaluate
        final_acc, avg_key_vt, avg_noise_vt = evaluate_semantic_vt_distribution(model, test_loader)
        print(f"-> Result for {num_layers}L: Acc={final_acc:.4f} | Key v_t={avg_key_vt:.4f} | Noise v_t={avg_noise_vt:.4f}")
        
        # Stopping condition
        if avg_key_vt > (avg_noise_vt + 0.3):
            print(f"\n[SUCCESS] Model successfully differentiated Key from Noise at {num_layers} layers!")
            break
        elif final_acc < 0.1 and avg_key_vt > 0.95 and avg_noise_vt > 0.95:
            print(f"\n[FAILED] Model collapsed to 'keep everything' (v_t=1.0) at {num_layers} layers.")
            print(f"Scaling up to next level...")
        else:
            print(f"\n[UNCLEAR] Model struggling but not fully collapsed. Scaling up to see if it helps...")

if __name__ == "__main__":
    run_fast_iteration()
