import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dataset_semantic_optimized import get_dataloaders
from model import ToyActiveMemoryTransformer

def compute_contrastive_loss(v_t, needle_indices, margin=0.5):
    """
    Computes L_aux = max(0, v_t_noise - v_t_key + margin)
    This forces the v_t scores of the 'key' tokens to be significantly higher 
    than the average background noise tokens.
    
    v_t: [batch_size, seq_len, 1]
    needle_indices: [batch_size, 2] -> The indices of the two-token key.
    """
    batch_size, seq_len, _ = v_t.shape
    v_t_sq = v_t.squeeze(-1)
    
    total_loss = 0.0
    for b in range(batch_size):
        idx_k1, idx_k2 = needle_indices[b][0], needle_indices[b][1]
        
        # Get scores for the semantic key
        v_key_mean = (v_t_sq[b, idx_k1] + v_t_sq[b, idx_k2]) / 2.0
        
        # Get scores for noise (everything except key, value, and query)
        noise_mask = torch.ones(seq_len, dtype=torch.bool, device=v_t.device)
        noise_mask[idx_k1] = False
        noise_mask[idx_k2] = False
        if idx_k2 + 1 < seq_len:
            noise_mask[idx_k2 + 1] = False # exclude value
        noise_mask[-3:] = False # exclude query at the end
        
        v_noise_mean = v_t_sq[b, noise_mask].mean()
        
        # Contrastive Loss per batch item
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
            
            # --- New: Contrastive Auxiliary Loss ---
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

def evaluate_semantic_vt_distribution(model, dataloader, name):
    model.eval()
    needle_key_vts = []
    needle_val_vts = []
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
                if idx_val < x.size(1):
                    needle_val_vts.append(v_t_sq[b, idx_val].item())
                
                noise_mask = torch.ones(x.size(1), dtype=torch.bool)
                noise_mask[idx_k1] = False
                noise_mask[idx_k2] = False
                if idx_val < x.size(1):
                    noise_mask[idx_val] = False
                noise_mask[-3:] = False
                
                noise_vts.extend(v_t_sq[b, noise_mask].tolist())
                    
    acc = correct / total if total > 0 else 0
    avg_nk_vt = np.mean(needle_key_vts) if needle_key_vts else 0
    avg_nv_vt = np.mean(needle_val_vts) if needle_val_vts else 0
    avg_noise_vt = np.mean(noise_vts) if noise_vts else 0
    
    print(f"[{name}] Final Accuracy: {acc:.4f}")
    print(f"  -> Avg v_t | Semantic Key (2 tokens): {avg_nk_vt:.4f} | Semantic Value: {avg_nv_vt:.4f} | Noise: {avg_noise_vt:.4f}")
    return acc

def run_experiment():
    # --- Optimized Tuning Strategy ---
    lambda_cost = 0.001
    lambda_aux = 1.0  # Turn on the contrastive loss
    margin = 0.5      # Force key score to be at least 0.5 higher than noise
    seq_len = 64
    lr = 1e-3
    capacity_k = 10   # Top-10 out of 64
    
    print(f"Starting Optimized Semantic Test (2-Token Key + Contrastive Loss)")
    print(f"Params: Lambda={lambda_cost}, L_aux_weight={lambda_aux}, Margin={margin}, SeqLen={seq_len}, Top-K={capacity_k}")
    vocab_size = 50
    
    model = ToyActiveMemoryTransformer(vocab_size=vocab_size, d_model=64, capacity_k=capacity_k)
    train_loader, test_loader = get_dataloaders(seq_len=seq_len, batch_size=64)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    epochs = 20
    
    for epoch in range(epochs):
        loss, ce_loss, mem_loss, aux_loss, acc = train_epoch(
            model, train_loader, optimizer, criterion, lambda_cost, lambda_aux, margin)
        print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {loss:.4f} (CE: {ce_loss:.4f}, Mem: {mem_loss:.4f}, Aux: {aux_loss:.4f}) | Acc: {acc:.4f}")
        
    print("\n--- Optimized Semantic v_t Probing ---")
    evaluate_semantic_vt_distribution(model, test_loader, f"Trained Length ({seq_len})")

if __name__ == "__main__":
    run_experiment()
