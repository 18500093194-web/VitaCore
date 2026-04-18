import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import datetime
from scipy import stats
from dataset import get_dataloaders
from model import ToySparseTransformer
import json

def train_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in dataloader:
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.numel()
            
    return total_loss / len(dataloader), correct / total

def evaluate_and_extract_energy(model, dataloader):
    model.eval()
    energy_samples = {'HF_LE': [], 'LF_LE': [], 'HF_HE': [], 'LF_HE': []}
    
    with torch.no_grad():
        for x, y in dataloader:
            _, energy_logs = model(x)
            total_energy_per_token = energy_logs.sum(dim=1)
            
            for b in range(x.size(0)):
                for i in range(x.size(1)):
                    token_id = x[b, i].item()
                    if token_id == 90:
                        energy_samples['HF_LE'].append(total_energy_per_token[b, i].item())
                    elif token_id == 91:
                        energy_samples['LF_LE'].append(total_energy_per_token[b, i].item())
                    elif token_id == 92:
                        energy_samples['HF_HE'].append(total_energy_per_token[b, i].item())
                    elif token_id == 93:
                        energy_samples['LF_HE'].append(total_energy_per_token[b, i].item())
                        
    return energy_samples

def perform_statistical_tests(energy_samples):
    results = {}
    
    def get_mean_std(data):
        if len(data) == 0: return 0.0, 0.0
        return np.mean(data), np.std(data)
        
    for k, v in energy_samples.items():
        m, s = get_mean_std(v)
        results[k] = {'mean': m, 'std': s, 'n': len(v)}
            
    # T-Test: HF_LE vs HF_HE (Control Frequency, Test Entropy)
    if len(energy_samples['HF_LE']) > 1 and len(energy_samples['HF_HE']) > 1:
        t_stat, p_val = stats.ttest_ind(energy_samples['HF_LE'], energy_samples['HF_HE'], equal_var=False)
    else:
        t_stat, p_val = 0.0, 1.0
        
    results['tests'] = {
        'HF_Entropy_Effect': {'p_value': p_val, 't_stat': t_stat}
    }
    return results

def generate_evolutionary_report(history, report_path):
    report_content = f"""# Transformer 元认知能力演化断层扫描报告 (Evolutionary Tomography)

**实验时间**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**核心观测点**: 模型在不同 Epoch 下，对于预测难度（信息熵）的感知能力何时“萌芽”。

## 1. 演化轨迹数据 (Epoch-by-Epoch Snapshot)
| Epoch | Budget | Train Loss | Acc | HF_LE (低熵) 均值 | HF_HE (高熵) 均值 | p-value (高频组内熵效应) | 显著性判定 |
|---|---|---|---|---|---|---|---|
"""
    for epoch_data in history:
        res = epoch_data['stats']
        p_val = res['tests']['HF_Entropy_Effect']['p_value']
        significance = "⭐⭐ 极度显著" if p_val < 0.01 else ("⭐ 显著" if p_val < 0.05 else "未萌芽")
        
        report_content += f"| {epoch_data['epoch']} | {epoch_data['budget']:.2f} | {epoch_data['loss']:.4f} | {epoch_data['acc']:.4f} | "
        report_content += f"{res['HF_LE']['mean']:.1f} | {res['HF_HE']['mean']:.1f} | "
        report_content += f"{p_val:.2e} | {significance} |\n"
        
    report_content += """
## 2. 演化史深度解码
1. **混沌期 (早期 Epochs)**: 模型是否在盲目分配算力？高熵和低熵 Token 的能耗是否无明显差异？
2. **顿悟时刻 (The Eureka Moment)**: p-value 在哪个 Epoch 首次跨越 0.05 的显著性门槛？此时 Loss 处于什么状态？
3. **稳态确立 (后期 Epochs)**: 元认知能力（基于信息熵的算力路由）是否在后续训练中变得越来越强（p-value 持续缩小，均值差距拉大）？

*(详细数据参见表格，完整演化过程被精准捕捉。)*
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Evolutionary Report saved to {report_path}")

def run_evolutionary_tomography():
    print("Starting Evolutionary Tomography (Time-Series) Experiment...")
    vocab_size = 100
    model = ToySparseTransformer(vocab_size=vocab_size, seq_len=31)
    train_loader, test_loader = get_dataloaders(batch_size=64)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    epochs = 15
    target_budget = 0.20 # 20% hard budget
    
    evolution_history = []
    
    for epoch in range(epochs):
        # We drop budget to 20% to force competition
        current_budget = max(target_budget, 1.0 - 0.1 * epoch)
        model.tracker.set_budget(current_budget)
        
        loss, acc = train_epoch(model, train_loader, optimizer, criterion)
        print(f"Epoch {epoch+1}/{epochs} | Budget: {current_budget:.2f} | Loss: {loss:.4f} | Acc: {acc:.4f}")
        
        # --- 断层扫描：每 Epoch 强制切片评估一次 ---
        # 冻结在 20% 预算下进行评估，以保证评估标准统一
        model.tracker.set_budget(0.20)
        energy_samples = evaluate_and_extract_energy(model, test_loader)
        stats_results = perform_statistical_tests(energy_samples)
        
        evolution_history.append({
            'epoch': epoch + 1,
            'budget': current_budget,
            'loss': loss,
            'acc': acc,
            'stats': stats_results
        })
        
        p_val = stats_results['tests']['HF_Entropy_Effect']['p_value']
        print(f"  --> Snapshot [HF_LE: {stats_results['HF_LE']['mean']:.1f} | HF_HE: {stats_results['HF_HE']['mean']:.1f} | p-value: {p_val:.2e}]")
        
    generate_evolutionary_report(evolution_history, "reports/evolutionary_tomography_report.md")

if __name__ == "__main__":
    run_evolutionary_tomography()
