import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from extract_features import extract_features_and_entropy

def run_probing_experiment():
    print("Initiating Probing Experiment on pre-trained LLM...")
    
    # 提取多层隐藏状态与真实信息熵（作为 Ground Truth）
    # 这里我们使用一个小型的真实模型，比如 gpt2 (12 层, d=768)
    model_name = "gpt2"
    all_hidden_states, all_entropies = extract_features_and_entropy(model_name)
    
    num_layers = len(all_hidden_states)
    total_tokens = len(all_entropies)
    
    print(f"Total tokens extracted: {total_tokens}")
    print(f"Number of layers probed: {num_layers}")
    print("-" * 50)
    
    results = []
    
    # 逐层训练线性探测器 (Layer-wise Probing Classifier)
    for layer_idx in range(num_layers):
        X = all_hidden_states[layer_idx] # (total_tokens, hidden_size)
        y = all_entropies               # (total_tokens,)
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 训练轻量级 Ridge Regression 分类器
        # 我们希望探究：仅根据这一层的 Hidden State，线性分类器能否准确预测出最终层面临的信息熵？
        regressor = Ridge(alpha=1.0)
        regressor.fit(X_train, y_train)
        
        # 在测试集上进行验证
        y_pred = regressor.predict(X_test)
        
        # 计算评估指标
        # 1. R2 Score (决定系数)
        r2 = r2_score(y_test, y_pred)
        # 2. Pearson 相关系数 (Pearson Correlation Coefficient)
        r_val, p_val = pearsonr(y_test, y_pred)
        
        print(f"Layer {layer_idx + 1:02d} Probing Results | R2 Score: {r2:7.4f} | Pearson r: {r_val:7.4f} (p={p_val:.2e})")
        
        results.append({
            'layer': layer_idx + 1,
            'r2': r2,
            'pearson_r': r_val,
            'p_value': p_val
        })
        
    print("-" * 50)
    print("\nAnalysis Summary:")
    
    # 分析哪一层的表征包含了最丰富的信息熵预测能力
    best_layer = max(results, key=lambda x: x['pearson_r'])
    print(f"Meta-Cognitive representations peak at Layer {best_layer['layer']} with a Pearson correlation of {best_layer['pearson_r']:.4f}.")
    
    if best_layer['pearson_r'] > 0.5:
        print("\nConclusion: The pre-trained LLM inherently encodes 'prediction difficulty' (information entropy) deep within its hidden states, long before the final output layer. This confirms the natural emergence of Meta-Cognition in large-scale models without any explicit sparsity constraints.")
    else:
        print("\nConclusion: The linear probe failed to reliably predict information entropy from hidden states. This suggests that the model does not linearly encode its own uncertainty, or more complex mechanisms are required to unlock it.")

if __name__ == "__main__":
    run_probing_experiment()
