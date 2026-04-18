import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

def calculate_shannon_entropy(logits):
    """
    计算基于模型输出 logits 的香农信息熵
    H(X) = - sum(P(x) * log(P(x)))
    """
    probs = F.softmax(logits, dim=-1)
    # 使用 log2 以 bits 为单位
    log_probs = torch.log2(probs + 1e-10) 
    entropy = -torch.sum(probs * log_probs, dim=-1)
    return entropy

def extract_features_and_entropy(model_name="gpt2", text_samples=None):
    """
    加载预训练大语言模型，通过无梯度推理提取各层的 Hidden States，
    并计算下一词预测的真实信息熵。
    """
    print(f"Loading pre-trained model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    
    # 强制在 CPU 上运行推理（适配本地环境）
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    if text_samples is None:
        # 默认测试文本（包含不同复杂度的语境）
        text_samples = [
            "The quick brown fox jumps over the lazy dog.",
            "In a shocking turn of events, the king was assassinated by his own brother.",
            "1 + 1 = 2, 2 + 2 = 4, 4 + 4 = 8, 8 + 8 =",
            "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer",
            "The fundamental theorem of calculus links the concept of differentiating a function with the concept of integrating a function."
        ]

    all_hidden_states = [] # 存储每一层的 hidden states [num_layers, total_tokens, hidden_size]
    all_entropies = []     # 存储每个 token 的真实信息熵 [total_tokens]

    print("Extracting features and calculating entropy...")
    with torch.no_grad():
        for text in text_samples:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            outputs = model(**inputs)
            
            # outputs.hidden_states 是一个 tuple，长度为 num_layers + 1 (包含 embedding 层)
            # 形状: (batch_size=1, seq_len, hidden_size)
            hidden_states = outputs.hidden_states
            logits = outputs.logits # (batch_size=1, seq_len, vocab_size)
            
            # 计算香农信息熵
            # 对于序列中的每一个位置 t，logits[t] 是对 t+1 位置的预测分布
            entropy = calculate_shannon_entropy(logits[0]) # (seq_len)
            all_entropies.append(entropy.numpy())
            
            # 整理隐藏状态
            # 忽略 embedding 层 (索引 0)，提取第 1 层到最后一层
            seq_hidden_states = []
            for layer_idx in range(1, len(hidden_states)):
                # (seq_len, hidden_size)
                seq_hidden_states.append(hidden_states[layer_idx][0].numpy())
            
            all_hidden_states.append(seq_hidden_states)

    # 将多个句子的结果拼接 (Flatten tokens across all sequences)
    # all_entropies_flat: (total_tokens,)
    all_entropies_flat = np.concatenate(all_entropies, axis=0)
    
    # num_layers
    num_layers = len(all_hidden_states[0])
    
    # all_hidden_states_flat: list of arrays, length = num_layers, each array is (total_tokens, hidden_size)
    all_hidden_states_flat = []
    for l in range(num_layers):
        layer_features = np.concatenate([seq_hiddens[l] for seq_hiddens in all_hidden_states], axis=0)
        all_hidden_states_flat.append(layer_features)

    print(f"Extraction complete. Processed {len(all_entropies_flat)} tokens across {num_layers} layers.")
    return all_hidden_states_flat, all_entropies_flat

if __name__ == "__main__":
    hiddens, entropies = extract_features_and_entropy()
    print(f"Layer 1 hidden state shape: {hiddens[0].shape}")
    print(f"Entropy shape: {entropies.shape}")
