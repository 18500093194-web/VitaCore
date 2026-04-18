import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import random

def generate_semantic_needle_data(tokenizer, keys, values, noise_sentences, num_samples=100, max_len=64):
    """
    生成语义 Needle 数据集。
    背景 (Noise): 随机的常识/维基句子
    关键线索 (Needle Key): 语义上提示"接下来很重要"的句子
    关键值 (Needle Value): 具体的值
    
    返回:
        X_tokens: 形状为 (num_samples, max_len) 的输入 ID 矩阵
        Y_labels: 形状为 (num_samples, max_len) 的标签矩阵，仅对 Key Token 标为 1，其余为 0
    """
    X_tokens = []
    Y_labels = []
    
    for _ in range(num_samples):
        seq = []
        labels = []
        
        # 1. 前置噪音
        for _ in range(random.randint(2, 5)):
            t = tokenizer(random.choice(noise_sentences), add_special_tokens=False).input_ids
            seq.extend(t)
            labels.extend([0] * len(t))
            
        # 2. 植入语义 Needle
        k_str = random.choice(keys)
        v_str = random.choice(values)
        
        k_t = tokenizer(" " + k_str, add_special_tokens=False).input_ids
        v_t = tokenizer(" " + v_str, add_special_tokens=False).input_ids
        
        seq.extend(k_t)
        labels.extend([1] * len(k_t)) # 只有关键陈述的 Token 标为 1
        seq.extend(v_t)
        labels.extend([0] * len(v_t)) # 值本身不标为 1
        
        # 3. 后置噪音
        for _ in range(random.randint(2, 5)):
            t = tokenizer(random.choice(noise_sentences), add_special_tokens=False).input_ids
            seq.extend(t)
            labels.extend([0] * len(t))
            
        # 4. 截断或填充
        if len(seq) > max_len:
            seq = seq[:max_len]
            labels = labels[:max_len]
        else:
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            seq.extend([pad_id] * (max_len - len(seq)))
            labels.extend([0] * (max_len - len(labels)))
            
        X_tokens.append(seq)
        Y_labels.append(labels)
        
    return torch.tensor(X_tokens, dtype=torch.long), torch.tensor(Y_labels, dtype=torch.long)

def extract_layer_features(model, input_ids):
    """
    执行前向推理，提取每一层的 Hidden States。
    返回: layer_features (list of tensors)
    """
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
        # outputs.hidden_states 包含 embedding 层和各 transformer 层
        return outputs.hidden_states[1:] # 忽略第 0 层 (embedding)，提取各网络层

def run_qwen_semantic_probe():
    model_id = "Qwen/Qwen2.5-0.5B"
    print(f"Loading {model_id} (Float32 for CPU compatibility)...")
    
    # 在 CPU 上，Qwen2.5-0.5B (4.6亿参数) 占用不到 2GB，完全可以流畅跑。
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
    model.eval()
    
    # ---------------- 实验设计：跨词汇的对抗性泛化测试 ----------------
    # 噪音库
    noise_sentences = [
        "The sky is clear and blue today.", "Water is essential for all living beings.",
        "Cats are known for their independence.", "Many people enjoy drinking coffee in the morning.",
        "The earth revolves around the sun.", "Reading books can expand your imagination.",
        "Mountains are tall and often covered in snow.", "Cars drive on the highway."
    ]
    
    # 训练集 Keys：探针将在这个集合上学习“什么是重要性”
    train_keys = [
        "The secret password is", 
        "The hidden code is", 
        "The classified pin is"
    ]
    
    # 测试集 Keys：完全不同的词汇！
    # 如果探针在这些词汇上依然能预测准确，说明模型捕捉到了“抽象的语义重要性”，而不是死记硬背了 "secret" 或 "password" 这几个词。
    test_keys = [
        "The ultimate answer is", 
        "The critical key is", 
        "The most important value is"
    ]
    
    values = ["alpha", "bravo", "charlie", "delta", "echo"]
    
    print("\nGenerating Train and Test Datasets...")
    X_train, Y_train = generate_semantic_needle_data(tokenizer, train_keys, values, noise_sentences, num_samples=150, max_len=64)
    X_test, Y_test = generate_semantic_needle_data(tokenizer, test_keys, values, noise_sentences, num_samples=50, max_len=64)
    
    print("Extracting Hidden States for Train Set...")
    train_hidden_states = extract_layer_features(model, X_train)
    print("Extracting Hidden States for Test Set...")
    test_hidden_states = extract_layer_features(model, X_test)
    
    num_layers = len(train_hidden_states)
    print(f"\nStarting Layer-wise Probing (Total Layers: {num_layers})...")
    print("-" * 50)
    
    for layer_idx in range(num_layers):
        # 展平所有 token
        # train_hidden_states[layer_idx]: [batch_size, seq_len, hidden_dim]
        X_train_layer = train_hidden_states[layer_idx].numpy().reshape(-1, model.config.hidden_size)
        y_train_flat = Y_train.numpy().reshape(-1)
        
        X_test_layer = test_hidden_states[layer_idx].numpy().reshape(-1, model.config.hidden_size)
        y_test_flat = Y_test.numpy().reshape(-1)
        
        # 为了防止噪音 Token 占绝对多数导致准确率虚高，我们在训练探针时使用 class_weight='balanced'
        probe = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        probe.fit(X_train_layer, y_train_flat)
        
        # 在完全未见过的 Test Keys 上进行预测
        y_pred = probe.predict(X_test_layer)
        
        # 计算 Balanced Accuracy 或单独查看 Key 召回率
        acc = accuracy_score(y_test_flat, y_pred)
        
        # 统计在测试集中，模型对真正的 Test Keys (Label=1) 的预测正确率 (Recall)
        # 这最能反映它是否认出了抽象的“重要性”
        key_indices = (y_test_flat == 1)
        if np.sum(key_indices) > 0:
            key_acc = accuracy_score(y_test_flat[key_indices], y_pred[key_indices])
        else:
            key_acc = 0.0
            
        # 统计对噪音的预测正确率
        noise_indices = (y_test_flat == 0)
        noise_acc = accuracy_score(y_test_flat[noise_indices], y_pred[noise_indices])
        
        print(f"Layer {layer_idx + 1:02d} | Overall Acc: {acc:.4f} | Key Acc (Zero-Shot): {key_acc:.4f} | Noise Acc: {noise_acc:.4f}")

    print("-" * 50)
    print("\nExperiment Concluded. If any layer achieves Key Acc > 0.70, it confirms that the 0.5B model has naturally internalized the abstract semantic concept of 'importance' across different vocabularies!")

if __name__ == "__main__":
    run_qwen_semantic_probe()
