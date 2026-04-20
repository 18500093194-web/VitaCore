# VitaCore: Active Memory Decision System

**VitaCore** (Latin *Vita* = Life, *Core* = Essence) is an open-source research project exploring the emergence of meta-cognitive compute allocation and active memory decisions in Large Language Models (LLMs) under hard energy constraints.

Unlike traditional Long-Context Memory or RAG systems that rely on external, hardcoded rules (e.g., cosine similarity or TF-IDF) to filter information, VitaCore posits that intelligence should act like a living organism—autonomously judging the value of information on-the-fly and making explicit retention decisions.

## 🌟 Key Contributions
1. **Zero-Shot Semantic Probing**: Demonstrated that pre-trained LLMs (e.g., Qwen2.5-0.5B) inherently possess an abstract dimension of "semantic value judgment" (up to 99.1% accuracy in deep layers).
2. **Active Meta-Cognition Wakeup**: By completely freezing the backbone and attaching a lightweight `MemoryDecisionHead`, we successfully awakened the implicit meta-cognitive signals into explicit scalar decisions ($v_t \in [0, 1]$) in just 4 epochs.
3. **Dynamic Capacity Memory via STE**: Introduced a Top-K hard eviction mechanism made differentiable via the Straight-Through Estimator (STE), allowing the model to learn zero-waste memory management.
4. **Stealth Needle Adversarial Validation**: Under an extreme 2% memory budget, VitaCore achieved an F1 score of 0.9615, completely crushing traditional TF-IDF (Recall=0.0000) and Loss-based strategies (Recall=40%) when confronted with high-entropy noise or common-word disguises.

## 📁 Repository Structure
- `src/`: Core implementation for extracting features, probing, and the VitaCore wakeup experiment on real pre-trained models (e.g., Qwen2.5-0.5B).
  - `qwen_semantic_probe.py`: Zero-shot cross-vocabulary semantic importance probing.
  - `qwen_wakeup_experiment.py`: Training the lightweight Meta-Cognition Decision Head.
  - `vitacore_rag_demo.py`: Integration of the awakened decision head with ChromaDB for active ingestion.
- `active_memory_exp/src/`: Proof-of-Concept (PoC) code on Toy Models, featuring the STE for Top-K hard memory eviction and Curriculum Learning scripts.
- `active_memory_exp/experiments/`: Comparison scripts for VitaCore vs traditional RAG gating strategies (Random, Loss-based, TF-IDF).
- `reports/`: Comprehensive academic papers (English & Chinese) and detailed experimental evolution logs.

## 🚀 Quick Start
### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/yourusername/VitaCore.git
cd VitaCore
pip install -r requirements.txt
```

### 2. Run the VitaCore RAG Demo
Witness the active memory ingestion gateway in action. The model will scan a stream of text, assign a $v_t$ value to each chunk, discard the noise, and selectively store the valuable clues into a local ChromaDB instance.
```bash
python3 src/vitacore_rag_demo.py
```

### 3. Run Baseline Comparisons
Simulate an extreme 2% capacity budget to compare VitaCore against Random, Loss-based, and TF-IDF gating strategies:
```bash
python3 active_memory_exp/experiments/vitacore_comparison.py
```
To run the brutal "Stealth Needle" adversarial test (where TF-IDF collapses):
```bash
python3 active_memory_exp/experiments/stealth_needle_comparison.py
```

## 📖 Academic Papers
- [English Paper: The Emergence of Meta-Cognitive Compute Allocation](reports/academic_paper_en.md)
- [中文论文：Transformer在能量硬约束下的元认知算力分配涌现](reports/academic_paper_zh.md)
- [Experimental Evolution Log](reports/meta_cognition_reflection.md)

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

