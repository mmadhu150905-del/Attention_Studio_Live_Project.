# 🧠 Attention Studio AI — Advanced Attention Master Lab

**Module 12: Advanced Attention**  
- **Topic 1:** Attention Deep Dive & Scaled Dot-Product (Query-Key-Value Intuition, Scaling Factor Math, Pure NumPy Implementation)
- **Topic 2:** Self- vs Cross-Attention & Modern Variants (MHA, GQA, MQA, Sliding Window, FlashAttention & KV Cache Scaling)  
**Port:** `http://localhost:8155`  
**Master Curriculum Notebook:** `23_Advanced_Attention_ScaledDotProduct_SelfCross_and_ModernVariants_Master_Project.ipynb`

---

## 🌟 Executive Overview & Production Context

The attention mechanism is the computational engine of modern artificial intelligence. While early sequence models (RNNs, LSTMs) compressed long histories into fixed-length bottleneck vectors, attention enables every token to dynamically query and aggregate context from any position in the input sequence.

However, moving from basic intuition to production mastery requires understanding the mathematical subtleties and hardware realities:
1. **The Scaling Factor ($\frac{1}{\sqrt{d_k}}$):** Why omitting this constant leads to catastrophic vanishing gradients during training.
2. **Self-Attention vs. Cross-Attention:** The exact structural differences between square all-to-all encoder matrices ($[T, T]$) and rectangular decoder cross-attention bridges ($[T_{tgt}, T_{src}]$).
3. **The Quadratic Wall ($O(N^2)$):** Why naive attention scales quadratically in compute and memory, and how modern innovations break this bottleneck.
4. **Grouped-Query Attention (GQA):** The architectural cornerstone of modern LLMs (**Llama 3, Mistral 7B, Gemma**) that slashes Key-Value (KV) cache memory by 75% to 87.5% with zero degradation in reasoning quality.
5. **FlashAttention & Online Softmax:** How hardware-aware tiling fuses operations into fast GPU SRAM, avoiding the slow materialization of the $N \times N$ attention matrix in GPU High-Bandwidth Memory (HBM).

**Attention Studio AI** provides an interactive, production-grade laboratory for exploring, testing, and benchmarking every aspect of modern attention.

---

## 🏗️ Project Architecture

```
Attention_Studio_Live_Project/
├── app.py                          # FastAPI application server (Port 8155)
├── demo_cli.py                     # Terminal interactive CLI demonstration
├── run.sh                          # Executable launcher script
├── requirements.txt                # Python dependencies
├── README.md                       # Comprehensive theoretical and operational guide
├── data/
│   └── sample_prompts.json         # Real-world linguistic and architectural presets
├── attention_engine/               # Core algorithmic modules (Pure NumPy)
│   ├── scaled_dot_product.py       # NumPy SDPA, variance analysis & stable softmax
│   ├── self_cross_engine.py        # Self vs. Cross attention simulator & token attribution
│   ├── modern_variants.py          # GQA, MQA, Sliding Window & Online Softmax (Flash)
│   ├── benchmark_engine.py         # Empirical latency and FLOPs benchmark
│   └── visualizer_helpers.py       # Heatmap matrix formatters
├── templates/
│   └── index.html                  # Desktop-first dark glassmorphism GUI
└── static/
    ├── css/
    │   └── style.css               # Modern dark styling, heatmaps, responsive layout
    └── js/
        └── main.js                 # Reactive client-side application controller
```

---

## 🚀 Quickstart & Usage

### 1. Launch Interactive Web Platform (Port 8155)
```bash
chmod +x run.sh demo_cli.py
./run.sh
```
Or directly with Python:
```bash
/home/hemanth/jupyterenv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8155 --reload
```
Navigate to: **`http://localhost:8155`**

### 2. Run Terminal Interactive CLI
```bash
/home/hemanth/jupyterenv/bin/python demo_cli.py
```

### 3. Open Master Curriculum Notebook
Open Jupyter Lab or Notebook:
```bash
jupyter notebook /home/hemanth/Machine_learning_B02/23_Advanced_Attention_ScaledDotProduct_SelfCross_and_ModernVariants_Master_Project.ipynb
```

---

## 🔬 Core Workspaces & Theoretical Foundations

### 1. Scaled Dot-Product Attention (SDPA)
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

- **Query-Key-Value Intuition:**
  - **Query ($Q$):** "What information is this token searching for?"
  - **Key ($K$):** "What information does this token offer?"
  - **Value ($V$):** "What is the actual semantic content to aggregate?"
  - **Dot Product ($Q \cdot K^T$):** Compatibility / relevance score between query and key.
- **The $1/\sqrt{d_k}$ Scaling Theorem:**
  - Let $q_i, k_i \sim \mathcal{N}(0, 1)$ be independent zero-mean unit-variance components of dimension $d_k$.
  - The expected dot product is $\mathbb{E}[q \cdot k] = 0$.
  - The variance is $\text{Var}(q \cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k$.
  - For large $d_k$ (e.g. 64, 128, 512), standard deviation is $\sqrt{d_k}$. Large magnitude logits push softmax into saturated regions where $\text{softmax}(z)_i \approx 1$ and all other positions $\approx 0$.
  - The derivative of softmax is $\frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j)$. When $p_i \to 1$, the gradient drops to **zero**!
  - Scaling by $\frac{1}{\sqrt{d_k}}$ preserves unit variance $\text{Var}\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1.0$, maintaining healthy gradient flow.

### 2. Self-Attention vs. Cross-Attention
| Architectural Dimension | Self-Attention | Cross-Attention |
| :--- | :--- | :--- |
| **Query Origin** | Same Sequence ($X$) | Target / Decoder Sequence ($Y$) |
| **Key & Value Origin** | Same Sequence ($X$) | Context / Encoder Sequence ($X$) |
| **Matrix Dimensions** | Square $[N_{src} \times N_{src}]$ | Rectangular $[N_{tgt} \times N_{src}]$ |
| **Masking** | Optional lower-triangular causal mask | Padding mask on encoder tokens |
| **Primary Purpose** | Contextualize within the same sentence | Condition generation on external context |
| **Exemplary Models** | BERT, GPT-4, Llama 3, ViT | T5, BART, Whisper, Stable Diffusion UNet |

### 3. Modern Attention Innovations (GQA, MQA, Sliding Window, Flash)
- **Multi-Query Attention (MQA, Shazeer 2019):** All query heads share exactly **1 Key head** and **1 Value head** ($H_{KV} = 1$). Yields an $H$-fold reduction in KV cache memory bandwidth, but can degrade quality on complex multi-turn reasoning.
- **Grouped-Query Attention (GQA, Ainslie et al. 2023):** Partitions $H_Q$ query heads into $G$ groups, where each group shares 1 KV head. Used in **Llama 3 (8B: 32 Q, 8 KV; 70B: 64 Q, 8 KV)**. Achieves 4x to 8x KV cache memory reduction with quality matching full Multi-Head Attention!
- **Sliding Window / Local Attention (Mistral 7B, Longformer):** Constrains each token to attend only to a local window of size $W$. Reduces FLOPs from $O(N^2)$ to $O(N \cdot W)$.
- **FlashAttention & Online Softmax (Tri Dao et al. 2022/2023):** Fuses scaled dot-product attention into GPU SRAM tiles using running maximums and normalizers, eliminating the need to read and write the intermediate $N \times N$ attention matrix to High-Bandwidth Memory (HBM).

---

## 📊 KV Cache VRAM Footprint Formula
$$\text{KV Cache Memory (Bytes)} = 2 \times \text{Layers} \times \text{Batch Size} \times \text{Context Length} \times H_{KV} \times d_{head} \times \text{Bytes per Parameter}$$

In a 32,768 context length generation with Batch Size 4:
- **Standard MHA (32 KV heads):** **34.36 GB** of GPU VRAM!
- **GQA 4:1 (8 KV heads):** **8.59 GB** of GPU VRAM (**25.77 GB Saved!**).
- **MQA (1 KV head):** **1.07 GB** of GPU VRAM.
