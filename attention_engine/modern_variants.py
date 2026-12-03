"""
Modern Attention Variants & Innovations Engine
Module 12: Advanced Attention - Part 2
Implements: Multi-Head (MHA), Multi-Query (MQA), Grouped-Query (GQA),
Sliding Window Attention, and Online Softmax (FlashAttention intuition).
Author: Machine Learning B02 Production Series
"""

import math
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from attention_engine.scaled_dot_product import stable_softmax


class ModernAttentionVariantsEngine:
    """
    Simulates modern attention variants powering state-of-the-art LLMs (Llama 3, Mistral, Gemma).
    Provides exact mathematical implementations in NumPy and KV cache memory calculators.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def run_grouped_query_attention_numpy(
        self,
        X: np.ndarray,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        d_model: int = 64
    ) -> Dict[str, Any]:
        """
        Executes Grouped-Query Attention (GQA) in pure NumPy.
        - MHA: num_q_heads == num_kv_heads
        - MQA: num_kv_heads == 1
        - GQA: 1 < num_kv_heads < num_q_heads (e.g., 8 Q heads sharing 2 KV heads)
        """
        assert d_model % num_q_heads == 0, "d_model must be divisible by num_q_heads"
        assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"

        d_head = d_model // num_q_heads
        group_size = num_q_heads // num_kv_heads  # Query heads per KV head
        seq_len = X.shape[0]

        # Projection weights
        W_Q = self.rng.randn(d_model, num_q_heads * d_head) / math.sqrt(d_model)
        W_K = self.rng.randn(d_model, num_kv_heads * d_head) / math.sqrt(d_model)
        W_V = self.rng.randn(d_model, num_kv_heads * d_head) / math.sqrt(d_model)
        W_O = self.rng.randn(num_q_heads * d_head, d_model) / math.sqrt(d_model)

        # 1. Linear projections
        # Q: [seq_len, num_q_heads, d_head]
        Q = np.matmul(X, W_Q).reshape(seq_len, num_q_heads, d_head).swapaxes(0, 1)
        # K, V: [num_kv_heads, seq_len, d_head]
        K = np.matmul(X, W_K).reshape(seq_len, num_kv_heads, d_head).swapaxes(0, 1)
        V = np.matmul(X, W_V).reshape(seq_len, num_kv_heads, d_head).swapaxes(0, 1)

        # 2. Key-Value Head Expansion / Broadcasting
        # Repeat each KV head group_size times to match Q heads
        K_expanded = np.repeat(K, repeats=group_size, axis=0)  # [num_q_heads, seq_len, d_head]
        V_expanded = np.repeat(V, repeats=group_size, axis=0)  # [num_q_heads, seq_len, d_head]

        # 3. Scaled dot-product across all heads
        scale = 1.0 / math.sqrt(d_head)
        scores = np.matmul(Q, K_expanded.swapaxes(-1, -2)) * scale  # [num_q_heads, seq_len, seq_len]
        attention_probs = stable_softmax(scores, axis=-1)

        # 4. Multiply with Values
        head_outputs = np.matmul(attention_probs, V_expanded)  # [num_q_heads, seq_len, d_head]

        # 5. Concatenate heads and project output
        # Reshape to [seq_len, num_q_heads * d_head]
        concatenated = head_outputs.swapaxes(0, 1).reshape(seq_len, num_q_heads * d_head)
        output = np.matmul(concatenated, W_O)

        return {
            "variant_name": "Grouped-Query Attention (GQA)" if (1 < num_kv_heads < num_q_heads) else (
                "Multi-Query Attention (MQA)" if num_kv_heads == 1 else "Multi-Head Attention (MHA)"
            ),
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "group_size": group_size,
            "d_model": d_model,
            "d_head": d_head,
            "seq_len": seq_len,
            "q_shape": list(Q.shape),
            "kv_shape": list(K.shape),
            "kv_expanded_shape": list(K_expanded.shape),
            "attention_probs_shape": list(attention_probs.shape),
            "output_shape": list(output.shape),
            "kv_cache_compression_ratio": round(num_q_heads / num_kv_heads, 2),
            "head_0_attention_matrix": attention_probs[0].tolist(),
            "head_grouping_map": [
                {
                    "kv_head_id": g,
                    "associated_query_heads": list(range(g * group_size, (g + 1) * group_size))
                }
                for g in range(num_kv_heads)
            ]
        }

    def run_sliding_window_attention_numpy(
        self,
        X: np.ndarray,
        window_size: int = 3,
        d_model: int = 32
    ) -> Dict[str, Any]:
        """
        Executes Local / Sliding Window Attention (Mistral 7B, Longformer).
        Each token only attends to tokens within a local window [i - window_size, i].
        Reduces complexity from O(N^2) to O(N * W).
        """
        seq_len = X.shape[0]
        W_Q = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        W_K = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        W_V = self.rng.randn(d_model, d_model) / math.sqrt(d_model)

        Q = np.matmul(X, W_Q)
        K = np.matmul(X, W_K)
        V = np.matmul(X, W_V)

        # Raw scores
        scale = 1.0 / math.sqrt(d_model)
        scores = np.matmul(Q, K.T) * scale

        # Construct sliding window causal mask
        # Token i can only attend to j where: 0 <= i - j <= window_size
        mask = np.full((seq_len, seq_len), -1e9, dtype=np.float32)
        for i in range(seq_len):
            start = max(0, i - window_size)
            end = i + 1  # Causal: up to current position
            mask[i, start:end] = 0.0

        masked_scores = scores + mask
        attn_weights = stable_softmax(masked_scores, axis=-1)
        output = np.matmul(attn_weights, V)

        active_connections = int(np.sum(mask == 0.0))
        total_connections = seq_len * seq_len
        sparsity_percentage = round((1.0 - (active_connections / total_connections)) * 100.0, 2)

        return {
            "variant_name": "Sliding Window / Local Attention",
            "seq_len": seq_len,
            "window_size": window_size,
            "sparsity_percentage": sparsity_percentage,
            "active_connections": active_connections,
            "total_possible_connections": total_connections,
            "attention_matrix": attn_weights.tolist(),
            "mask_pattern": (mask == 0.0).astype(int).tolist(),
            "theoretical_complexity": f"O(N * W) = O({seq_len} * {window_size}) = {seq_len * window_size} ops instead of O(N^2) = {seq_len * seq_len} ops"
        }

    def simulate_online_softmax_flash(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        block_size: int = 4
    ) -> Dict[str, Any]:
        """
        Step-by-step simulation of the Online Softmax algorithm (Milakov & Gimelshein / Dao et al. FlashAttention).
        Computes attention block-by-block without ever materializing the full [N, N] attention matrix in memory!
        """
        seq_len, d = Q.shape
        scale = 1.0 / math.sqrt(d)
        num_blocks = math.ceil(seq_len / block_size)

        # Standard attention baseline
        standard_scores = np.matmul(Q, K.T) * scale
        standard_weights = stable_softmax(standard_scores, axis=-1)
        standard_output = np.matmul(standard_weights, V)

        # Online Softmax simulation
        # Running max m_i and running normalizer l_i for each query row
        m = np.full((seq_len, 1), -np.inf, dtype=np.float32)
        l = np.zeros((seq_len, 1), dtype=np.float32)
        O = np.zeros((seq_len, d), dtype=np.float32)

        block_history = []

        for b in range(num_blocks):
            k_start = b * block_size
            k_end = min((b + 1) * block_size, seq_len)
            K_block = K[k_start:k_end]  # [B_kv, d]
            V_block = V[k_start:k_end]  # [B_kv, d]

            # Compute block scores: [seq_len, B_kv]
            S_block = np.matmul(Q, K_block.T) * scale

            # Update running max
            m_prev = m.copy()
            m_block = np.max(S_block, axis=-1, keepdims=True)
            m_new = np.maximum(m_prev, m_block)

            # Online correction factors
            alpha = np.exp(m_prev - m_new)
            P_block = np.exp(S_block - m_new)
            l_block = np.sum(P_block, axis=-1, keepdims=True)
            l_new = alpha * l + l_block

            # Update accumulator: O_new = diag(alpha) * O_prev + P_block @ V_block
            O = alpha * O + np.matmul(P_block, V_block)

            m = m_new
            l = l_new

            block_history.append({
                "block_idx": b,
                "key_range": f"[{k_start}:{k_end}]",
                "running_max_sample": float(m[0, 0]),
                "running_sum_sample": float(l[0, 0])
            })

        # Final normalization
        O_final = O / l

        max_diff = float(np.max(np.abs(O_final - standard_output)))

        return {
            "variant_name": "FlashAttention Online Softmax",
            "seq_len": seq_len,
            "block_size": block_size,
            "num_blocks": num_blocks,
            "max_absolute_error": max_diff,
            "is_exact_match": bool(max_diff < 1e-5),
            "block_steps": block_history,
            "memory_saving_insight": (
                f"Standard attention allocates {seq_len}x{seq_len} = {seq_len*seq_len} elements in HBM. "
                f"FlashAttention processes in fast SRAM tiles of {block_size} elements, saving O(N^2) memory reads/writes."
            )
        }

    @staticmethod
    def calculate_kv_cache_memory(
        batch_size: int = 1,
        context_length: int = 8192,
        num_layers: int = 32,
        num_q_heads: int = 32,
        num_kv_heads: int = 8,  # Llama 3 style: 32 Q, 8 KV
        head_dim: int = 128,
        bytes_per_param: int = 2  # FP16/BF16
    ) -> Dict[str, Any]:
        """
        Calculates exact KV Cache memory requirements in Megabytes and Gigabytes
        for MHA, GQA, and MQA across long contexts.
        Formula: 2 * num_layers * batch_size * context_length * num_kv_heads * head_dim * bytes_per_param
        """
        # Multi-Head Attention (num_kv_heads = num_q_heads)
        mha_bytes = 2 * num_layers * batch_size * context_length * num_q_heads * head_dim * bytes_per_param
        # Grouped-Query Attention (num_kv_heads = specified, e.g. 8)
        gqa_bytes = 2 * num_layers * batch_size * context_length * num_kv_heads * head_dim * bytes_per_param
        # Multi-Query Attention (num_kv_heads = 1)
        mqa_bytes = 2 * num_layers * batch_size * context_length * 1 * head_dim * bytes_per_param

        return {
            "parameters": {
                "batch_size": batch_size,
                "context_length": context_length,
                "num_layers": num_layers,
                "num_q_heads": num_q_heads,
                "num_kv_heads_gqa": num_kv_heads,
                "head_dim": head_dim,
                "precision": "FP16 / BF16 (2 bytes)"
            },
            "mha": {
                "name": f"MHA (Multi-Head: {num_q_heads} KV heads)",
                "bytes": mha_bytes,
                "mb": round(mha_bytes / (1024 * 1024), 2),
                "gb": round(mha_bytes / (1024 * 1024 * 1024), 3),
                "relative_size": 1.0
            },
            "gqa": {
                "name": f"GQA (Grouped-Query: {num_kv_heads} KV heads, {num_q_heads // num_kv_heads}:1 ratio)",
                "bytes": gqa_bytes,
                "mb": round(gqa_bytes / (1024 * 1024), 2),
                "gb": round(gqa_bytes / (1024 * 1024 * 1024), 3),
                "vram_saved_gb": round((mha_bytes - gqa_bytes) / (1024 * 1024 * 1024), 3),
                "relative_size": round(gqa_bytes / mha_bytes, 4),
                "reduction_factor": f"{num_q_heads // num_kv_heads}x smaller KV cache"
            },
            "mqa": {
                "name": "MQA (Multi-Query: 1 KV head)",
                "bytes": mqa_bytes,
                "mb": round(mqa_bytes / (1024 * 1024), 2),
                "gb": round(mqa_bytes / (1024 * 1024 * 1024), 3),
                "vram_saved_gb": round((mha_bytes - mqa_bytes) / (1024 * 1024 * 1024), 3),
                "relative_size": round(mqa_bytes / mha_bytes, 4),
                "reduction_factor": f"{num_q_heads}x smaller KV cache"
            }
        }
