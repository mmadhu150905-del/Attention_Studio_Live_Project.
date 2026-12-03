"""
Attention Complexity & Performance Benchmark Engine
Module 12: Advanced Attention
Author: Machine Learning B02 Production Series
"""

import time
import math
from typing import Dict, Any, List
import numpy as np

from attention_engine.scaled_dot_product import scaled_dot_product_attention_numpy
from attention_engine.modern_variants import ModernAttentionVariantsEngine


class AttentionBenchmarkEngine:
    """
    Empirical benchmark runner and theoretical complexity evaluator for
    Standard Scaled Dot-Product Attention vs. GQA vs. Sliding Window Attention.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.variants_engine = ModernAttentionVariantsEngine(seed=seed)

    def run_sequence_length_benchmark(
        self,
        sequence_lengths: List[int] = [64, 128, 256, 512, 1024],
        d_model: int = 64,
        num_repeats: int = 5
    ) -> Dict[str, Any]:
        """
        Runs empirical latency benchmark comparing:
        1. Full Scaled Dot-Product Attention (O(N^2))
        2. Sliding Window Attention (W=32) (O(N * W))
        3. Grouped-Query Attention (GQA: 8 Q heads, 2 KV heads)
        """
        results = []

        for N in sequence_lengths:
            X = self.rng.randn(N, d_model).astype(np.float32)
            W_Q = self.rng.randn(d_model, d_model).astype(np.float32) / math.sqrt(d_model)
            W_K = self.rng.randn(d_model, d_model).astype(np.float32) / math.sqrt(d_model)
            W_V = self.rng.randn(d_model, d_model).astype(np.float32) / math.sqrt(d_model)

            Q = np.matmul(X, W_Q)
            K = np.matmul(X, W_K)
            V = np.matmul(X, W_V)

            # Warmup
            scaled_dot_product_attention_numpy(Q, K, V, return_steps=False)

            # 1. Standard Attention Timing
            t0 = time.perf_counter()
            for _ in range(num_repeats):
                scaled_dot_product_attention_numpy(Q, K, V, return_steps=False)
            std_time_ms = ((time.perf_counter() - t0) / num_repeats) * 1000.0

            # 2. Sliding Window Timing (W=32 or N//4)
            w_size = min(32, N)
            t0 = time.perf_counter()
            for _ in range(num_repeats):
                self.variants_engine.run_sliding_window_attention_numpy(X, window_size=w_size, d_model=d_model)
            window_time_ms = ((time.perf_counter() - t0) / num_repeats) * 1000.0

            # 3. GQA Timing (8 Q heads, 2 KV heads)
            t0 = time.perf_counter()
            for _ in range(num_repeats):
                self.variants_engine.run_grouped_query_attention_numpy(
                    X, num_q_heads=8, num_kv_heads=2, d_model=d_model
                )
            gqa_time_ms = ((time.perf_counter() - t0) / num_repeats) * 1000.0

            # Theoretical FLOPs: 4 * N^2 * d_model
            theoretical_flops = 4 * (N ** 2) * d_model
            matrix_memory_kb = (N * N * 4) / 1024.0  # FP32 attention matrix memory in KB

            results.append({
                "seq_len": N,
                "d_model": d_model,
                "standard_attention_ms": round(std_time_ms, 3),
                "sliding_window_ms": round(window_time_ms, 3),
                "gqa_ms": round(gqa_time_ms, 3),
                "theoretical_flops": theoretical_flops,
                "attention_matrix_size_kb": round(matrix_memory_kb, 2),
                "quadratic_scaling_factor": round((N / sequence_lengths[0]) ** 2, 2)
            })

        return {
            "d_model": d_model,
            "num_repeats": num_repeats,
            "benchmark_data": results,
            "conclusion": (
                "Standard attention exhibits quadratic O(N^2) latency and memory scaling. "
                "At N=1024+, the quadratic penalty dominates. Sliding window bounding and GQA "
                "significantly reduce computational strain and memory bandwidth saturation."
            )
        }

    @staticmethod
    def get_attention_innovations_matrix() -> List[Dict[str, Any]]:
        """
        Curated comparison matrix of modern attention breakthroughs.
        """
        return [
            {
                "innovation": "Scaled Dot-Product (Standard MHA)",
                "pioneered_by": "Vaswani et al. (2017) 'Attention Is All You Need'",
                "complexity_time": "O(N² · d)",
                "complexity_memory": "O(N² + N · d)",
                "kv_cache_scaling": "O(B · N · H · d_head)",
                "key_benefit": "Full dense all-to-all token visibility; foundational architecture.",
                "used_in": "BERT, GPT-2, RoBERTa, T5, ViT"
            },
            {
                "innovation": "Multi-Query Attention (MQA)",
                "pioneered_by": "Noam Shazeer (2019) 'Fast Transformer Decoding'",
                "complexity_time": "O(N² · d)",
                "complexity_memory": "O(N² + N · d)",
                "kv_cache_scaling": "O(B · N · 1 · d_head)",
                "key_benefit": "Extreme memory bandwidth reduction during generation (H-fold KV compression).",
                "used_in": "PaLM, Falcon 7B, StarCoder"
            },
            {
                "innovation": "Grouped-Query Attention (GQA)",
                "pioneered_by": "Ainslie et al. (2023) 'GQA: Training Generalized Multi-Query'",
                "complexity_time": "O(N² · d)",
                "complexity_memory": "O(N² + N · d)",
                "kv_cache_scaling": "O(B · N · G · d_head)",
                "key_benefit": "The sweet spot: matches MHA model quality while achieving near-MQA inference speeds.",
                "used_in": "Llama 3 (8B, 70B), Mistral 7B, Gemma, Qwen 2"
            },
            {
                "innovation": "Sliding Window / Local Attention",
                "pioneered_by": "Beltagy et al. (Longformer 2020), Jiang et al. (Mistral 2023)",
                "complexity_time": "O(N · W · d)",
                "complexity_memory": "O(N · W)",
                "kv_cache_scaling": "O(B · W · H · d_head)",
                "key_benefit": "Linear time/memory scaling with respect to sequence length N; enables 32k+ contexts.",
                "used_in": "Mistral 7B, Longformer, BigBird"
            },
            {
                "innovation": "FlashAttention (Online Tiled Softmax)",
                "pioneered_by": "Tri Dao et al. (2022, 2023) 'Fast and Memory-Efficient Exact Attention'",
                "complexity_time": "O(N² · d) (2-4x wall-clock speedup)",
                "complexity_memory": "O(N · d) (Zero O(N²) HBM allocation!)",
                "kv_cache_scaling": "Exact same KV cache; optimizes training/prefill FLOP utilization",
                "key_benefit": "IO-aware exact attention; prevents slow GPU DRAM memory read/write bottlenecks.",
                "used_in": "PyTorch 2.0+ (F.scaled_dot_product_attention), vLLM, HuggingFace Transformers"
            }
        ]
