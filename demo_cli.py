#!/usr/bin/env python3
"""
Attention Studio AI — Terminal Interactive CLI Demonstration
Module 12: Advanced Attention
- Attention Deep Dive & Scaled Dot-Product (Pure NumPy)
- Self- vs Cross-Attention & Modern Variants (GQA, MQA, Sliding Window, FlashAttention)
Author: Machine Learning B02 Production Series
"""

import sys
import math
import numpy as np

from attention_engine.scaled_dot_product import (
    scaled_dot_product_attention_numpy,
    analyze_scaling_factor_impact,
    ScaledDotProductSimulator
)
from attention_engine.self_cross_engine import SelfVsCrossEngine
from attention_engine.modern_variants import ModernAttentionVariantsEngine
from attention_engine.benchmark_engine import AttentionBenchmarkEngine


def print_banner():
    print("=" * 78)
    print("  🚀 ATTENTION STUDIO AI — TERMINAL INTERACTIVE MASTER LAB")
    print("  Module 12: Advanced Attention (Pure NumPy & Algorithmic Foundations)")
    print("  Machine Learning B02 Production Series · Port: http://localhost:8155")
    print("=" * 78)


def render_ascii_heatmap(row_tokens, col_tokens, weights):
    """
    Renders a clear ASCII attention heatmap in the terminal.
    """
    col_width = 8
    header = " " * 12 + "".join([f"{t[:7]:>8}" for t in col_tokens])
    print("\n" + header)
    print(" " * 12 + "-" * (col_width * len(col_tokens)))

    for i, r_tok in enumerate(row_tokens):
        row_str = f"{r_tok[:10]:<10} |"
        for j in range(len(col_tokens)):
            val = weights[i][j]
            # ASCII block intensity representation
            if val > 0.40:
                char = f"\033[96m{val*100:5.1f}%\033[0m"
            elif val > 0.15:
                char = f"\033[94m{val*100:5.1f}%\033[0m"
            else:
                char = f"\033[90m{val*100:5.1f}%\033[0m"
            row_str += f" {char}"
        print(row_str)
    print()


def demo_sdpa():
    print("\n--- 1. SCALED DOT-PRODUCT ATTENTION (NUMPY ENGINE) ---")
    sentence = "The animal didn't cross the street because it was too tired"
    print(f"Sample Sentence: \"{sentence}\"")

    simulator = ScaledDotProductSimulator(d_model=16, seed=42)
    res = simulator.process_sentence(sentence, apply_causal_mask=False, use_scaling=True)

    print(f"\nSequence Length: {res['seq_len']} tokens | Dimension: {res['d_model']}")
    print(f"Scaling Factor: 1/sqrt({res['d_model']}) = {res['scale_factor_used']:.4f}")
    print(f"Raw Dot-Product Variance:    {res['diagnostics']['raw_variance']}")
    print(f"Scaled Dot-Product Variance: {res['diagnostics']['scaled_variance']} (Stabilized to ~1.0!)")
    print(f"Average Softmax Entropy:     {res['diagnostics']['mean_entropy']} nats")

    render_ascii_heatmap(res["tokens"], res["tokens"], res["attention_weights"])


def demo_scaling_theorem():
    print("\n--- 2. WHY SCALE BY 1 / sqrt(d_k)? (THE MATHEMATICAL PROOF) ---")
    print("Running 100 Monte-Carlo trials across d_k = 64 ...")
    analysis = analyze_scaling_factor_impact(d_k=64, num_trials=100)

    print("\n[A] WITHOUT SCALING (Standard Deviation sigma = sqrt(d_k) = 8.0):")
    print(f"  - Average Peak Attention Weight: {analysis['unscaled']['avg_peak_probability'] * 100:.1f}%")
    print(f"  - Softmax Entropy:               {analysis['unscaled']['avg_entropy']:.2f} nats")
    print(f"  - Gradient Norm Approx:          {analysis['unscaled']['avg_gradient_factor']:.6f}")
    print(f"  - Status:                        {analysis['unscaled']['diagnosis']}")

    print("\n[B] WITH SCALING (1 / sqrt(d_k) -> Standard Deviation sigma = 1.0):")
    print(f"  - Average Peak Attention Weight: {analysis['scaled']['avg_peak_probability'] * 100:.1f}%")
    print(f"  - Softmax Entropy:               {analysis['scaled']['avg_entropy']:.2f} nats")
    print(f"  - Gradient Norm Approx:          {analysis['scaled']['avg_gradient_factor']:.6f}")
    print(f"  - Status:                        {analysis['scaled']['diagnosis']}")

    print(f"\n>> Gradient signal is {analysis['gradient_magnitude_ratio']}x stronger with scaling!")


def demo_self_vs_cross():
    print("\n--- 3. SELF-ATTENTION VS. CROSS-ATTENTION ---")
    src = "Deep learning models translate human speech."
    tgt = "Tiefe Lernmodelle uebersetzen Sprache."

    engine = SelfVsCrossEngine(d_model=24, seed=101)
    comp = engine.compare_self_vs_cross(src, tgt)

    print("\n[A] ENCODER SELF-ATTENTION (Square Matrix [N_src x N_src]):")
    print(f"Shape: {comp['encoder_self_attention']['matrix_shape']} | Q, K, V all come from Source Sequence X.")
    render_ascii_heatmap(
        comp['encoder_self_attention']['tokens'],
        comp['encoder_self_attention']['tokens'],
        comp['encoder_self_attention']['attention_weights']
    )

    print("\n[B] DECODER-ENCODER CROSS-ATTENTION (Rectangular Matrix [N_tgt x N_src]):")
    print(f"Shape: {comp['cross_attention']['matrix_shape']} | Q from Target Y, K & V from Source X.")
    render_ascii_heatmap(
        comp['cross_attention']['target_tokens'],
        comp['cross_attention']['source_tokens'],
        comp['cross_attention']['attention_weights']
    )

    print("\nKey Token Alignments:")
    for a in comp['cross_attention']['alignments']:
        print(f"  Target '{a['target_token']}' -> Focuses on Source '{a['aligned_source_token']}' (Score: {a['alignment_score']})")


def demo_modern_variants():
    print("\n--- 4. MODERN ATTENTION VARIANTS: GROUPED-QUERY ATTENTION (GQA) ---")
    variants = ModernAttentionVariantsEngine(seed=42)
    X = np.random.randn(8, 64).astype(np.float32)

    gqa_res = variants.run_grouped_query_attention_numpy(X, num_q_heads=8, num_kv_heads=2, d_model=64)
    print(f"Variant: {gqa_res['variant_name']}")
    print(f"Query Heads (H_Q):  {gqa_res['num_q_heads']}")
    print(f"Key-Value Heads (H_KV): {gqa_res['num_kv_heads']}")
    print(f"Compression Ratio:  {gqa_res['kv_cache_compression_ratio']}x smaller KV cache than standard MHA!")
    print("\nHead Grouping Map:")
    for g in gqa_res['head_grouping_map']:
        print(f"  KV Head {g['kv_head_id']} is shared by Query Heads: {g['associated_query_heads']}")


def demo_kv_cache():
    print("\n--- 5. KV CACHE GPU MEMORY FOOTPRINT CALCULATOR ---")
    print("Scenario: Serving Llama 3 8B (32 Layers, 32 Q heads, d_head=128, Batch=4, Context=32,768 tokens)")
    calc = ModernAttentionVariantsEngine.calculate_kv_cache_memory(
        batch_size=4,
        context_length=32768,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128
    )

    print(f"  1. Standard MHA (32 KV heads): {calc['mha']['gb']:.2f} GB VRAM required")
    print(f"  2. GQA 4:1 (8 KV heads):       {calc['gqa']['gb']:.2f} GB VRAM ({calc['gqa']['vram_saved_gb']:.2f} GB Saved, 4x reduction!)")
    print(f"  3. MQA (1 KV head):            {calc['mqa']['gb']:.2f} GB VRAM ({calc['mqa']['reduction_factor']})")


def demo_benchmark():
    print("\n--- 6. EMPIRICAL SCALING LATENCY BENCHMARK ---")
    bench = AttentionBenchmarkEngine(seed=42)
    res = bench.run_sequence_length_benchmark(sequence_lengths=[64, 128, 256, 512], d_model=64)

    print(f"{'Sequence Len':<14} | {'Standard SDPA':<15} | {'Sliding Window':<15} | {'Theoretical FLOPs':<18}")
    print("-" * 70)
    for r in res['benchmark_data']:
        print(f"{r['seq_len']:<14} | {r['standard_attention_ms']:>8.2f} ms     | {r['sliding_window_ms']:>8.2f} ms     | {r['theoretical_flops']/1e6:>8.2f} MFLOPs")


def main():
    print_banner()
    while True:
        print("\nSelect a Demonstration:")
        print("  1. Scaled Dot-Product Attention (NumPy Implementation & Heatmap)")
        print("  2. Mathematical Proof: Why Divide by 1 / sqrt(d_k)?")
        print("  3. Self-Attention vs. Cross-Attention Structural Contrast")
        print("  4. Grouped-Query Attention (GQA in Llama 3 & Mistral)")
        print("  5. KV Cache GPU Memory Calculator")
        print("  6. Empirical Sequence Length Speed Benchmark")
        print("  7. Run ALL Demos Sequentially")
        print("  0. Exit")

        try:
            choice = input("\nEnter choice [0-7]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting. Launch web interface on http://localhost:8155 via ./run.sh\n")
            break
        if choice == "0":
            print("\nExiting. Launch web interface on http://localhost:8155 via ./run.sh\n")
            break
        elif choice == "1":
            demo_sdpa()
        elif choice == "2":
            demo_scaling_theorem()
        elif choice == "3":
            demo_self_vs_cross()
        elif choice == "4":
            demo_modern_variants()
        elif choice == "5":
            demo_kv_cache()
        elif choice == "6":
            demo_benchmark()
        elif choice == "7":
            demo_sdpa()
            demo_scaling_theorem()
            demo_self_vs_cross()
            demo_modern_variants()
            demo_kv_cache()
            demo_benchmark()
        else:
            print("Invalid selection. Please choose 0 to 7.")


if __name__ == "__main__":
    main()
