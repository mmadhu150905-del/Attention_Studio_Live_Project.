"""
Scaled Dot-Product Attention Engine (NumPy Implementation)
Module 12: Advanced Attention - Part 1
Author: Machine Learning B02 Production Series
"""

import math
from typing import Dict, Any, List, Tuple, Optional
import numpy as np


def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Numerically stable softmax implementation in NumPy.
    Subtracts the row maximum to prevent numerical overflow in exp().
    """
    max_val = np.max(x, axis=axis, keepdims=True)
    # Handle rows that might be completely masked (-inf)
    shifted = x - max_val
    exp_x = np.exp(shifted)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    # Prevent divide-by-zero if all elements were masked
    sum_exp = np.where(sum_exp == 0, 1e-12, sum_exp)
    return exp_x / sum_exp


def create_causal_mask(seq_len: int, mask_value: float = -1e9) -> np.ndarray:
    """
    Creates an autoregressive / causal attention mask of shape [seq_len, seq_len].
    Upper triangular entries (future tokens) are filled with mask_value (-1e9).
    Lower triangular entries and diagonal (past and current tokens) are 0.0.
    """
    mask = np.triu(np.full((seq_len, seq_len), mask_value, dtype=np.float32), k=1)
    return mask


def create_padding_mask(seq_lengths: List[int], max_len: int, mask_value: float = -1e9) -> np.ndarray:
    """
    Creates a batch padding mask of shape [batch_size, 1, 1, max_len]
    broadcastable across heads and query positions.
    """
    batch_size = len(seq_lengths)
    mask = np.zeros((batch_size, 1, 1, max_len), dtype=np.float32)
    for b, length in enumerate(seq_lengths):
        if length < max_len:
            mask[b, 0, 0, length:] = mask_value
    return mask


def scaled_dot_product_attention_numpy(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: Optional[np.ndarray] = None,
    scale_factor: Optional[float] = None,
    return_steps: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Pure NumPy implementation of Scaled Dot-Product Attention:
    Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k) + M) @ V

    Parameters:
    -----------
    Q : np.ndarray
        Query tensor. Shape: [..., N_q, d_k]
    K : np.ndarray
        Key tensor. Shape: [..., N_kv, d_k]
    V : np.ndarray
        Value tensor. Shape: [..., N_kv, d_v]
    mask : Optional[np.ndarray]
        Attention mask with -1e9 or -inf on positions to ignore.
    scale_factor : Optional[float]
        Custom scale factor. Defaults to 1.0 / sqrt(d_k).
    return_steps : bool
        Whether to capture intermediate tensors and statistics for inspection.

    Returns:
    --------
    output : np.ndarray
        Context representation tensor. Shape: [..., N_q, d_v]
    attention_weights : np.ndarray
        Attention distribution matrix. Shape: [..., N_q, N_kv]
    step_info : Dict[str, Any]
        Audit dictionary with step-by-step intermediate tensors and diagnostics.
    """
    d_k = Q.shape[-1]
    d_v = V.shape[-1]
    n_q = Q.shape[-2]
    n_kv = K.shape[-2]

    if scale_factor is None:
        scale = 1.0 / math.sqrt(d_k)
    else:
        scale = scale_factor

    # Step 1: Raw Dot Product (Query @ Key^T)
    # Transpose the last two dimensions of K
    K_T = np.swapaxes(K, -1, -2)
    raw_scores = np.matmul(Q, K_T)  # Shape: [..., n_q, n_kv]

    # Step 2: Scaling by 1 / sqrt(d_k)
    scaled_scores = raw_scores * scale

    # Step 3: Masking (Optional Causal or Padding mask)
    if mask is not None:
        masked_scores = scaled_scores + mask
    else:
        masked_scores = scaled_scores.copy()

    # Step 4: Softmax to obtain probability distribution
    attention_weights = stable_softmax(masked_scores, axis=-1)

    # Step 5: Weighted Sum over Values (Attention @ Value)
    output = np.matmul(attention_weights, V)  # Shape: [..., n_q, d_v]

    step_info = {}
    if return_steps:
        # Calculate diagnostic metrics
        raw_variance = float(np.var(raw_scores))
        scaled_variance = float(np.var(scaled_scores))
        
        # Softmax entropy: H = -sum(p * log(p)) measuring dispersion vs sharpness
        eps = 1e-12
        entropy = -np.sum(attention_weights * np.log(attention_weights + eps), axis=-1)
        mean_entropy = float(np.mean(entropy))
        max_weight = float(np.max(attention_weights))
        min_weight = float(np.min(attention_weights))

        step_info = {
            "d_k": d_k,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "scale_factor_used": float(scale),
            "theoretical_scale": float(1.0 / math.sqrt(d_k)),
            "raw_variance": raw_variance,
            "scaled_variance": scaled_variance,
            "mean_entropy": mean_entropy,
            "max_attention_weight": max_weight,
            "min_attention_weight": min_weight,
            "raw_scores": raw_scores,
            "scaled_scores": scaled_scores,
            "masked_scores": masked_scores,
            "attention_weights": attention_weights,
            "output": output
        }

    return output, attention_weights, step_info


def analyze_scaling_factor_impact(
    d_k: int = 64,
    seq_len: int = 8,
    num_trials: int = 100
) -> Dict[str, Any]:
    """
    Demonstrates mathematically why 1/sqrt(d_k) scaling is mandatory.
    Compares attention distributions WITH and WITHOUT scaling on random unit-variance inputs.
    """
    rng = np.random.RandomState(42)

    unscaled_maxes = []
    scaled_maxes = []
    unscaled_entropies = []
    scaled_entropies = []
    unscaled_gradient_norms = []
    scaled_gradient_norms = []

    for _ in range(num_trials):
        Q = rng.randn(seq_len, d_k).astype(np.float32)
        K = rng.randn(seq_len, d_k).astype(np.float32)
        V = rng.randn(seq_len, d_k).astype(np.float32)

        # 1. Unscaled Attention
        raw = np.matmul(Q, K.T)
        p_unscaled = stable_softmax(raw, axis=-1)
        unscaled_maxes.append(float(np.mean(np.max(p_unscaled, axis=-1))))
        ent_u = -np.sum(p_unscaled * np.log(p_unscaled + 1e-12), axis=-1)
        unscaled_entropies.append(float(np.mean(ent_u)))
        # Softmax derivative norm approx: p * (1 - p)
        grad_u = p_unscaled * (1.0 - p_unscaled)
        unscaled_gradient_norms.append(float(np.mean(grad_u)))

        # 2. Scaled Attention
        scaled = raw / math.sqrt(d_k)
        p_scaled = stable_softmax(scaled, axis=-1)
        scaled_maxes.append(float(np.mean(np.max(p_scaled, axis=-1))))
        ent_s = -np.sum(p_scaled * np.log(p_scaled + 1e-12), axis=-1)
        scaled_entropies.append(float(np.mean(ent_s)))
        grad_s = p_scaled * (1.0 - p_scaled)
        scaled_gradient_norms.append(float(np.mean(grad_s)))

    return {
        "d_k": d_k,
        "theoretical_std_unscaled": float(math.sqrt(d_k)),
        "theoretical_std_scaled": 1.0,
        "unscaled": {
            "avg_peak_probability": round(float(np.mean(unscaled_maxes)), 4),
            "avg_entropy": round(float(np.mean(unscaled_entropies)), 4),
            "avg_gradient_factor": round(float(np.mean(unscaled_gradient_norms)), 6),
            "diagnosis": "Saturated softmax (peaks near 1.0, tiny gradients, vanishing gradient vulnerability)"
        },
        "scaled": {
            "avg_peak_probability": round(float(np.mean(scaled_maxes)), 4),
            "avg_entropy": round(float(np.mean(scaled_entropies)), 4),
            "avg_gradient_factor": round(float(np.mean(scaled_gradient_norms)), 6),
            "diagnosis": "Healthy balanced softmax (smooth gradients, robust backpropagation)"
        },
        "gradient_magnitude_ratio": round(float(np.mean(scaled_gradient_norms)) / (float(np.mean(unscaled_gradient_norms)) + 1e-12), 2)
    }


class ScaledDotProductSimulator:
    """
    Interactive simulation helper for human text and custom Query-Key-Value exploration.
    Generates meaningful semantic representations and projections.
    """
    def __init__(self, d_model: int = 16, seed: int = 42):
        self.d_model = d_model
        self.rng = np.random.RandomState(seed)
        # Fixed pseudo-trained projection matrices
        self.W_Q = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_K = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_V = self.rng.randn(d_model, d_model) / math.sqrt(d_model)

    def _embed_tokens(self, tokens: List[str]) -> np.ndarray:
        """
        Creates rich, deterministic embedding vectors based on token semantics and character codes.
        Ensures related tokens share similar components.
        """
        vectors = []
        for i, token in enumerate(tokens):
            vec = np.zeros(self.d_model, dtype=np.float32)
            # Seed with token hash and character properties
            token_lower = token.lower().strip(",.!?\"'")
            h = abs(hash(token_lower))
            np.random.seed(h % (2**31))
            raw = np.random.randn(self.d_model)
            # Add semantic bias for known syntactic types
            if token_lower in {"it", "she", "he", "they", "this", "that"}:
                raw[0:4] += 1.8  # Pronoun cluster
            elif token_lower in {"animal", "street", "car", "dog", "model", "transformer"}:
                raw[0:4] += 1.5  # Noun cluster
                raw[4:8] += 1.2
            elif token_lower in {"tired", "fast", "wide", "deep", "heavy"}:
                raw[8:12] += 2.0  # Adjective cluster
            elif token_lower in {"cross", "run", "compute", "learn", "scale"}:
                raw[12:16] += 2.0  # Verb cluster

            # Position bias
            raw += 0.1 * np.sin(np.arange(self.d_model) * (i + 1))
            # Normalize to unit length
            norm = np.linalg.norm(raw) + 1e-7
            vectors.append(raw / norm)

        return np.array(vectors, dtype=np.float32)

    def process_sentence(
        self,
        sentence: str,
        apply_causal_mask: bool = False,
        use_scaling: bool = True
    ) -> Dict[str, Any]:
        """
        Processes a raw input sentence into tokens, Q/K/V projections, and attention heatmap.
        """
        tokens = sentence.strip().split()
        if not tokens:
            tokens = ["Attention", "is", "all", "you", "need"]

        seq_len = len(tokens)
        X = self._embed_tokens(tokens)  # [seq_len, d_model]

        # Project to Query, Key, Value
        Q = np.matmul(X, self.W_Q)
        K = np.matmul(X, self.W_K)
        V = np.matmul(X, self.W_V)

        mask = create_causal_mask(seq_len) if apply_causal_mask else None
        scale_factor = (1.0 / math.sqrt(self.d_model)) if use_scaling else 1.0

        output, weights, steps = scaled_dot_product_attention_numpy(
            Q, K, V, mask=mask, scale_factor=scale_factor, return_steps=True
        )

        return {
            "sentence": sentence,
            "tokens": tokens,
            "seq_len": seq_len,
            "d_model": self.d_model,
            "scale_factor_used": float(scale_factor),
            "is_scaled": use_scaling,
            "is_causal": apply_causal_mask,
            "raw_scores": steps["raw_scores"].tolist(),
            "scaled_scores": steps["scaled_scores"].tolist(),
            "attention_weights": weights.tolist(),
            "output_sample": output[:3, :4].tolist(),  # First few entries
            "diagnostics": {
                "raw_variance": round(steps["raw_variance"], 4),
                "scaled_variance": round(steps["scaled_variance"], 4),
                "mean_entropy": round(steps["mean_entropy"], 4),
                "max_attention_weight": round(steps["max_attention_weight"], 4),
            }
        }
