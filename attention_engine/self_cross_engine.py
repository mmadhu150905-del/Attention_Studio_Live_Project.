"""
Self-Attention vs. Cross-Attention Engine
Module 12: Advanced Attention - Part 2
Author: Machine Learning B02 Production Series
"""

import math
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from attention_engine.scaled_dot_product import (
    scaled_dot_product_attention_numpy,
    create_causal_mask,
    stable_softmax
)


class SelfVsCrossEngine:
    """
    Simulates, visualizes, and contrasts Self-Attention and Cross-Attention mechanisms.
    Supports real-world NLP scenarios: Machine Translation, Document Summarization, and QA.
    """

    def __init__(self, d_model: int = 24, seed: int = 101):
        self.d_model = d_model
        self.rng = np.random.RandomState(seed)

        # Encoder projection weights
        self.W_Q_enc = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_K_enc = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_V_enc = self.rng.randn(d_model, d_model) / math.sqrt(d_model)

        # Decoder cross-attention projection weights
        self.W_Q_cross = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_K_cross = self.rng.randn(d_model, d_model) / math.sqrt(d_model)
        self.W_V_cross = self.rng.randn(d_model, d_model) / math.sqrt(d_model)

    def _embed_text(self, tokens: List[str], prefix: str = "") -> np.ndarray:
        """
        Creates semantic embeddings for a token sequence.
        """
        vectors = []
        for idx, token in enumerate(tokens):
            clean = token.lower().strip(",.!?\"'")
            h = abs(hash(prefix + clean))
            np.random.seed(h % (2**31))
            vec = np.random.randn(self.d_model).astype(np.float32)

            # Linguistic feature clusters
            if clean in {"the", "a", "an", "le", "la", "der", "die"}:
                vec[0:4] += 1.2  # Determiners
            elif clean in {"knowledge", "transformer", "attention", "model", "sentence", "wissen", "aufmerksamkeit"}:
                vec[4:8] += 2.0  # Nouns
            elif clean in {"is", "are", "transforms", "translates", "computes", "ist", "übersetzt"}:
                vec[8:12] += 2.2  # Verbs
            elif clean in {"powerful", "advanced", "deep", "neural", "mächtig", "tief"}:
                vec[12:16] += 1.8  # Adjectives

            # Positional bias
            vec += 0.05 * np.cos(np.arange(self.d_model) * (idx + 1))
            vec /= (np.linalg.norm(vec) + 1e-7)
            vectors.append(vec)

        return np.array(vectors, dtype=np.float32)

    def compute_self_attention(
        self,
        text: str,
        causal: bool = False
    ) -> Dict[str, Any]:
        """
        Computes Self-Attention:
        Q, K, V all originate from the SAME sequence representations X.
        Matrix shape is square: [N, N].
        """
        tokens = text.strip().split()
        if not tokens:
            tokens = ["Transformer", "networks", "utilize", "self-attention"]

        N = len(tokens)
        X = self._embed_text(tokens, prefix="self_")

        # Projections from same source X
        Q = np.matmul(X, self.W_Q_enc)
        K = np.matmul(X, self.W_K_enc)
        V = np.matmul(X, self.W_V_enc)

        mask = create_causal_mask(N) if causal else None
        output, weights, steps = scaled_dot_product_attention_numpy(
            Q, K, V, mask=mask, return_steps=True
        )

        # Top attenders for each token
        attributions = []
        for i in range(N):
            best_j = int(np.argmax(weights[i]))
            attributions.append({
                "query_token": tokens[i],
                "top_attended_token": tokens[best_j],
                "attention_probability": round(float(weights[i, best_j]), 4)
            })

        return {
            "mode": "Causal Self-Attention (Decoder)" if causal else "Bidirectional Self-Attention (Encoder)",
            "tokens": tokens,
            "seq_len": N,
            "matrix_shape": [N, N],
            "is_square": True,
            "causal": causal,
            "attention_weights": weights.tolist(),
            "attributions": attributions,
            "summary": (
                f"Square matrix of size {N}x{N}. Every token compares with tokens in its own sequence. "
                f"Used in {'GPT/Llama autoregressive decoders' if causal else 'BERT/RoBERTa encoder representations'}."
            )
        }

    def compute_cross_attention(
        self,
        source_text: str,
        target_text: str
    ) -> Dict[str, Any]:
        """
        Computes Cross-Attention:
        Q comes from the TARGET / DECODER sequence (Y).
        K and V come from the SOURCE / ENCODER sequence (X).
        Matrix shape is rectangular: [N_target, N_source].
        """
        source_tokens = source_text.strip().split()
        target_tokens = target_text.strip().split()

        if not source_tokens:
            source_tokens = ["Attention", "is", "a", "powerful", "mechanism"]
        if not target_tokens:
            target_tokens = ["Aufmerksamkeit", "ist", "mächtig"]

        N_src = len(source_tokens)
        N_tgt = len(target_tokens)

        X_src = self._embed_text(source_tokens, prefix="src_")
        Y_tgt = self._embed_text(target_tokens, prefix="tgt_")

        # Cross attention projections
        # Q: from Decoder representations (Y_tgt)
        Q = np.matmul(Y_tgt, self.W_Q_cross)
        # K, V: from Encoder representations (X_src)
        K = np.matmul(X_src, self.W_K_cross)
        V = np.matmul(X_src, self.W_V_cross)

        output, weights, steps = scaled_dot_product_attention_numpy(
            Q, K, V, mask=None, return_steps=True
        )

        # Alignments: for each target token, find highest source token
        alignments = []
        for i in range(N_tgt):
            best_src_idx = int(np.argmax(weights[i]))
            alignments.append({
                "target_token": target_tokens[i],
                "aligned_source_token": source_tokens[best_src_idx],
                "alignment_score": round(float(weights[i, best_src_idx]), 4)
            })

        return {
            "mode": "Cross-Attention (Encoder-Decoder Bridge)",
            "source_tokens": source_tokens,
            "target_tokens": target_tokens,
            "n_source": N_src,
            "n_target": N_tgt,
            "matrix_shape": [N_tgt, N_src],
            "is_square": N_tgt == N_src,
            "attention_weights": weights.tolist(),
            "alignments": alignments,
            "summary": (
                f"Rectangular matrix of size {N_tgt}x{N_src}. Rows = Target/Decoder tokens (Queries), "
                f"Columns = Source/Encoder tokens (Keys/Values). Bridges representations in T5, Whisper, and Translation."
            )
        }

    def compare_self_vs_cross(
        self,
        source_text: str = "Deep learning transformers translate natural human speech.",
        target_text: str = "Tiefe neuronale Netze übersetzen menschliche Sprache."
    ) -> Dict[str, Any]:
        """
        Executes comprehensive comparative diagnostic between Self and Cross Attention.
        """
        self_src = self.compute_self_attention(source_text, causal=False)
        self_tgt_causal = self.compute_self_attention(target_text, causal=True)
        cross = self.compute_cross_attention(source_text, target_text)

        comparison_matrix = [
            {
                "feature": "Origin of Query (Q)",
                "self_attention": "Same sequence (X)",
                "cross_attention": "Target sequence (Decoder Y)"
            },
            {
                "feature": "Origin of Key & Value (K, V)",
                "self_attention": "Same sequence (X)",
                "cross_attention": "Context sequence (Encoder X)"
            },
            {
                "feature": "Attention Matrix Dimensions",
                "self_attention": f"Square [{self_src['seq_len']} x {self_src['seq_len']}]",
                "cross_attention": f"Rectangular [{cross['n_target']} x {cross['n_source']}]"
            },
            {
                "feature": "Typical Masking",
                "self_attention": "Optional causal triangular mask (decoders) or bidirectional (encoders)",
                "cross_attention": "Padding mask on encoder tokens; no causal mask across sequences"
            },
            {
                "feature": "Primary Purpose",
                "self_attention": "Contextualize tokens within their own sentence / syntax",
                "cross_attention": "Condition generation on conditioning context (Translation, Audio, Image conditioning)"
            },
            {
                "feature": "Exemplary Models",
                "self_attention": "BERT, GPT-4, Llama 3, Claude, ViT",
                "cross_attention": "T5, BART, MarianMT, Whisper, Stable Diffusion UNet"
            }
        ]

        return {
            "source_text": source_text,
            "target_text": target_text,
            "encoder_self_attention": self_src,
            "decoder_causal_self_attention": self_tgt_causal,
            "cross_attention": cross,
            "comparison_table": comparison_matrix
        }
