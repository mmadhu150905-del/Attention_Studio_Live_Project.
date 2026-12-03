"""
Attention Studio AI — Application Server
Port: 8155
Module 12: Advanced Attention
- Attention Deep Dive & Scaled Dot-Product
- Self- vs Cross-Attention & Modern Variants (GQA, MQA, Sliding Window, FlashAttention)
Author: Machine Learning B02 Production Series
"""

import os
import json
from typing import Dict, Any, List, Optional
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from attention_engine.scaled_dot_product import (
    ScaledDotProductSimulator,
    analyze_scaling_factor_impact,
    scaled_dot_product_attention_numpy
)
from attention_engine.self_cross_engine import SelfVsCrossEngine
from attention_engine.modern_variants import ModernAttentionVariantsEngine
from attention_engine.benchmark_engine import AttentionBenchmarkEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.path.join(BASE_DIR, "data")

app = FastAPI(
    title="Attention Studio AI — Advanced Attention Lab",
    description="Interactive platform for Scaled Dot-Product, Self vs. Cross Attention, GQA, MQA, Sliding Window, and FlashAttention",
    version="1.0.0"
)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Instantiate algorithmic engines
sdpa_simulator = ScaledDotProductSimulator(d_model=16, seed=42)
self_cross_engine = SelfVsCrossEngine(d_model=24, seed=101)
modern_variants_engine = ModernAttentionVariantsEngine(seed=42)
benchmark_engine = AttentionBenchmarkEngine(seed=42)


# Pydantic Request Models
class SDPARequest(BaseModel):
    sentence: str = Field(
        "The animal didn't cross the street because it was too tired",
        example="The animal didn't cross the street because it was too tired"
    )
    apply_causal_mask: bool = Field(False, example=False)
    use_scaling: bool = Field(True, example=True)


class ScalingAnalysisRequest(BaseModel):
    d_k: int = Field(64, ge=4, le=1024, example=64)
    num_trials: int = Field(100, ge=10, le=500, example=100)


class SelfCrossRequest(BaseModel):
    source_text: str = Field(
        "Deep learning models translate human speech with high fidelity.",
        example="Deep learning models translate human speech with high fidelity."
    )
    target_text: str = Field(
        "Tiefe Lernmodelle übersetzen menschliche Sprache mit hoher Genauigkeit.",
        example="Tiefe Lernmodelle übersetzen menschliche Sprache mit hoher Genauigkeit."
    )


class GQARequest(BaseModel):
    seq_len: int = Field(8, ge=2, le=64, example=8)
    num_q_heads: int = Field(8, ge=2, le=32, example=8)
    num_kv_heads: int = Field(2, ge=1, le=16, example=2)
    d_model: int = Field(64, ge=16, le=256, example=64)


class SlidingWindowRequest(BaseModel):
    seq_len: int = Field(12, ge=4, le=64, example=12)
    window_size: int = Field(3, ge=1, le=32, example=3)
    d_model: int = Field(32, ge=16, le=128, example=32)


class OnlineSoftmaxRequest(BaseModel):
    seq_len: int = Field(12, ge=4, le=64, example=12)
    block_size: int = Field(4, ge=2, le=16, example=4)
    d_model: int = Field(16, ge=8, le=64, example=16)


class KVCacheRequest(BaseModel):
    batch_size: int = Field(1, ge=1, le=128, example=1)
    context_length: int = Field(8192, ge=512, le=131072, example=8192)
    num_layers: int = Field(32, ge=1, le=128, example=32)
    num_q_heads: int = Field(32, ge=2, le=128, example=32)
    num_kv_heads: int = Field(8, ge=1, le=64, example=8)
    head_dim: int = Field(128, ge=32, le=256, example=128)
    bytes_per_param: int = Field(2, ge=1, le=4, example=2)


class BenchmarkRequest(BaseModel):
    sequence_lengths: List[int] = Field([64, 128, 256, 512, 1024], example=[64, 128, 256, 512, 1024])
    d_model: int = Field(64, example=64)


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    idx_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Attention Studio AI - Templates directory missing index.html</h1>")


@app.get("/healthz")
async def health_check():
    return {"status": "ok", "service": "Attention Studio AI", "port": 8155}


@app.get("/api/presets")
async def get_presets():
    presets_file = os.path.join(DATA_DIR, "sample_prompts.json")
    if os.path.exists(presets_file):
        with open(presets_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    data["innovations_matrix"] = AttentionBenchmarkEngine.get_attention_innovations_matrix()
    return data


@app.post("/api/sdpa/compute")
async def compute_sdpa(req: SDPARequest):
    try:
        result = sdpa_simulator.process_sentence(
            sentence=req.sentence,
            apply_causal_mask=req.apply_causal_mask,
            use_scaling=req.use_scaling
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sdpa/scaling-analysis")
async def get_scaling_analysis(req: ScalingAnalysisRequest):
    try:
        return analyze_scaling_factor_impact(
            d_k=req.d_k,
            num_trials=req.num_trials
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/self-vs-cross/compare")
async def compare_self_cross(req: SelfCrossRequest):
    try:
        return self_cross_engine.compare_self_vs_cross(
            source_text=req.source_text,
            target_text=req.target_text
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/variants/gqa")
async def compute_gqa(req: GQARequest):
    try:
        rng = np.random.RandomState(42)
        X = rng.randn(req.seq_len, req.d_model).astype(np.float32)
        return modern_variants_engine.run_grouped_query_attention_numpy(
            X=X,
            num_q_heads=req.num_q_heads,
            num_kv_heads=req.num_kv_heads,
            d_model=req.d_model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/variants/sliding-window")
async def compute_sliding_window(req: SlidingWindowRequest):
    try:
        rng = np.random.RandomState(42)
        X = rng.randn(req.seq_len, req.d_model).astype(np.float32)
        return modern_variants_engine.run_sliding_window_attention_numpy(
            X=X,
            window_size=req.window_size,
            d_model=req.d_model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/variants/online-softmax")
async def compute_online_softmax(req: OnlineSoftmaxRequest):
    try:
        rng = np.random.RandomState(42)
        Q = rng.randn(req.seq_len, req.d_model).astype(np.float32)
        K = rng.randn(req.seq_len, req.d_model).astype(np.float32)
        V = rng.randn(req.seq_len, req.d_model).astype(np.float32)
        return modern_variants_engine.simulate_online_softmax_flash(
            Q=Q, K=K, V=V, block_size=req.block_size
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/kv-cache/calculate")
async def compute_kv_cache(req: KVCacheRequest):
    try:
        return ModernAttentionVariantsEngine.calculate_kv_cache_memory(
            batch_size=req.batch_size,
            context_length=req.context_length,
            num_layers=req.num_layers,
            num_q_heads=req.num_q_heads,
            num_kv_heads=req.num_kv_heads,
            head_dim=req.head_dim,
            bytes_per_param=req.bytes_per_param
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/benchmark/run")
async def run_benchmark(req: BenchmarkRequest):
    try:
        return benchmark_engine.run_sequence_length_benchmark(
            sequence_lengths=req.sequence_lengths,
            d_model=req.d_model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("Launching Attention Studio AI on http://localhost:8155 ...")
    uvicorn.run("app:app", host="0.0.0.0", port=8155, reload=True)
