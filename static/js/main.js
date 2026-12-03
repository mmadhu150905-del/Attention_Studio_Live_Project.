/**
 * Attention Studio AI — Frontend Client Controller
 * Module 12: Advanced Attention
 * Author: Machine Learning B02 Production Series
 */

let appPresets = null;

document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    loadPresets();
    initQuiz();
    updateKVCalc();
    // Automatically trigger initial SDPA computation
    setTimeout(() => {
        computeSDPA();
    }, 200);
});

// ==========================================================================
// 1. Tab Navigation System
// ==========================================================================
function initTabs() {
    const tabButtons = document.querySelectorAll(".tab-btn");
    const tabPanels = document.querySelectorAll(".tab-panel");

    tabButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-tab");

            tabButtons.forEach(b => b.classList.remove("active"));
            tabPanels.forEach(p => p.classList.remove("active"));

            btn.classList.add("active");
            const panel = document.getElementById(targetId);
            if (panel) panel.classList.add("active");
        });
    });
}

function switchVariant(variantId) {
    const pills = document.querySelectorAll(".variant-pill");
    const subpanels = document.querySelectorAll(".variant-subpanel");

    pills.forEach(p => p.classList.remove("active"));
    subpanels.forEach(sp => sp.classList.remove("active"));

    if (variantId === "gqa") {
        pills[0].classList.add("active");
        document.getElementById("variant-section-gqa").classList.add("active");
    } else if (variantId === "sliding") {
        pills[1].classList.add("active");
        document.getElementById("variant-section-sliding").classList.add("active");
    } else if (variantId === "flash") {
        pills[2].classList.add("active");
        document.getElementById("variant-section-flash").classList.add("active");
    }
}

// ==========================================================================
// 2. Presets Loader
// ==========================================================================
async function loadPresets() {
    try {
        const res = await fetch("/api/presets");
        if (res.ok) {
            appPresets = await res.json();
        }
    } catch (e) {
        console.warn("Presets could not be loaded:", e);
    }
}

function loadSDPAPreset(index) {
    if (!appPresets || !appPresets.scaled_dot_product_samples) return;
    const sample = appPresets.scaled_dot_product_samples[index];
    if (sample) {
        document.getElementById("sdpa-input-text").value = sample.text;
        if (index === 2) {
            document.getElementById("sdpa-causal-toggle").checked = true;
        } else {
            document.getElementById("sdpa-causal-toggle").checked = false;
        }
        computeSDPA();
    }
}

function loadSelfCrossPreset(index) {
    if (!appPresets || !appPresets.self_vs_cross_samples) return;
    const sample = appPresets.self_vs_cross_samples[index];
    if (sample) {
        document.getElementById("sc-source-text").value = sample.source;
        document.getElementById("sc-target-text").value = sample.target;
        compareSelfCross();
    }
}

// ==========================================================================
// 3. Scaled Dot-Product Lab
// ==========================================================================
async function computeSDPA() {
    const sentence = document.getElementById("sdpa-input-text").value.trim();
    const useScaling = document.getElementById("sdpa-scaling-toggle").checked;
    const applyCausal = document.getElementById("sdpa-causal-toggle").checked;
    const container = document.getElementById("sdpa-heatmap-container");

    container.innerHTML = `<div class="placeholder-text">Computing matrix in pure NumPy...</div>`;

    try {
        const res = await fetch("/api/sdpa/compute", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                sentence: sentence || "Attention is all you need",
                apply_causal_mask: applyCausal,
                use_scaling: useScaling
            })
        });

        if (!res.ok) throw new Error("API error: " + res.status);
        const data = await res.json();

        // Render Heatmap
        renderAttentionHeatmap(container, data.tokens, data.tokens, data.attention_weights);
        document.getElementById("heatmap-shape-badge").innerText = `[${data.seq_len} × ${data.seq_len}]`;

        // Update Audit Cards
        document.getElementById("audit-raw-var").innerText = `Raw Dot-Product Variance: ${data.diagnostics.raw_variance}`;
        document.getElementById("audit-scaled-var").innerText = `Scaled Variance: ${data.diagnostics.scaled_variance} (Scale: ${data.scale_factor_used.toFixed(4)})`;
        document.getElementById("audit-mask-desc").innerText = applyCausal
            ? "Causal mask active: Future positions upper-triangularly set to -1e9 (0.00% probability mass)."
            : "Bidirectional mask: Full token visibility in both directions (Standard Encoder mode).";
        document.getElementById("audit-entropy").innerText = `Average Shannon Entropy: ${data.diagnostics.mean_entropy} nats (Peak Weight: ${data.diagnostics.max_attention_weight})`;

    } catch (e) {
        container.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

function renderAttentionHeatmap(container, rowTokens, colTokens, weights) {
    const nRows = rowTokens.length;
    const nCols = colTokens.length;

    let html = `<table class="heatmap-table">`;

    // Column Headers
    html += `<thead><tr><th></th>`;
    for (let c = 0; c < nCols; c++) {
        html += `<th class="col-header" title="${escapeHtml(colTokens[c])}">${escapeHtml(colTokens[c])}</th>`;
    }
    html += `</tr></thead><tbody>`;

    // Rows
    for (let r = 0; r < nRows; r++) {
        html += `<tr><th title="${escapeHtml(rowTokens[r])}">${escapeHtml(rowTokens[r])}</th>`;
        for (let c = 0; c < nCols; c++) {
            const w = weights[r][c];
            const pct = (w * 100).toFixed(1);
            // Color interpolation: Dark Navy -> Sky Blue -> Bright Purple
            const bg = getAttentionColor(w);
            const textCol = w > 0.45 ? "#000" : "#fff";
            html += `<td class="heatmap-cell" style="background: ${bg}; color: ${textCol};" 
                        title="Query: '${escapeHtml(rowTokens[r])}' &rarr; Key: '${escapeHtml(colTokens[c])}'&#10;Weight: ${w.toFixed(4)} (${pct}%)">
                        ${pct}%
                     </td>`;
        }
        html += `</tr>`;
    }

    html += `</tbody></table>`;
    container.innerHTML = html;
}

function getAttentionColor(weight) {
    // 0 -> rgba(17, 24, 39, 0.9)
    // 0.5 -> rgba(56, 189, 248, 0.7)
    // 1.0 -> #38bdf8 / #818cf8
    const w = Math.min(1.0, Math.max(0.0, weight));
    if (w < 0.001) {
        return "rgba(17, 24, 39, 0.5)";
    }
    const r = Math.round(56 * w + 17 * (1 - w));
    const g = Math.round(189 * w + 24 * (1 - w));
    const b = Math.round(248 * w + 39 * (1 - w));
    const alpha = Math.min(1.0, 0.25 + w * 0.75);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

async function runScalingAnalysis() {
    const box = document.getElementById("scaling-test-results");
    box.style.display = "block";
    box.innerHTML = `<div class="placeholder-text">Running 100 Monte-Carlo trials across d_k = 64 ...</div>`;

    try {
        const res = await fetch("/api/sdpa/scaling-analysis", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ d_k: 64, num_trials: 100 })
        });
        const data = await res.json();

        box.innerHTML = `
            <div class="table-responsive">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Condition</th>
                            <th>Theoretical &sigma;</th>
                            <th>Avg Peak Probability</th>
                            <th>Softmax Entropy</th>
                            <th>Gradient Magnitude Approx</th>
                            <th>Gradient Health</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td><strong class="text-danger">Unscaled (No 1/&radic;d_k)</strong></td>
                            <td>&sigma; = ${data.theoretical_std_unscaled.toFixed(1)}</td>
                            <td>${(data.unscaled.avg_peak_probability * 100).toFixed(1)}%</td>
                            <td>${data.unscaled.avg_entropy.toFixed(2)} nats</td>
                            <td>${data.unscaled.avg_gradient_factor}</td>
                            <td><span class="text-danger">Near-zero gradients (Vanishing)</span></td>
                        </tr>
                        <tr>
                            <td><strong class="text-success">Scaled (with 1/&radic;d_k)</strong></td>
                            <td>&sigma; = ${data.theoretical_std_scaled.toFixed(1)}</td>
                            <td>${(data.scaled.avg_peak_probability * 100).toFixed(1)}%</td>
                            <td>${data.scaled.avg_entropy.toFixed(2)} nats</td>
                            <td>${data.scaled.avg_gradient_factor}</td>
                            <td><span class="text-success">Healthy gradient propagation (${data.gradient_magnitude_ratio}x stronger!)</span></td>
                        </tr>
                    </tbody>
                </table>
            </div>
            <p class="audit-text mt-3" style="color: var(--accent-cyan);">
                &check; Verified: Without 1/&radic;d_k, large dot-product variance pushes softmax into flat saturation zones, 
                reducing gradient signal by ${data.gradient_magnitude_ratio}x.
            </p>
        `;
    } catch (e) {
        box.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

// ==========================================================================
// 4. Self vs. Cross Attention
// ==========================================================================
async function compareSelfCross() {
    const srcText = document.getElementById("sc-source-text").value.trim();
    const tgtText = document.getElementById("sc-target-text").value.trim();

    const selfContainer = document.getElementById("self-heatmap-container");
    const crossContainer = document.getElementById("cross-heatmap-container");

    selfContainer.innerHTML = `<div class="placeholder-text">Computing Encoder Self-Attention...</div>`;
    crossContainer.innerHTML = `<div class="placeholder-text">Computing Cross-Attention Bridge...</div>`;

    try {
        const res = await fetch("/api/self-vs-cross/compare", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_text: srcText, target_text: tgtText })
        });
        const data = await res.json();

        // Render Self-Attention (Source Encoder: square matrix)
        renderAttentionHeatmap(
            selfContainer,
            data.encoder_self_attention.tokens,
            data.encoder_self_attention.tokens,
            data.encoder_self_attention.attention_weights
        );

        // Render Cross-Attention (Decoder Query vs Encoder Key: rectangular matrix)
        renderAttentionHeatmap(
            crossContainer,
            data.cross_attention.target_tokens,
            data.cross_attention.source_tokens,
            data.cross_attention.attention_weights
        );

        // Render Comparison Table
        const tbody = document.querySelector("#sc-comparison-table tbody");
        tbody.innerHTML = data.comparison_table.map(row => `
            <tr>
                <td><strong>${escapeHtml(row.feature)}</strong></td>
                <td>${escapeHtml(row.self_attention)}</td>
                <td style="color: var(--accent-cyan);">${escapeHtml(row.cross_attention)}</td>
            </tr>
        `).join("");

    } catch (e) {
        selfContainer.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
        crossContainer.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

// ==========================================================================
// 5. Modern Attention Variants (GQA, Sliding Window, Flash)
// ==========================================================================
function updateGQAParams() {
    const numQ = parseInt(document.getElementById("gqa-num-q").value);
    const kvSelect = document.getElementById("gqa-num-kv");
    kvSelect.innerHTML = "";

    const divisors = [1];
    for (let i = 2; i <= numQ; i++) {
        if (numQ % i === 0) divisors.push(i);
    }

    divisors.forEach(d => {
        const opt = document.createElement("option");
        opt.value = d;
        if (d === 1) opt.text = "1 Head (MQA - Multi-Query)";
        else if (d === numQ) opt.text = `${d} Heads (1:1 MHA - Multi-Head)`;
        else opt.text = `${d} Heads (${numQ / d}:1 GQA)`;
        if (d === 2 || (numQ === 32 && d === 8)) opt.selected = true;
        kvSelect.appendChild(opt);
    });
}

async function simulateGQA() {
    const numQ = parseInt(document.getElementById("gqa-num-q").value);
    const numKV = parseInt(document.getElementById("gqa-num-kv").value);
    const outBox = document.getElementById("gqa-output-container");
    outBox.style.display = "block";
    outBox.innerHTML = `<div class="placeholder-text">Simulating Grouped-Query Attention forward pass...</div>`;

    try {
        const res = await fetch("/api/variants/gqa", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                seq_len: 8,
                num_q_heads: numQ,
                num_kv_heads: numKV,
                d_model: 64
            })
        });
        const data = await res.json();

        let groupingHtml = `<div class="grid-2col mt-3">`;
        data.head_grouping_map.forEach(g => {
            groupingHtml += `
                <div class="audit-item">
                    <span class="step-badge">KV Head ${g.kv_head_id}</span>
                    <p class="audit-text mt-1">Shared by Query Heads: <strong>[${g.associated_query_heads.join(", ")}]</strong></p>
                </div>
            `;
        });
        groupingHtml += `</div>`;

        outBox.innerHTML = `
            <div class="results-box">
                <div class="card-header">
                    <h4>${escapeHtml(data.variant_name)} Execution Summary</h4>
                    <span class="badge-tag">${data.kv_cache_compression_ratio}x KV Compression</span>
                </div>
                <div class="grid-3col">
                    <div class="proof-card">
                        <span class="metric-pill">Query Shape</span>
                        <div class="math-code">[${data.q_shape.join(", ")}]</div>
                    </div>
                    <div class="proof-card">
                        <span class="metric-pill">Compressed KV Shape</span>
                        <div class="math-code">[${data.kv_shape.join(", ")}]</div>
                    </div>
                    <div class="proof-card">
                        <span class="metric-pill">Expanded KV Shape</span>
                        <div class="math-code">[${data.kv_expanded_shape.join(", ")}]</div>
                    </div>
                </div>
                <h4 class="mt-3">Head Grouping Architecture</h4>
                ${groupingHtml}
            </div>
        `;
    } catch (e) {
        outBox.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

async function simulateSlidingWindow() {
    const seqLen = parseInt(document.getElementById("sw-seq-len").value);
    const winSize = parseInt(document.getElementById("sw-window-size").value);
    const outBox = document.getElementById("sw-output-container");
    outBox.style.display = "block";
    outBox.innerHTML = `<div class="placeholder-text">Generating Band-Diagonal Sparse Mask...</div>`;

    try {
        const res = await fetch("/api/variants/sliding-window", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ seq_len: seqLen, window_size: winSize, d_model: 32 })
        });
        const data = await res.json();

        const dummyTokens = Array.from({ length: seqLen }, (_, i) => `T${i}`);
        let heatmapHtml = `<div class="heatmap-container">`;
        heatmapHtml += `<table class="heatmap-table"><tbody>`;
        for (let r = 0; r < seqLen; r++) {
            heatmapHtml += `<tr><th>T${r}</th>`;
            for (let c = 0; c < seqLen; c++) {
                const isActive = data.mask_pattern[r][c] === 1;
                const bg = isActive ? "rgba(56, 189, 248, 0.8)" : "rgba(17, 24, 39, 0.4)";
                heatmapHtml += `<td class="heatmap-cell" style="background: ${bg}; color: #fff;">${isActive ? '1' : '0'}</td>`;
            }
            heatmapHtml += `</tr>`;
        }
        heatmapHtml += `</tbody></table></div>`;

        outBox.innerHTML = `
            <div class="results-box">
                <div class="card-header">
                    <h4>Band-Diagonal Attention Mask (Sparsity: ${data.sparsity_percentage}%)</h4>
                    <span class="badge-tag">${data.active_connections} / ${data.total_possible_connections} Active Slots</span>
                </div>
                <p class="audit-text">${escapeHtml(data.theoretical_complexity)}</p>
                ${heatmapHtml}
            </div>
        `;
    } catch (e) {
        outBox.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

async function simulateOnlineSoftmax() {
    const seqLen = parseInt(document.getElementById("fa-seq-len").value);
    const blockSize = parseInt(document.getElementById("fa-block-size").value);
    const outBox = document.getElementById("fa-output-container");
    outBox.style.display = "block";
    outBox.innerHTML = `<div class="placeholder-text">Simulating Online Softmax block iteration...</div>`;

    try {
        const res = await fetch("/api/variants/online-softmax", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ seq_len: seqLen, block_size: blockSize, d_model: 16 })
        });
        const data = await res.json();

        let stepsHtml = data.block_steps.map(s => `
            <div class="audit-item">
                <span class="step-badge">Tile Block ${s.block_idx} (${s.key_range})</span>
                <p class="audit-text mt-1">
                    Running Maximum m<sub>i</sub>: <code>${s.running_max_sample.toFixed(4)}</code> | 
                    Running Sum l<sub>i</sub>: <code>${s.running_sum_sample.toFixed(4)}</code>
                </p>
            </div>
        `).join("");

        outBox.innerHTML = `
            <div class="results-box">
                <div class="card-header">
                    <h4>Online Softmax Step Audit (${data.num_blocks} SRAM Blocks)</h4>
                    <span class="badge-tag text-success">&check; Exact Output Match (Max Diff: ${data.max_absolute_error.toExponential(2)})</span>
                </div>
                <p class="audit-text">${escapeHtml(data.memory_saving_insight)}</p>
                <div class="step-accordion mt-3">
                    ${stepsHtml}
                </div>
            </div>
        `;
    } catch (e) {
        outBox.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

// ==========================================================================
// 6. KV Cache Memory Calculator
// ==========================================================================
async function updateKVCalc() {
    const contextLen = parseInt(document.getElementById("kv-context-len").value);
    const batchSize = parseInt(document.getElementById("kv-batch-size").value);
    const layers = parseInt(document.getElementById("kv-layers").value);
    const qHeads = parseInt(document.getElementById("kv-q-heads").value);
    const kvHeads = parseInt(document.getElementById("kv-kv-heads").value);
    const headDim = parseInt(document.getElementById("kv-head-dim").value);

    document.getElementById("label-context-len").innerText = contextLen.toLocaleString();
    document.getElementById("label-batch-size").innerText = batchSize.toLocaleString();

    try {
        const res = await fetch("/api/kv-cache/calculate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                batch_size: batchSize,
                context_length: contextLen,
                num_layers: layers,
                num_q_heads: qHeads,
                num_kv_heads: kvHeads,
                head_dim: headDim,
                bytes_per_param: 2
            })
        });
        const data = await res.json();

        document.getElementById("val-mha-gb").innerText = `${data.mha.gb} GB`;
        document.getElementById("val-gqa-gb").innerText = `${data.gqa.gb} GB`;
        document.getElementById("val-gqa-saved").innerText = `${data.gqa.vram_saved_gb} GB Saved (${data.gqa.reduction_factor})`;
        document.getElementById("val-mqa-gb").innerText = `${data.mqa.gb} GB`;
    } catch (e) {
        console.warn("KV Cache calc error:", e);
    }
}

// ==========================================================================
// 7. Benchmark & Knowledge Quiz
// ==========================================================================
async function runBenchmark() {
    const container = document.getElementById("benchmark-results-container");
    container.innerHTML = `<div class="placeholder-text">Running timing loops across sequence lengths [64, 128, 256, 512, 1024]...</div>`;

    try {
        const res = await fetch("/api/benchmark/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                sequence_lengths: [64, 128, 256, 512, 1024],
                d_model: 64
            })
        });
        const data = await res.json();

        let tableRows = data.benchmark_data.map(row => {
            const speedup = (row.standard_attention_ms / (row.sliding_window_ms + 1e-6)).toFixed(1);
            return `
                <tr>
                    <td><strong>N = ${row.seq_len}</strong></td>
                    <td>${row.standard_attention_ms.toFixed(2)} ms</td>
                    <td style="color: var(--accent-cyan);">${row.sliding_window_ms.toFixed(2)} ms (${speedup}x faster)</td>
                    <td style="color: var(--accent-emerald);">${row.gqa_ms.toFixed(2)} ms</td>
                    <td>${(row.theoretical_flops / 1e6).toFixed(2)} MFLOPs</td>
                    <td>${row.attention_matrix_size_kb} KB</td>
                </tr>
            `;
        }).join("");

        container.innerHTML = `
            <div class="table-responsive">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Sequence Length (N)</th>
                            <th>Standard Attention (O(N²))</th>
                            <th>Sliding Window (W=32)</th>
                            <th>Grouped-Query (GQA 4:1)</th>
                            <th>Theoretical FLOPs</th>
                            <th>Matrix RAM Size</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${tableRows}
                    </tbody>
                </table>
            </div>
            <p class="audit-text mt-3" style="color: var(--accent-emerald);">&check; ${escapeHtml(data.conclusion)}</p>
        `;
    } catch (e) {
        container.innerHTML = `<div class="placeholder-text text-danger">Error: ${e.message}</div>`;
    }
}

function initQuiz() {
    const quizData = [
        {
            q: "1. Why must the dot products Q · K^T be scaled by 1 / √d_k in scaled dot-product attention?",
            options: [
                "To reduce the number of matrix multiplication operations from O(N^2) to O(N).",
                "Because for unit variance inputs, the dot product variance equals d_k, pushing softmax into saturated regions with vanishing gradients.",
                "To ensure that Key and Value matrices have matching inner dimensions.",
                "To force the attention matrix to become symmetric."
            ],
            correct: 1,
            explanation: "As d_k grows large, dot products grow in magnitude proportionally with d_k. Unscaled logits cause softmax to peak near 1.0, where its derivative is near 0.0."
        },
        {
            q: "2. What is the fundamental structural difference between Self-Attention and Cross-Attention?",
            options: [
                "Self-attention uses convolution, while cross-attention uses dot products.",
                "In self-attention, Q, K, V all come from the same sequence (producing a square matrix); in cross-attention, Q comes from the decoder and K, V come from the encoder (producing a rectangular matrix).",
                "Cross-attention cannot be parallelized on GPUs.",
                "Cross-attention uses Multi-Query Attention exclusively."
            ],
            correct: 1,
            explanation: "Cross-attention bridges two separate sequences: target tokens (queries) attend to source context tokens (keys/values)."
        },
        {
            q: "3. Which modern attention variant is used in Llama 3 and Mistral 7B to optimize inference memory?",
            options: [
                "Grouped-Query Attention (GQA), where multiple Query heads share a smaller number of Key-Value heads.",
                "Standard Multi-Head Attention with 1:1 KV head matching.",
                "Additive Attention (Bahdanau attention).",
                "Recurrent Hopfield Attention."
            ],
            correct: 0,
            explanation: "GQA groups Query heads (e.g. 32 Q heads sharing 8 KV heads in Llama 3 8B, a 4:1 ratio), slashing KV cache memory by 75% with zero quality degradation."
        },
        {
            q: "4. How does FlashAttention achieve 2-4x wall-clock speedup without approximating attention weights?",
            options: [
                "It uses 4-bit integer quantization on all weights.",
                "It restricts all sentences to fewer than 512 tokens.",
                "It computes exact attention in SRAM tiles using the Online Softmax algorithm, avoiding reading/writing the N x N attention matrix to slow GPU HBM.",
                "It drops 50% of attention heads randomly."
            ],
            correct: 2,
            explanation: "FlashAttention is IO-aware: it computes tiled blocks in on-chip SRAM with online running maximums, avoiding expensive memory round-trips."
        },
        {
            q: "5. In causal autoregressive attention (e.g. GPT, Llama decoder), what values are placed in the upper triangle of the mask M before softmax?",
            options: [
                "0.0",
                "+1.0",
                "-1e9 (or -∞)",
                "The mean attention score of the sentence"
            ],
            correct: 2,
            explanation: "Upper-triangular positions represent future tokens. Setting them to -1e9 causes exp(-1e9) ≈ 0.0 in softmax, preventing tokens from attending to the future."
        }
    ];

    const container = document.getElementById("quiz-container");
    container.innerHTML = quizData.map((item, qIdx) => `
        <div class="quiz-card" id="quiz-card-${qIdx}">
            <div class="quiz-question">${escapeHtml(item.q)}</div>
            <div class="quiz-options">
                ${item.options.map((opt, optIdx) => `
                    <button class="quiz-opt" onclick="answerQuiz(${qIdx}, ${optIdx}, ${item.correct}, '${escapeHtml(item.explanation)}')">
                        ${escapeHtml(opt)}
                    </button>
                `).join("")}
            </div>
            <div class="quiz-feedback mt-2" id="quiz-feedback-${qIdx}" style="display: none;"></div>
        </div>
    `).join("");
}

function answerQuiz(qIdx, selectedIdx, correctIdx, explanation) {
    const card = document.getElementById(`quiz-card-${qIdx}`);
    const buttons = card.querySelectorAll(".quiz-opt");
    const feedback = document.getElementById(`quiz-feedback-${qIdx}`);

    buttons.forEach((btn, idx) => {
        btn.disabled = true;
        if (idx === correctIdx) {
            btn.classList.add("correct");
        } else if (idx === selectedIdx) {
            btn.classList.add("wrong");
        }
    });

    feedback.style.display = "block";
    if (selectedIdx === correctIdx) {
        feedback.innerHTML = `<span class="text-success">&check; Correct!</span> <span class="audit-text">${explanation}</span>`;
    } else {
        feedback.innerHTML = `<span class="text-danger">&cross; Incorrect.</span> <span class="audit-text">${explanation}</span>`;
    }
}

function escapeHtml(str) {
    if (!str) return "";
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}
