<div align="center">

# open_solved_jepa

**Unofficial Reproduction (`V0`) & Iterated Architecture (`V1`) of *"I Have Solved JEPA / Platonic INTACT"***

<p>
  <a href="https://vanwayplus.github.io/open_solved_jepa/"><img src="assets/badges/blog.svg" height="24" alt="Project Blog (GitHub Pages)"></a>
  <a href="https://x.com/Evanwwwwei"><img src="assets/badges/author_x.svg" height="24" alt="Repro Author X (@Evanwwwwei)"></a>
  <a href="https://x.com/DavidSunok47"><img src="assets/badges/orig_x.svg" height="24" alt="Original X Post (@DavidSunok47)"></a>
  <a href="https://x.com/HaoZhang623"><img src="assets/badges/thread_x.svg" height="24" alt="Follow-up X Thread (@HaoZhang623)"></a>
</p>
<p>
  <a href="docs/TECHNICAL_REPORT.md"><img src="assets/badges/report_en.svg" height="24" alt="English Technical Report"></a>
  <a href="docs/FAQ_CN.md"><img src="assets/badges/faq_cn.svg" height="24" alt="中文大白话解读 & FAQ"></a>
  <a href="results/"><img src="assets/badges/benchmarks.svg" height="24" alt="Benchmark JSONs"></a>
</p>

</div>

> [!IMPORTANT]
> **Unofficial Reproduction & Iteration Disclaimer (非官方复现与迭代声明)**:
> - **EN**: This repository is **NOT the original author's official code release** and is unaffiliated with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). Following the viral Dec 13, 2026 X post (*"I have completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."* — see [@DavidSunok47](https://x.com/DavidSunok47) and quote thread [@HaoZhang623](https://x.com/HaoZhang623)), for which official code/paper have not yet been published, **`V0` (`src/`) is our independent reconstruction** from leaked plots and the author's prior open-source [SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives, and **`V1` (`v1_iterated/`) is our own open architectural iteration** adding `SigLIP-ViT` dense patch grounding and 4-step Flow Matching—benchmarked head-to-head on the recognized **40-task `LIBERO`** suite and realistic diagnostic stress tests.
> - **中文**：本仓库**不是原作者官方开源版本**。其中 **`V0`（`src/`）** 是根据流传实验图与作者过往开源的 `SADL` / `INTACT-JEPA` 组件逆向重建的猜测原版；**`V1`（`v1_iterated/`）** 是我们在此基础上自主迭代的新版本（加入 `SigLIP-ViT` 密集视觉接地 + 4 步流匹配），并在公认标准基准 **40 任务 `LIBERO`** 与多项真实反例测试上给出 V0 vs. V1 vs. 学术界公认 Baseline 的同台对照。

---

## Contents / 目录

1. [Standard Benchmark: `V0` vs. `V1` vs. Published Baselines (40-Task `LIBERO`)](#1-standard-benchmark-v0-vs-v1-vs-published-baselines-40-task-libero)
2. [`V0` — Reconstructed Original (*"Platonic INTACT"* / `siglip_cka_delta_hybrid`)](#2-v0--reconstructed-original-platonic-intact--siglip_cka_delta_hybrid)
   - [Core Mechanism & Alignment Architecture](#21-core-mechanism--alignment-architecture)
   - [Live 3D MuJoCo Demonstrations](#22-live-3d-mujoco-demonstrations)
   - [V0 Internal Ablation & Three Hard Structural Limitations](#23-v0-internal-ablation--three-hard-structural-limitations)
3. [`V1` — Our Iterated Version (`SigLIP-ViT` Patch Grounding + 4-Step Flow Matching)](#3-v1--our-iterated-version-siglip-vit-patch-grounding--4-step-flow-matching)
   - [What Changed from `V0` to `V1`](#31-what-changed-from-v0-to-v1)
   - [Diagnostic Breakthroughs (`2.0x` Fruit Table, `72.2%` Zero-Shot Peach, `90%` Dual-Tray Flow)](#32-diagnostic-breakthroughs-20x-fruit-table-722-zero-shot-peach-90-dual-tray-flow)
   - [Honest Trade-Off Analysis & `V2` Roadmap](#33-honest-trade-off-analysis--v2-roadmap)
4. [Repository Structure & Quick Start (Run `V0` or `V1`)](#4-repository-structure--quick-start-run-v0-or-v1)
5. [Citation & License](#5-citation--license)

---

## 1. Standard Benchmark: `V0` vs. `V1` vs. Published Baselines (40-Task `LIBERO`)

To ground our evaluation in a **widely recognized academic benchmark** (rather than self-designed tests alone), we benchmark both **`V0` (Reconstructed Original)** and **`V1` (Our Iterated Version)** across all **4 official `LIBERO` suites (40 tasks, held-out evaluation rollouts)** alongside published paper baselines (`Diffusion Policy`, `Octo`, `OpenVLA`, `π0`, `OpenVLA-OFT`) and our controlled diagnostic stress tests.

<p align="center">
  <img src="assets/10_v0_vs_v1_benchmark.png" width="100%" alt="V0 vs V1 vs Published LIBERO Baselines and Diagnostic Stress Tests">
</p>

### 1.1 Official 40-Task `LIBERO` Closed-Loop Comparison

| Model / Version | Category | Params | Isolated Latency | `LIBERO-Spatial` | `LIBERO-Object` | `LIBERO-Goal` | `LIBERO-10` (Long) | **40-Task Macro Avg** |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenVLA-OFT`** *(published ref)* | 7B VLA + Parallel Decoding | 7B | ~25–40 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| **`π0 / π0.5`** *(published ref)* | 3B VLM + Flow Matching | ~3B | ~50–100 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| **`OpenVLA`** *(published ref)* | 7B Autoregressive VLA | 7B | ~150–200 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| **`Octo`** *(published ref)* | Diffusion Policy Transformer | 93M | ~15–25 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| **`Diffusion Policy`** *(published ref)* | Scratch Diffusion Baseline | ~25M | ~40–60 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0`: Reconstructed Original** (`Platonic INTACT`, `src/`) | Scratch ResNet-18 + $\Delta z$ CKA + 1-Step MLP | ~24M | **`1.83 ms`** (`545 Hz`) | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V1`: Iterated (Balanced Config)** (`v1_iterated/`) | + Frozen `SigLIP-ViT-B` Patch + 4-Step Flow | ~27M *(+86M frozen ViT)* | **`8.07 ms`** (`124 Hz`) | 53.3% | 46.7% | **53.3%** *(56.7% stoch.)* | 6.7% | **40.0%** *(40.8% stoch.)* |
| *`V1` Ablation (`prev_drop=0.5`, multimodal flow)* | *Same V1 w/ heavy `prev_a` dropout* | ~27M *(+86M frozen ViT)* | ~8.1 ms | **70.0%** *(+6.7%)* | 6.7% *(t=0 ambiguity)* | **60.0%** *(+6.7%)* | **23.3%** *(+6.6%)* | 40.0% |

### 1.2 Head-to-Head `V0` vs. `V1` Across Representation, Grounding, and Multi-Modal Diagnostics

| Dimension | Benchmark / Metric | `V0` (Reconstructed Original) | `V1` (Our Iterated Version) | Delta (`V1 - V0`) |
| --- | --- | :---: | :---: | :---: |
| **Inference Speed** | Isolated Single-GPU Step Latency (H200) | **`1.83 ms`** (`545 Hz`) | **`8.07 ms`** (`124 Hz`) | `+6.24 ms` *(still ~18x faster than 7B VLA)* |
| **JEPA Alignment** | Held-Out Physical Tangent Cosine (`val_cos`) | 0.738 | **0.773** *(val-loader `0.831`)* | **`+0.035`** |
| **JEPA Alignment** | Held-Out Physical Tangent `Linear CKA` | 0.723 | **0.756** *(val-loader `0.816`)* | **`+0.033`** |
| **Retrieval** | 40-Task Instruction Retrieval `R@1` (All / Goal) | 91.9% / 100.0% | **93.8% / 100.0%** | **`+1.9 pp`** |
| **Manifold Health** | Encoder / Projector Effective Rank | 26.3 / 2.13 | **99.4 / 56.3** | **`3.8x` / `26.4x`** *(collapse eliminated)* |
| **Open-World Grounding** | Kitchen Fruit Table ID (`Apple/Banana/Orange`, 54 eps) | 33.3% *(42.6% wrong)* | **68.5%** *(11.1% wrong)* | **`+35.2 pp` (`2.06x`)** |
| **Zero-Shot Novel Object** | `"pick up the peach"` on `{Peach, Apple, Banana}` (0 Peach demos!) | 38.9% *(55.6% wrong)* | **72.2%** *(22.2% wrong)* | **`+33.3 pp` (wrong picks `-2.5x`)** |
| **Visual Clutter** | `"pick up the apple"` on `{Apple, Red Ceramic Mug, Banana}` | 22.2% *(66.7% wrong)* | **44.4%** *(38.9% wrong)* | **`+22.2 pp` (`2.00x`)** |
| **Multi-Modal Flow** | Pillar-Free Dual-Tray Placement (Diagnostic Task B) | 10.0% *(+GRU: 0.0%)* | **90.0%** *(L:4 / R:5)* | **`+80.0 pp` (`9.0x`)** |

> **Key Takeaway**: `V1` **massively outperforms `V0`** on representation health (`26.4x` rank, higher `val_cos`/`CKA`/`R@1`), open-world zero-shot object grounding (`72.2%` unseen Peach, `2.0x` under Red Mug clutter), and multi-modal symmetry breaking (`90%` vs `10%`), while running at **`8.07 ms` (`124 Hz`)**. However, under the strict low-data regime of **20 demos/task & 3,000 steps** on 40-task `LIBERO`, `V0`'s 1-step deterministic L1 actor (`51.7%`) remains more sample-efficient than `V1`'s 35-D Flow Matching velocity field (`40.0%`), and **both remain far behind pretrained VLAs (`75%–97%`) and memoryless on `LIBERO-10`**.

---

## 2. `V0` — Reconstructed Original (*"Platonic INTACT"* / `siglip_cka_delta_hybrid`)

### 2.1 Core Mechanism & Alignment Architecture

<p align="center">
  <img src="assets/00_architecture_alignment.png" width="100%" alt="V0 Architecture & Tangent-Space Alignment Pipeline">
</p>

In raw `SigLIP` text space, antonym commands (`"open the drawer"` vs. `"close the drawer"`) share **`+0.953` cosine similarity** because `>95%` of the embedding energy comes from static nouns. Pulling static JEPA states $z_t$ toward sentence vectors (**Static Frame/Endpoint Alignment**) collapses multi-object geometry (`6.7%` on `LIBERO-Object`) and yields **`0.0%` action reversal**.

Instead, `V0` (`platonic_intact`) keeps the visual-motor latent manifold $\mathcal{M}_z$ pure (`SADL + SIGReg` + `ARPredictor` + `IntentActionActor`, with stop-gradient $\mathrm{sg}(z_t)$ blocking static text collapse) and aligns language solely to the **physical state displacement** $\Delta z_t = z_{t+\tau} - z_t \in T_{z_t}\mathcal{M}_z$:

1. **Orthogonal SigLIP Decomposition**: split frozen `SigLIP` $e(u)$ into a **761-D object/spatial locus** $e_{\mathrm{locus}}(u) = (I - \Pi_{\mathcal{A}})e(u)$ and a **bias-free odd-symmetric polarity & tempo fiber** $v_{\mathrm{dir}}(u)$.
2. **Fiber-Linear Tangent-Bundle Morphism**:

$$\hat{m}_t(z_t, u) = \gamma_{\mathrm{tempo}}(u)\cdot J_\psi\big(\mathrm{sg}(z_t),\, e_{\mathrm{locus}}(u)\big)\,v_{\mathrm{dir}}(u)$$

3. **Zero-Search `1.8 ms` Execution**: feed $\hat{m}_t$ directly into the 4-slot `IntentActionActor` $G([z_t, \hat{m}_t, z_t \odot \hat{m}_t, A(a_{t-1})])$ trained with `Linear CKA + Cosine + Norm + Pairwise Delta` hybrid tangent loss.

### 2.2 Live 3D MuJoCo Demonstrations

- **1. Pixel-Identical Starting Room (`L1 = 0.000`) $\rightarrow$ 3 Divergent 3D Trajectories from Pure Text** (`LIBERO-Goal`, `R@1 = 100.0%`)
<p align="center"><img src="assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Same Room 3 Fates"></p>

- **2. Zero-Shot Unseen Conversational Adverb Speed Control (`2.04` $\rightarrow$ `3.57` $\rightarrow$ `8.95 cm/s`, `4.39x` scaling)**
<p align="center"><img src="assets/04_demo2_voice_speed_control.gif" width="96%" alt="Unseen Adverb Speed Control"></p>

- **3. Live In-Flight Counterfactual Motor Reversal (`Push` $\rightarrow$ Unseen `Pull Back`)**
<p align="center"><img src="assets/05_demo3_counterfactual_reversal.gif" width="52%" alt="Live Counterfactual Reversal"></p>

- **4. Dual-Arm White-Table Red-Block Handoff: Mid-Air Yank Recovery (`30%`) vs. Duplicate-Block Clutter Failure (`0.0%`)**
<p align="center"><img src="assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Limit"></p>

### 2.3 V0 Internal Ablation & Three Hard Structural Limitations

<p align="center">
  <img src="assets/01_cover_same_style_card.png" width="100%" alt="V0 1:1 Scorecard Reproduction">
</p>
<p align="center">
  <img src="assets/02_three_panel_benchmark.png" width="100%" alt="V0 3-Panel Quantitative Benchmark">
</p>

| V0 Internal Ablation (40 `LIBERO` Tasks) | `Visual-Goal INTACT` *(25-Step Image Oracle)* | `Static Frame/Endpoint Align` | **`V0` `Platonic INTACT`** ($\Delta z \in T_z\mathcal{M}_z$) |
| --- | :---: | :---: | :---: |
| `LIBERO-Spatial` / `Object` / `Goal` / `10` | 40.0% / 40.0% / **56.7%** / 16.7% | 36.7% / 6.7% / 20.0% / 6.7% | **63.3%** / **73.3%** / 53.3% / **16.7%** |
| **40-Task Macro SR** / `val_cos` / `CKA` | 38.3% / 0.393 / 0.279 | 17.5% / 0.274 / 0.237 | **51.7%** (`2.95x`) / **0.738** / **0.723** |
| Counterfactual Motor Reversal (180 pairs) | — | 0.0% *(cos `+0.999`)* | **66.7%** *(0% on `Open/Close`)* |

**Three Hard Structural Limitations of `V0`**:
1. **Memoryless Markov Bottleneck (`16.7%` on `LIBERO-10`)**: $\hat{m}_t(z_t, u)$ has no task-history state; multi-subgoal instructions and self-occluded multi-turn tasks (e.g., 3-turn bottle-cap unscrewing = `0%`) fail immediately.
2. **Deterministic Mode-Averaging (`10%` on Dual-Tray Placement)**: A deterministic unimodal MLP averages symmetric valid trajectories into dead zones between targets; adding GRU memory alone (`0%`) cannot break multi-modal symmetry.
3. **No Open-World Visual Grounding (`0%` Bimanual Clutter, `22.2%` Red Mug Clutter)**: Training a narrow-domain ResNet-18 from scratch leaves no open-vocabulary object grounding for unseen objects or visually similar distractors.

---

## 3. `V1` — Our Iterated Version (`SigLIP-ViT` Patch Grounding + 4-Step Flow Matching)

### 3.1 What Changed from `V0` to `V1`

Implemented in [`v1_iterated/`](v1_iterated/), **`V1` (`PlatonicINTACTv1`)** directly targets Limitations #2 and #3 while keeping closed-loop latency under `10 ms` (`8.07 ms`, `124 Hz`):

| Component | `V0` (Reconstructed Original, `src/`) | `V1` (Our Iterated Version, `v1_iterated/`) | Purpose |
| --- | --- | --- | --- |
| **Visual Grounding** | Scratch `ResNet-18 + SpatialSoftmax` only; text enters only via global tangent head | + **Frozen `SigLIP-ViT-B` MaskCLIP `14×14` Dense Patch Grounder** (`V → out_proj → +MLP(LN)`, `~0.93` pooler alignment) + language-to-patch cross-attention & 2D centroid `(u_obj, v_obj)` | Zero-shot open-world object localization & clutter disambiguation |
| **Tangent & Action Head** | Deterministic 1-step Gaussian+L1 `IntentActionActor` | **4-Step OT-CFM `TangentFlowHead` (256-D)** + **4-Step OT-CFM `ActionFlowHead` (35-D)** | Multi-modal distribution modeling (`L/R` symmetry breaking) without slow 50-step diffusion |
| **Manifold Purity** | Text blocked from $z_t$ via $\mathrm{sg}(z_t)$ | Physical manifold (`m_local`, `m_goal`, `m_rev`) kept strictly `g_vis = 0` (`g_zero`), fusing `g_vis` exclusively in the language branch | Prevents text-shortcut collapse on randomized layouts (`EffRank: 2.13 → 56.3`) |

### 3.2 Diagnostic Breakthroughs (`2.0x` Fruit Table, `72.2%` Zero-Shot Peach, `90%` Dual-Tray Flow)

In our controlled 3D MuJoCo **Kitchen Fruit Table** benchmark ([`v1_iterated/fruit_table_v0_vs_v1.py`](v1_iterated/fruit_table_v0_vs_v1.py)), BOTH `V0` and `V1` are trained on the **exact same 180 demos containing ONLY `{Apple, Banana, Orange}`** (ZERO Peach demos, ZERO Red Mug demos) and evaluated across all 6 spatial permutations × 3 held-out seeds (`90` rollouts each):

<p align="center">
  <img src="assets/11_v0_vs_v1_fruit_ood.gif" width="100%" alt="V0 vs V1 Live 3D MuJoCo Zero-Shot Peach and Red Mug Clutter Comparison">
</p>

- **Zero-Shot Unseen Peach (`"pick up the peach"` on `{Peach, Apple, Banana}`)**: `V0` grabs the wrong fruit (`55.6%` wrong picks, `38.9%` SR); `V1`'s frozen `SigLIP-ViT` MaskCLIP crosshair locks straight onto the unseen pink peach and lifts it **`72.2%`** of the time (`wrong picks` cut `2.5x` to `22.2%`).
- **Visually Similar Red Ceramic Mug Clutter (`"pick up the apple"`)**: `V0` collapses to `22.2%` (`66.7%` wrong picks); `V1` doubles success to **`44.4%`** while cutting wrong picks nearly in half.
- **Pillar-Free Dual-Tray Multi-Modal Flow Matching**: Replacing deterministic regression (`10%`) / `+GRU` (`0%`) with 4-step Flow Matching boosts placement to **`90.0%`** with natural balanced branching (`L:4 / R:5`).

### 3.3 Honest Trade-Off Analysis & `V2` Roadmap

Our 40-task `LIBERO` evaluation also exposes two genuine engineering trade-offs in `V1` that we report transparently:
1. **Flow Matching Sample Efficiency (`40.0%` vs. `V0 51.7%` at 20 demos/task, 3,000 steps)**: While `V1` beats `V0` on `val_cos` (`0.773` vs `0.738`), `CKA` (`0.756` vs `0.723`), `R@1` (`93.8%` vs `91.9%`), and `EffRank` (`56.3` vs `2.13`)—and our `prev_drop=0.5` ablation beats `V0` by `+6.7 pp` on `Spatial` (`70.0%`), `Goal` (`60.0%`), and `LIBERO-10` (`23.3%`)—a 35-D Flow Matching velocity field needs **more gradient steps & demonstrations** than a 1-step L1 MLP to maintain tight closed-loop precision across all 40 tasks simultaneously, and coarse `14×14` ViT patches span only ~1–2 tokens on tiny `3 cm` `LIBERO-Object` grocery cans.
2. **Next Milestone (`V2` — Causal Task Memory)**: Neither `V0` (`16.7%`) nor `V1` (`6.7%–23.3%`) solves multi-stage `LIBERO-10` without causal history memory. Our standalone 3-turn bottle-cap self-occlusion diagnostic already showed `+GRU Memory` lifts `0% → 100%` at `~9 ms` latency—integrating causal `h_{0:t}` memory into `V1`'s tangent & flow backbone is the natural `V2` next step.

---

## 4. Repository Structure & Quick Start (Run `V0` or `V1`)

```text
open_solved_jepa/
├── assets/                          # Architecture diagram, V0/V1 benchmark charts, and 5 live 3D MuJoCo GIFs
├── docs/
│   ├── TECHNICAL_REPORT.md          # Full English mathematical & empirical audit report
│   └── FAQ_CN.md                    # Plain-language Chinese blog/Q&A summary (大白话拆解)
├── results/                         # Raw JSON metrics for BOTH V0 and V1
│   ├── mujoco_closedloop.json       # V0: 40-task LIBERO closed-loop (360 rollouts)
│   ├── offline_eval.json            # V0: alignment, retrieval R@1, 180-pair reversal, adverbs
│   ├── demos_metrics.json           # V0: 3-screen branching, speed scaling, reversal
│   ├── bimanual_metrics.json        # V0: bimanual handoff, mid-air yank & clutter stress test
│   ├── v1_mujoco_closedloop.json    # V1: 40-task LIBERO closed-loop + isolated V0/V1 GPU latency
│   ├── v1_offline_eval.json         # V1: alignment, retrieval R@1, 180-pair reversal, adverbs
│   ├── train_summary_v1.json        # V1: 3,000-step training trajectory & validation summary
│   └── v0_vs_v1_fruit_metrics.json  # Controlled 90-rollout V0 vs. V1 Fruit-Table OOD & Clutter benchmark
├── src/                             # [V0] Reconstructed Original ("Platonic INTACT")
│   ├── cka_losses.py                # Linear CKA, tangent hybrid loss, official SADL + SIGReg wrapper
│   ├── models.py                    # DualViewSpatialEncoder, TangentBundleMorphism, UnifiedPlatonicJEPA
│   ├── dataset.py                   # 4-suite multi-stride LIBERO loader + orthogonal SigLIP subspace
│   ├── train.py                     # V0 trainer (visual_intact, frame_align, platonic_intact)
│   ├── eval_offline.py              # V0 offline evaluation
│   ├── eval_mujoco.py               # V0 live 40-task 3D MuJoCo closed-loop evaluator & GIF recorder
│   ├── bimanual_handoff.py          # 3-camera 14-DoF bimanual handoff + yank + clutter test
│   └── plot_results.py              # V0 benchmark plots
├── v1_iterated/                     # [V1] Our Iterated Version (SigLIP-ViT Patch + 4-Step Flow)
│   ├── models_v1.py                 # SigLIPPatchGrounder (MaskCLIP 14x14), TangentFlowHead, ActionFlowHead
│   ├── train_v1.py                  # V1 40-task LIBERO trainer (~8 min on 1x H200/A100)
│   ├── eval_v1.py                   # V1 offline & live 40-task 3D MuJoCo evaluator
│   ├── fruit_table_v0_vs_v1.py      # Controlled V0 vs. V1 Kitchen Fruit-Table OOD & Clutter benchmark + GIF
│   └── plot_v0_vs_v1.py             # Generates assets/10_v0_vs_v1_benchmark.png from real JSONs
├── index.html                       # Bilingual GitHub Pages project blog
└── requirements.txt
```

### Quick Start

```bash
pip install -r requirements.txt
git clone https://github.com/zju3dv/SADL.git third_party/SADL

# --- Run V0 (Reconstructed Original "Platonic INTACT") ---
python src/train.py --modes visual_intact,frame_align,platonic_intact --steps 2200 --batch-size 128
python src/eval_offline.py
MUJOCO_GL=egl python src/eval_mujoco.py --episodes-per-task 3
MUJOCO_GL=egl python src/bimanual_handoff.py

# --- Run V1 (Our Iterated Version: SigLIP-ViT Patch Grounding + 4-Step Flow Matching) ---
python v1_iterated/train_v1.py --steps 3000 --batch-size 128 --out-dir ./runs_v1
python v1_iterated/eval_v1.py --ckpt ./runs_v1/platonic_intact_v1.pt --mode offline --out-file results/v1_offline_eval.json
MUJOCO_GL=egl python v1_iterated/eval_v1.py --ckpt ./runs_v1/platonic_intact_v1.pt --mode mujoco --episodes-per-task 3 --out-file results/v1_mujoco_closedloop.json

# --- Run Controlled V0 vs. V1 Kitchen Fruit-Table Zero-Shot OOD & Clutter Benchmark ---
MUJOCO_GL=egl python v1_iterated/fruit_table_v0_vs_v1.py --out-dir ./results
python v1_iterated/plot_v0_vs_v1.py
```

---

## 5. Citation & License

If you find this open reproduction (`V0`), architectural iteration (`V1`), empirical audit, or stress-test codebase helpful, please cite this repository alongside the foundational open-source `INTACT` and `SADL` works:

```bibtex
@misc{opensolvedjepa2026,
  title        = {{open\_solved\_jepa}: An Unofficial 40-Task Reproduction (V0) and SigLIP-Patch Flow Iteration (V1) of Tangent-Bundle Language Grounding for JEPA Action World Models},
  author       = {{open\_solved\_jepa Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/vanwayplus/open_solved_jepa}}
}

@misc{sun2026intact,
  title         = {{INTACT}: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author        = {Sun, Junhan and Zhao, Hao and Zhang, Guofeng},
  year          = {2026},
  eprint        = {2607.26056},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.26056}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
             Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
             Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}
```

**License**: MIT License. Built on top of MIT-licensed [zju3dv/SADL](https://github.com/zju3dv/SADL), [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
