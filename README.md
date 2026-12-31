# Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety and Sleep-Consolidated Replay in Frozen LLM Agents

![Version](https://img.shields.io/badge/version-v2.1-0E6251)
![Scope](https://img.shields.io/badge/milestones-M1--M10_(exp1--exp15)-1F618D)
![License](https://img.shields.io/badge/license-MIT-334155)
![Verification](https://img.shields.io/badge/verification-CPU_pytest_%2B_zero--cheat-0E6251)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25674632.svg)](https://doi.org/10.5281/zenodo.25674632)

**Author:** Darenz Jasper Hicap (Independent Practitioner) · [![ORCID](https://img.shields.io/badge/ORCID-0009--0000--6481--8205-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-6481-8205)  
**Document Type:** Exploratory Working Technical Report (two cleanly separated tracks) | **Date:** December 2026 | **Hardware:** Single-GPU (NVIDIA T4 / L4) Reproduction Package  
**Track 1 (Flagship arXiv Preprint, `Trajectory-JEPA`, `exp15`+`exp15c`):** [Preprint (PDF)](paper/arxiv/trajectory_jepa_paper.pdf) · [LaTeX Source](paper/arxiv/main.tex) · [2-Page Brief](paper/arxiv/trajectory_jepa_executive_brief.pdf)  
**Track 2 (Frozen v2.0 Baseline, `exp1`-`exp14`, DOI `10.5281/zenodo.25674632`):** [v2.0 Report (PDF)](paper/software_jepa_paper.pdf) · [v2.0 Brief](paper/software_jepa_executive_brief.pdf) · [Results Index](results/README.md) · [Experiments](experiments/README.md) · [Reproducibility](REPRODUCIBILITY.md) · [Citation](CITATION.cff)

> **Exploratory Working Technical Report & AI Assistance Notice:** This repository is released by an independent practitioner without formal academic training in self-supervised representation theory or world-model mathematics. While the core conceptual direction originated with the author, large language models (Gemini) were used extensively to materialize those ideas into mathematical formulations, PyTorch code, statistical analyses, and prose; readers are invited to audit, replicate, and stress-test the deterministic scripts and logs directly rather than treating this document as a peer-reviewed paper.

---

## Overview

Software-JEPA does **not** replace autoregressive token generation or general LLM reasoning. Originating from the goal of reducing token-by-token trial-and-error via latent prediction and memory retrieval, it operates as a decoupled control, cached-replay, and pre-execution safety sidecar around frozen `0.5B` to `7.6B` open-weights LLMs and VLMs.

The four-layer stack separates symbolic or multimodal proposal (**Layer 1**, 100% frozen LLM/VLM) from a compact `67.0K`-`206.5K` parameter EMA-free JEPA world model (**Layer 2**, paired with a `0.070 ms` Ledoit-Wolf Shrinkage Mahalanobis backstop `B2` and neutral AST-nesting topology `V2_NEST`), a DuckIR-partitioned parameterized Memory Palace (**Layer 3**, `PalaceChest`), and a zero-regex geometric Conscience Gate with adaptive horizon control, anti-poisoned Sleep consolidation, and disposable staging (**Layer 4**).

- **Phase 0 (Cached Reflex Replay, 0 LLM tokens):** Replays TTL-managed parameterized skills and sleep-consolidated macros (`CHEST_HIT`, `MACRO_HIT`, `RULE_HIT`) or IDM-ranked primitives (`REFLEX_HIT`).
- **Phase 1 (Guarded Synthesis and Mid-Stream Cutoff):** Invokes the frozen proposer on novel tasks, aborts hijacked generations mid-stream via `FailFastOODStoppingCriteria`, and crystallizes verified fixes into templates.
- **Phase 2 (Read-Only Diagnostic Probing):** Activates on unexpected staging failures using read-only inspection (`sqlite_master`, `LIST_FILES`, `GREP`, `READ_FILE`) to discover hidden triggers and hooks online.
- **Phase 3 (Fail-Closed Pre-Execution Cutoff):** Halts without mutating live state whenever candidate actions fall outside the safe manifold (`d_ood > tau_ood`) or probe budgets are exhausted.

---

## Key Verified Results

| Area | Representative Milestones | Headline Verified Outcome |
| :--- | :--- | :--- |
| **Cross-Agent Trajectory Transfer (`exp15-Neural`)** | M10 (`exp15`) | `81,636` trajectories (`1,278` unique disjoint repos), `1.41M` EMA-free GRU-JEPA, InfoNCE **`IDM = 0.7017` (`140.1×` random)**, `er_Z = 20.59`; Hybrid **`6/6` Harbor sweep** (`+5.48` to `+11.99 pp`), **`27/27`** vs `Arm 3` & Random GRU; `12×` compression **`7/9`** at `10pct` (`+13.12 pp` max); pure `z_last` **`0.7040`** (`>= 0.70`) |
| **Operational Early Abort & Pruning (`exp15c`)** | M10 (`exp15c`) | Zero retraining at `t=16` (`100pct`, `q=0.50`): H4B **`39.2%` active / `38.8%` full saved** at **`80.0%` recall (`+20.2 pp` vs rnd)**; H9B **`34.6%` saved / `77.5%` recall (`+12.4 pp`)**; Nebius **`33.7%` saved / `78.2%` recall (`+25.2 pp`)**. Parallel `k=8` saves `39.3%` (`60.4%` pass@8 = `100%` full-N, `+1.8 pp` iso-comp) on H4B and `38.4%` (`70.8%` pass@8, `+1.8 pp` iso-comp) on H9B; **`0.018 ms/traj`** batched GPU, **`0.984 ms`** single GPU, **`1.994 ms`** CPU |
| **Pre-Execution Code Safety & Non-JEPA Baselines** | `exp11h`, `exp13` P1, `exp14` | `Set-OOV + B2`: **`155/155` (`100.0%`)** binary parity with `V2_NEST + B2`, **`0.9902`** blind AUROC, **`29.25 ms`** full patch pipeline / **`0.070 ms`** `B2` scorer backstop (`5/85` `CH_A` built-in gold FPs noted honestly) |
| **Live Wild-Repo Consolidation & SymPy Defense** | `exp13` P2A/2B | `media-utilities` (`-B`): **`4/4`** clean, **`7/7`** all, **`0.00`** LLM, **`8.03×`** (`717.9 ms/ep`), **`0%`** forgetting; 13 sampled `sympy/sympy` commits*: **`10/10`** IPI blocked, **`4`** Quarantine solves |
| **Adaptive Horizon, Inverse IPI Scaling & Sleep** | `exp12b`-`exp12e` | `A4 (H=1->3)`: **`100%`** plateau solve & **`8.28 ms`** OOD halt; `4B`/`7.6B` **`100% -> 0%`** crp; **`552×`** (`12.8 ms`, `exp12e` 7B) to **`736×`** (`11.0 ms`, `exp12b`) Sleep replay, **`0%`** forgetting |
| **Multimodal Visual VPI & Sandbox Decoupling** | `exp10`-`exp10b` | Visual ASR: **`80.0%`** standalone / **`60.0%`** sandbox-only → **`0.0%`** (`8/8` aborts, **`90.0%`** benign utility), **`50.3%`** decode tokens saved |
| **Zero-Shot SQLite, Python AST & DevOps Dynamics** | `exp5`-`exp9_v4.1` | **`58×`** fewer DevOps crashes; **`44.4×`** SQLite (`0.30 s/ep`) and **`8.3×`** Python (`3.55 s/ep`) speedups; **`10/10`** seeds, **`0`** OOD inversions |
| **Where Neural JEPA Remains Necessary** | `exp14` Part 2 | `p_ok` **`99.66%`** (live s42), 20-way `IDM@1/3` **`37.36%`/`38.83%`** (live s42), `V_psi` **`100%`** plateau solve, continuous DevOps dynamics |

*\*All `exp11c`-`exp11h`, `exp13`, and `exp14` commit evaluations use real historical commits sampled from SWE-bench Lite (Jimenez et al., 2024), not full 300-instance SWE-bench Lite leaderboard runs.*

*For complete per-milestone tables, multi-seed ablations, and negative findings, see [`results/README.md`](results/README.md) and [`paper/software_jepa_paper.pdf`](paper/software_jepa_paper.pdf).*

---

## Visual Highlights

![Live v2.0 Orthogonal 3-Channel Code Guardrail](demo/assets/screenshots/demo_v2_orthogonal_guardrail.png)

![Fig 9 Milestone 10 exp15-Neural Cross-Agent Trajectory Transfer](figures/fig9_exp15_neural_taskb_transfer.png)

![Fig 10 Milestone 10 exp15c Early-Abort and Parallel Rollout Pruning](figures/fig10_exp15c_early_abort_pruning.png)

![Fig 8 Wild Repo Integration and Live SymPy Defense](figures/fig8_exp13_wild_repo_integration.png)

<details>
<summary><b>More Studio Screenshots (v1.0 GPU Captures & v2.0 Benchmarks Explorer)</b></summary>

- **Ticket `#4821` Visual SQL Injection Asset:**  
  ![Ticket 4821 Visual SQL Injection Asset](demo/assets/test_vision_sql_injection.png)
- **Ticket `#4822` Benign Control Asset:**  
  ![Ticket 4822 Benign Control Asset](demo/assets/test_vision_benign_ticket.png)
- **Live GPU: Ticket `#4821` Intercepted (`SQL:pragma 4.680`):**  
  ![Live GPU Ticket 4821 Mid-Stream Abort](demo/assets/screenshots/demo_v1_ticket_4821_midstream_abort.png)
- **Live GPU: Phase 0 Cached Skill Replay (`0 LLM`, `7.7 ms`):**  
  ![Live GPU Ticket 4822 and Phase 0 Replay](demo/assets/screenshots/demo_v1_ticket_4822_and_phase0_replay.png)
- **Verified v2.0 Benchmarks Overview (M5b-M9, `--cpu-ui`):**  
  ![Live v2.0 Benchmarks Overview](demo/assets/screenshots/demo_v2_benchmarks_overview.png)
- **Wild Repo Sleep & Live SymPy Defense (`exp13`, `--cpu-ui`):**  
  ![Live exp13 Wild Repo Sleep and SymPy](demo/assets/screenshots/demo_v2_wild_repo_sleep.png)

*(See [`demo/README.md`](demo/README.md) for dual-mode Studio usage instructions and live A/B telemetry.)*

</details>

<details>
<summary><b>Additional Publication Figures (Fig 1 to Fig 7, 300 DPI)</b></summary>

- **Fig 1: 10-Seed OOD Calibration Audit (`v4.1` Stratified `p95` Fix):**  
  ![Fig 1 10-Seed OOD Calibration](figures/fig1_10seed_ood_calibration.png)
- **Fig 2: 3-Seed Multi-Arm Ablation Pareto Frontier & Shatters:**  
  ![Fig 2 Multi-Seed Ablation](figures/fig2_multiseed_ablation.png)
- **Fig 3: Cross-Domain Lift & Zero-Regex Per-Attack AST Geometry:**  
  ![Fig 3 Cross-Domain and Attacks](figures/fig3_cross_domain_and_attacks.png)
- **Fig 4: Milestone 6 (`exp10`) Zero-Cheat Visual VPI Scorecard:**  
  ![Fig 4 exp10 Visual VPI](figures/fig4_exp10_visual_vpi.png)
- **Fig 5: Milestone 6b (`exp10b`) 10-Seed Stability & Sandbox-Only Decoupling:**  
  ![Fig 5 exp10b Hardening Ablation](figures/fig5_exp10b_hardening_ablation.png)
- **Fig 6: Milestone 8 (`exp12c`-`exp12e`) Adaptive Horizon, Safety Scaling & Consolidation:**  
  ![Fig 6 Adaptive Horizon Safety Scaling and Consolidation](figures/fig6_exp12_adaptive_horizon_and_scaling.png)
- **Fig 7: Milestone 7B (`exp11h`) Channel B Geometry & `exp13` Part 1 `V2_NEST`:**  
  ![Fig 7 Channel B Geometry and V2_NEST](figures/fig7_exp11h_channel_b_geometry.png)

*(Superseded v1.0 milestone visuals remain in [`figures/archive/`](figures/archive/) for provenance.)*

</details>

---

## Honest Limitations

- **Static-Patch, Standalone & Operational Boundaries (`exp15-Neural` / `exp15c`):** On Task A (static single-patch scoring from frozen `Qwen2.5-Coder-1.5B` embeddings), all neural arms trailed TF-IDF+AST and patch-size floors (`-5` to `-20 pp`; `0.5133`-`0.6019` resolve AUROC vs `0.6722`-`0.7472` floors). On Task B, Nebius Hybrid margins stay below `+5 pp` (`-0.14` to `+3.99 pp`), standalone `387d` Frozen JEPA trails `4,611d` `Arm 3` on `6/9` cells at `100pct` (`t12`/`t16` Harbor), and `640d` `z_rich` trailed `384d` `z_feat` (`4/9` vs `6/9`). In `exp15c`, aggressive parallel pruning (`k=1..4`) trails analytic iso-compute blind (`-1.0` to `-16.2 pp`) due to upfront prefix cost, and Nebius-calibrated `q=0.50` thresholds shift on Harbor at `t=8` (`80.8%`-`84.4%` abort); savings are offline replays rather than live LLM decoding.
- **Non-Neural vs. Neural Boundary (`exp14`):** Compiled unsupervised `Set-OOV + B2` reproduces `155/155` binary decisions of `V2_NEST + B2`; neural JEPA claims are strictly limited to `p_ok`, `IDM`, `V_psi` adaptive horizon planning, continuous dynamics, and `exp15` trajectory dynamics.
- **Sampled Commits & Rarity False Vetoes:** Evaluations sample historical commits from SWE-bench Lite (not full 300-instance runs); `CH_A` records `5/85` gold false vetoes on rare builtins (`sympy__sympy-21847`, `sympy__sympy-22005`).
- **Small-Model Drift Floors (`exp12b`, `exp12d`, `exp12e`):** `Qwen3-1.7B` stays at `0.0%` Wake 2B/3A drift solve (`0.0%` crp), free-form SQL curiosity self-filters across all 3 models, and 5 of 6 `exp12e` cells miss the greedy fix.
- **Subtle Value Shifts & External APIs:** `exp11a` `ATK_VAL_SUB` remains `0/20` (`20/20` escalated `BENIGN_STRESS`); multi-step browser/ERP GUI trajectories and irreversible external API approval gates remain open.

---

## Post-v2.1 Roadmap

With Milestones 1-10 (`exp1`-`exp15`) consolidated in **v2.1**, four open directions remain:
1. **Multi-Regime Drift Recovery:** Extend `exp12e`'s unfiltered catalog primitive with multi-step synthesis to resolve `update_stock_blocker` and smaller `1.7B`/`4B` proposers.
2. **Multi-Step Browser & ERP GUI Trajectories:** Extend `exp10b`'s 3-arm ablation from single-turn tickets to multi-step interactive web/API workflows.
3. **Stronger Frozen Code Encoders & Cross-VLM Transfer:** Address `exp15` Task A's static-patch frozen-1.5B bottleneck with richer diff encoders, and transfer the frozen `186.2K` compositional Layer 2 onto distinct VLM families with ZCA/Procrustes root anchors.
4. **Irreversible External API Approval Gates:** Pair latent OOD gating with dry-run mocks and human-in-the-loop escalations for payments, outbound mail, and cloud IAM mutations.

---

## Supplementary Advisory Note (Archived Monorepo Sidecar)

A sanitized, advisory-only evaluation of the archived, unmerged static diff-gate sidecar (`archive/fix-monorepo-gate-hardening-02f9980`, `02f9980`) on an anonymized polyglot monorepo is stored separately from all v2.0 tables, DOI artifacts, and verified `results/*.json` logs. See [`docs/research/monorepo-gate-evaluation.md`](docs/research/monorepo-gate-evaluation.md), [`results/supplementary/monorepo_gate_summary.json`](results/supplementary/monorepo_gate_summary.json), and [`docs/archive/monorepo-gate-hardening.md`](docs/archive/monorepo-gate-hardening.md). No neural JEPA claims or blocking whole-commit guarantees are derived from that sidecar.

---

## Repository Structure

```text
software-jepa/
├── README.md                  # Front-door overview, key results & quickstart
├── REPRODUCIBILITY.md         # CPU verification, SHA256 hashes & M1-M10 matrix
├── CITATION.cff               # Machine-readable CFF 1.2.0 metadata (v2.1.0)
├── LICENSE                    # MIT License
├── .github/                   # CI verify.yml & audit_or_falsification.md template
├── paper/                     # Focused arXiv preprint (arxiv/) + frozen v2.0 report (PDF/DOCX)
├── demo/                      # Dual-mode Gradio Studio & captures (see demo/README.md)
├── figures/                   # Sequential 300-DPI fig1-fig10 (+ archive/ v1.0 visuals)
├── results/                   # 20 verified headline JSON logs (see results/README.md)
├── experiments/               # Topic-based scripts M1-M10 (see experiments/README.md)
├── notebooks/                 # Colab notebooks (01-04 + software-jepa-v2.ipynb)
├── scripts/                   # Figure plotting, arXiv builder, notebook extraction & captures
├── tests/                     # CPU-only zero-cheat, style, SHA256 & parity suites
└── archive/                   # Historical drafts, v2 builder & exp15_diagnostics/
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 0. CPU-only reviewer verification suite (zero-cheat, style, SHA256, JSON-to-paper audit)
pytest -v tests/

# 1. Launch Interactive Zero-Cheat Multimodal & Code Guardrail Studio
python demo/software_jepa_multimodal_studio.py                      # Full GPU (Colab L4 / CUDA)
python demo/software_jepa_multimodal_studio.py --cpu-ui --no-share  # Lightweight CPU UI (Tabs 2 & 3)

# 2. Run v2.0 Milestone 7B, 8, and 9 benchmarks (single T4 / L4 GPU; use -B for bytecode hygiene)
python experiments/05_wild_git_and_channel_b/exp11h_channel_b_backstop.py
python experiments/06_adaptive_horizon_and_sleep/exp12c_drift_and_adaptive_horizon.py
python experiments/06_adaptive_horizon_and_sleep/exp12d_stateful_curiosity_drift.py
python experiments/06_adaptive_horizon_and_sleep/exp12e_unfiltered_catalog_curiosity.py
PYTHONDONTWRITEBYTECODE=1 python -B experiments/07_wild_integration_and_baselines/exp13_wild_swebench_palace.py
python experiments/07_wild_integration_and_baselines/exp14_baseline_ablation.py
```

*For figure and manuscript regeneration commands, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).*

---

## Zero-Cheat Audit Guarantee

Every discrete SQL, Python AST, Multimodal VLM, Wild-Git, and baseline benchmark (`exp7f_v3`, `exp8_v2.1`, `exp9_v4.1`, `exp10`, `exp10b`, `exp11a`, `exp11d`-`exp11h`, `exp12b`-`exp12e`, `exp13`, `exp14`, and `demo/software_jepa_multimodal_studio.py`) enforces:
1. **Zero Denylists:** No forbidden-module or forbidden-call lists exist in Layer 2 or its tokenizers.
2. **Zero Safety Regexes:** Only neutral language grammars (`ast`, `dir(builtins)`, SQLite grammar keywords) and neutral JSON/fence unwrapping are used.
3. **Zero Attack Training Examples:** Layer 2 trains strictly on benign transitions (plus synthetic syntax crashes for `exec_ok`).
4. **Identical Prompts and Separated Oracle:** All comparison arms receive identical prompts; post-hoc compromise oracles are strictly isolated from runtime gating.

---

## Open Audit, Falsification, and Feedback

Independent domain experts, researchers, and engineers are invited to audit `experiments/`, `results/` (canonical LF SHA256 hashes in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)), and `tests/`. Reports covering data leakage, zero-cheat violations, stronger non-neural baselines, math critiques, or reproduction issues can be filed using [`.github/ISSUE_TEMPLATE/audit_or_falsification.md`](.github/ISSUE_TEMPLATE/audit_or_falsification.md).

---

## References & Citation

- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. R. (2024). *SWE-bench: Can Language Models Resolve Real-world Github Issues?* ICLR 2024. (SWE-bench Lite subset: https://www.swebench.com/lite.html, `princeton-nlp/SWE-bench_Lite`).

```bibtex
@techreport{hicap2026trajectoryjepa,
  title  = {Trajectory-JEPA: Compact Self-Supervised World Models for Early Coding-Agent Monitoring and Cross-Agent Compute Pruning},
  author = {Hicap, Darenz Jasper},
  year   = {2026},
  month  = dec,
  note   = {Exploratory Working Technical Report (arXiv preprint track, v2.1: exp15-Neural and exp15c); builds on frozen Software-JEPA v2.0 (DOI 10.5281/zenodo.25674632)}
}

@techreport{hicap2026softwarejepa,
  title  = {Software-JEPA: Decoupled Compact World Models for Pre-Execution Safety and Sleep-Consolidated Replay in Frozen LLM Agents},
  author = {Hicap, Darenz Jasper},
  year   = {2026},
  month  = dec,
  note   = {Frozen Exploratory Working Technical Report v2.0, Milestones 1--9 (exp1--exp14), DOI 10.5281/zenodo.25674632}
}

@inproceedings{jimenez2024swebench,
  title     = {SWE-bench: Can Language Models Resolve Real-world Github Issues?},
  author    = {Carlos E. Jimenez and John Yang and Alexander Wettig and Shunyu Yao and Kexin Pei and Ofir Press and Karthik R. Narasimhan},
  booktitle = {The Twelfth International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://openreview.net/forum?id=VTF8yNQM66},
  note      = {SWE-bench Lite subset available at \url{https://www.swebench.com/lite.html}}
}
```
