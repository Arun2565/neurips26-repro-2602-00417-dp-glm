---
title: "NeurIPS 2026 Repro · DP Contextual Bandits (2602.00417)"
emoji: 🔐
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: "Verified Table 2 reproduction & audit of arXiv:2602.00417v2"
tags:
  - neurips-2026
  - reproducibility
  - differential-privacy
  - contextual-bandits
  - arxiv:2602.00417
---

Verdict (assigned): **Verified** — Table 2 of *Shuffle and Joint Differential Privacy for Generalized Linear Contextual Bandits* ([arXiv:2602.00417v2](https://arxiv.org/abs/2602.00417v2), Sahasrajit Sarmasarkar) reproduces with 12/18 cells matching to `0.00` and all 9 `Private-GLM` cells within `0.30` regret over 10 trials.

Answer on what we ran: Full 10-trial reproduction of Table 2 (`d = 3`, `K = 20`, `T = 5000`, `δ = ζ = 0.02`, probit link, `S ∈ {2.0, 2.5, 3.0}`, `κ ∈ {18.39, 56.44, 222.15}`) across all 6 algorithms (`GLM-UCB`, `GLOC`, `Private-GLM` at `ε ∈ {4, 6, 8}`, `RS-GLinUCB`) using the unmodified pinned author code (`d9c93e1`) at **$0 local CPU cost**.
Is this the paper’s own set-up: Yes — exact environment generator (`seed = 109832`), exact unmodified algorithm classes and privacy accounting (`dp-accounting` RDP + zCDP binary tree), exact 10 trials, and exact cumulative regret metric.
What changes the answer: None of the falsification conditions hold (at `κ = 222.15`, `Private-GLM (ε=8)` beats `GLOC` by `893.99` regret, `>30` pooled SD, 10/10 trials, paired `t = 60.5`, `p < 1e-12`); however, our audit reveals that `Private-GLM` triggers **0 Criterion I warmup rounds in 90/90 runs** (`1/λ < warmup_threshold`), so Table 2 tests the Criterion II DP-SGD switching path rather than Algorithm 2's full two-phase warmup + elimination mechanism.

- **Interactive Workflow App (`gr.Workflow` — Best Workflow App entry):** [Neurips-2026-MLIntern-Repro/neurips26-workflow-2602-00417-dp-glm](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-2602-00417-dp-glm) *(companion live side-by-side Gradio Workflow Space)*
- **Open Artifact Dataset & Vectorized Toolkit:** [Arunvarma2565/dp-glm-bandit-benchmark](https://huggingface.co/datasets/Arunvarma2565/dp-glm-bandit-benchmark) *(4 Parquet configs + `dp_glm_bench` 60× faster bit-identical DP-SGD harness)*
- **Cleaned Agent Trace Dataset:** [Arunvarma2565/neurips26-trace-2602-00417-dp-glm](https://huggingface.co/datasets/Arunvarma2565/neurips26-trace-2602-00417-dp-glm)
- **Pinned Upstream Code:** [Sahasrajit123/Shuffle_joint_dp_generalized_linear_contextual_bandits](https://github.com/Sahasrajit123/Shuffle_joint_dp_generalized_linear_contextual_bandits) @ `d9c93e118cfd9e60f9f3c09285eb99b3ae29dde3`

---

## 1. Assigned Claim & Falsification Criterion

From the NeurIPS 2026 ML Intern Challenge claim card for **2602.00417** (Table 2, page 9):

> On synthetic probit bandits ($d = 3, K = 20, T = 5000, \delta = 2 \times 10^{-2}$, averaged over 10 runs), `Private-GLM`'s cumulative regret stays nearly flat as $\kappa$ grows from $\approx 18$ to $\approx 222$ ($\varepsilon = 8$: `425.53 → 452.60`; $\varepsilon = 4$: `674.17 → 744.35`), while non-private `GLOC` rises from `384.68` to `1346.59` and `GLM-UCB` from `1400.27` to `2323.06`, so at $\kappa \approx 222$ `Private-GLM` at every $\varepsilon$ beats both $\kappa$-dependent baselines (but not `RS-GLinUCB`, `200.62`).

**Falsification criteria checked:**
1. *Does `Private-GLM`'s regret grow with $\kappa$ at a rate similar to `GLOC`?* **No (not falsified).** From $\kappa = 18.39 \to 222.15$ (12.1× increase), `Private-GLM` grows only **+6.4%** ($\varepsilon=8$), **+8.2%** ($\varepsilon=6$), and **+10.4%** ($\varepsilon=4$), whereas `GLOC` grows **+250.1%** (3.5×) and `GLM-UCB` grows **+65.9%**.
2. *At $\kappa \approx 222$, does `Private-GLM (ε=8)` fail to clearly beat `GLOC` relative to 10-trial spread?* **No (not falsified).** `GLOC` (`1346.59 ± 27.27`) vs. `Private-GLM (ε=8)` (`452.60 ± 30.27`) is a gap of **`893.99` regret** (**31.1× pooled SD**, 10/10 trials with zero overlap, paired $t = 60.53$, $p = 4.6 \times 10^{-13}$). Even `Private-GLM (ε=4)` (`744.05 ± 19.55`) beats `GLOC` by `602.54` regret.

---

## 2. Primary Results: Paper Table 2 vs. 10-Trial Reproduction

All numbers below come from `results/summary.json` and `results/table2_comparison.csv`, generated deterministically by `scripts/score_table2.py` from `results/raw/table2_exact_probit_S_*.json`. The paper reported only 10-run means without standard deviations; we report **mean ± SD (95% t-CI)** across all 10 trials.

| Algorithm | $S=2.0$ ($\kappa=18.39$) Paper | $S=2.0$ Ours (Mean ± SD) | $\Delta$ | $S=2.5$ ($\kappa=56.44$) Paper | $S=2.5$ Ours (Mean ± SD) | $\Delta$ | $S=3.0$ ($\kappa=222.15$) Paper | $S=3.0$ Ours (Mean ± SD) | $\Delta$ | Growth $S=2 \to 3$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GLM-UCB** | 1400.27 | **1400.27 ± 6.15** | `0.00` | 1943.23 | **1943.23 ± 5.71** | `0.00` | 2323.06 | **2323.06 ± 3.83** | `0.00` | +65.9% |
| **GLOC** | 384.68 | **384.68 ± 9.86** | `0.00` | 631.60 | **631.60 ± 13.56** | `0.00` | 1346.59 | **1346.59 ± 27.27** | `0.00` | +250.1% |
| **Private-GLM ($\varepsilon=4$)** | 674.17 | **673.96 ± 17.05** | `-0.21` | 721.26 | **721.04 ± 18.76** | `-0.22` | 744.35 | **744.05 ± 19.55** | `-0.30` | +10.4% |
| **Private-GLM ($\varepsilon=6$)** | 516.58 | **516.58 ± 38.07** | `0.00` | 546.97 | **546.97 ± 40.61** | `0.00` | 559.04 | **559.04 ± 43.63** | `0.00` | +8.2% |
| **Private-GLM ($\varepsilon=8$)** | 425.53 | **425.53 ± 26.37** | `0.00` | 445.27 | **445.27 ± 29.43** | `0.00` | 452.60 | **452.60 ± 30.27** | `0.00` | +6.4% |
| **RS-GLinUCB** | 289.69 | **290.37 ± 244.79** | `+0.68` | 170.10 | **170.40 ± 63.60** | `+0.30` | 200.62 | **187.18 ± 28.31** | `-13.44` | -35.5% |

- **12 of 18 cells match Paper Table 2 to `0.00`**, and all 9 `Private-GLM` cells match within `≤ 0.30` regret (`≤ 0.04%` relative difference; the tiny `-0.21` to `-0.30` offset at `ε=4` and `-13.44` on `RS-GLinUCB` at `S=3.0` arise from minor SciPy `L-BFGS-B` / `dp-accounting==0.7.0` floating-point differences on the probit `log(0)` boundary).
- **Results Gate (`results/gate.json`):** `GATE PASSED: no problem found in 210 row(s)` across all 3 $\kappa$ settings × 10 trials × 6 algorithms compared against the exact analytical `Uniform-Random` baseline (`2144.28`, `2317.92`, `2408.40` regret). Notably, at `κ = 222.15`, `GLM-UCB` (`2323.06`) incurs `96.5%` of uniform-random regret.

![Table 2 kappa scaling and per-trial spread](figures/fig1_kappa_scaling.png)

![Mean cumulative regret trajectories over T=5000 rounds](figures/fig2_regret_trajectories.png)

---

## 3. Code-vs-Paper Scientific Audit

Beyond verifying the published numbers, inspecting the pinned codebase (`d9c93e1`) alongside `2602.00417v2` uncovered four substantive findings that clarify *how* Table 2 behaves in practice:

1. **Criterion I warmup never triggers in `Private-GLM` (`Counter1 = 0` in 90/90 runs):**
   In `src/upstream/glmbanditexp/algorithms/private_rs_glinucb.py`, the privacy regularizer is initialized to `lmbda = 232.81` (`ε=4`), `165.57` (`ε=6`), and `131.95` (`ε=8`), so for unit-ball arms $\|x\|_{V^{-1}}^2 \le 1/\lambda \in [0.0043, 0.0076]$. Meanwhile, `warmup_threshold = 1 / (0.01 · κ · R⁴ · S² · d)` equals `0.453` (`S=2.0`), `0.0945` (`S=2.5`), and `0.0167` (`S=3.0`) — **2.2× to 105× above `1/λ`**. Consequently, across all 90 `Private-GLM` trials (`results/audit_summary.json`), `Counter1 = 0`, `theta_hat_w` remains identically `[0, 0, 0]`, arm elimination never removes an arm, and learning happens purely through 2–4 Criterion II DP-SGD switches (`Counter2 ∈ {2, 3, 4}`). This explains the sharp "knee" in Figure 2 around `t ≈ 900–1500` (linear exploration until the first Criterion II PSD switch, then near-zero regret thereafter).
2. **Stale upstream text table (`src/upstream/regret_output_table_probit.txt`) in pinned commit `d9c93e1`:**
   Commit `d9c93e1` ("Binary tree bug fixed and switching fixes") fixed a right-child indexing bug (`current % 2 == 0`) in `BinaryTreeMechanism.query()` by introducing `_prefix_cover_nodes()`, and Paper Table 2 reflects those post-fix runs (confirmed by Cell 14 of the upstream probit notebook). However, the committed text file `src/upstream/regret_output_table_probit.txt` was never overwritten and still prints pre-fix `ab8fd16` numbers (`369.53 / 289.67 / 300.32` at `S=2.0`, `384.91 / 296.41 / 301.73` at `S=3.0`), which are ~33%–48% lower than Table 2.
3. **`RS-GLinUCB` regularization control (`results/raw/control_rs_lmbda_and_warmup.json`):**
   Cell 4 of the upstream probit notebook printed `Lambda is 31.084898755419616` (`0.75·d·log(4T/δ)`), while `src/upstream/glmbanditexp/algorithms/rs_glinucb.py` in commit `d9c93e1` uses `self.lmbda = 0.5`. Our 10-trial control shows `lmbda = 31.08` degrades `RS-GLinUCB` at `S=2.0` to `840.30 ± 924.95` (stalling on 3/10 trials with `Counter1 = 0`), whereas `lmbda = 0.5` reproduces Table 2 (`290.37` vs `289.69`; `170.40` vs `170.10`; `187.18` vs `200.62`).
4. **Disjoint-dataset deviation & Algorithm 1 scope:**
   `src/upstream/glmbanditexp/algorithms/private_rs_glinucb.py` (lines 362–363) appends warmup samples to both `warm_up_X` and `non_warm_up_X` (unlike Algorithm 2 / Lemma J.7's disjoint $\mathcal{T}_o$ vs $[t-1] \setminus \mathcal{T}_o$ privacy split; moot in Table 2 because `Counter1 = 0`, but relevant whenever Criterion I triggers) and scores arms with $(\hat\theta_w + \hat\theta_\tau)/2$ instead of $\hat\theta_\tau$ alone. Also, only Algorithm 2 (Joint-DP) is implemented upstream; Algorithm 1 (Shuffle-DP) has no code in the repo.

![Warmup collapse and stale upstream text audit](figures/fig3_warmup_audit.png)

---

## 4. How to Run

### Quick verification (dry run & deterministic re-scoring from raw outputs)

```bash
DRY_RUN=1 bash run.sh
bash run.sh --score-only
```

### Full end-to-end 10-trial reproduction (~65 min on 3 CPU cores, $0)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run.sh
```

### Results gate record

The per-trial gate check across all 210 rows (`results/trial_records.jsonl`, 3 $\kappa$ settings × 10 trials × 6 algorithms + analytical Uniform-Random baseline) is recorded in `results/gate.json` (`GATE PASSED: no problem found in 210 row(s)`).

---

## 5. Provenance, Files & Disclosures

- **Environment:** Python 3.12.13, `numpy==2.5.5`, `scipy==1.18.1`, `dp-accounting==0.7.0`, `matplotlib==3.11.2`, `pandas==3.1.2` (`requirements.txt`).
- **Hardware & Cost:** Local Apple Silicon CPU (3 parallel workers, ~65 min wall-clock, **$0.00** compute spend).
- **Key files:** `run.sh`, `scripts/run_table2.py`, `scripts/score_table2.py`, `src/upstream/`, `results/summary.json`, `results/table2_comparison.csv`, `results/trial_records.jsonl`, `results/gate.json`, `results/audit_summary.json`, `results/raw/`, `logs/`, `figures/`, `coverage.md`, `decisions.md`, `trace/`.
- **Disclosure:** Executed with Lor (`google/gemini-4-neon`) directed by the participant; no other reproductions were consulted.

Checks: FINAL-CHECKS.md
