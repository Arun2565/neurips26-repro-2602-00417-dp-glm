#!/usr/bin/env python3
"""
Exact Table 2 reproduction runner for arXiv:2602.00417v2
("Shuffle and Joint Differential Privacy for Generalized Linear Contextual Bandits").

Uses the unmodified pinned upstream code at commit d9c93e118cfd9e60f9f3c09285eb99b3ae29dde3
(copied verbatim into src/upstream/), preserving the exact RNG seeding, environment setup,
warmup logic, and privacy accounting of simulations_extra_probit_temp.py, while additionally
recording per-trial cumulative regrets, per-round curves, and switching/warmup diagnostics
(Counter1, Counter2) so run-to-run spread (std / 95% CI) can be evaluated against the
challenge falsification criterion.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "src" / "upstream"
sys.path.insert(0, str(UPSTREAM))

import numpy as np  # noqa: E402
from environment import GLMBandit  # noqa: E402
from glmbanditexp.algorithms.gloc import Gloc  # noqa: E402
from glmbanditexp.algorithms.glm_ucb import GlmUCB  # noqa: E402
from glmbanditexp.algorithms.private_rs_glinucb import Private_RS_GLinUCB  # noqa: E402
from glmbanditexp.algorithms.rs_glinucb import RS_GLinUCB  # noqa: E402


def run_single_s(
    s_value: float,
    num_trials: int,
    horizon: int,
    seed: int,
    delta: float,
    epsilon_arr: list[int | float],
    rs_lmbda_override: float | None,
    out_dir: Path,
    tag: str,
) -> dict:
    """Run num_trials of the Table 2 probit setup for a single S value."""
    config = {
        "full_norm": True,
        "seed": seed,
        "model": "Probit",
        "theta_dim": 3,
        "num_arms": 20,
        "theta_norm": float(s_value),
        "horizon_length": int(horizon),
    }
    t_env0 = time.time()
    env = GLMBandit(config=config)
    env_sec = time.time() - t_env0
    print(
        f"[{tag} S={s_value}] Env built in {env_sec:.2f}s | "
        f"kappa={env.kappa:.6f} | kappa_star={env.kappa_star:.6f} | theta={env.theta.tolist()}",
        flush=True,
    )

    algo_names_list = ["RS-GLinUCB", "GLM-UCB", "GLOC", "Private-GLM"]
    base_rng = np.random.default_rng(seed)
    env.reset(reseed=True)

    per_trial_records: list[dict] = []
    regret_sum: dict[str, np.ndarray] = {}
    per_trial_cum: dict[str, list[float]] = {}

    t_all0 = time.time()
    for n in range(num_trials):
        t_tr0 = time.time()
        algo_arr = []
        algo_labels = []

        for k in algo_names_list:
            if k == "Private-GLM":
                for eps in epsilon_arr:
                    algo_seed = int(base_rng.integers(0, 2**31 - 1))
                    algo_rng = np.random.default_rng(algo_seed)
                    algo = Private_RS_GLinUCB(
                        env.get_first_action_set(),
                        env.kappa,
                        env.kappa_star,
                        env.R,
                        env.S,
                        env.model,
                        env.T,
                        delta,
                        eps,
                        2e-2,
                        rng=algo_rng,
                        save_privacy_search_log="never",
                    )
                    algo_arr.append(algo)
                    algo_labels.append(f"Private-GLM (ε={eps})")
            elif k == "RS-GLinUCB":
                algo_seed = int(base_rng.integers(0, 2**31 - 1))
                algo_rng = np.random.default_rng(algo_seed)
                algo = RS_GLinUCB(
                    env.get_first_action_set(),
                    env.kappa,
                    env.R,
                    env.S,
                    env.model,
                    env.T,
                    delta,
                    rng=algo_rng,
                    use_sgd_optimizer=False,
                    use_max_det_switch=False,
                )
                if rs_lmbda_override is not None:
                    algo.lmbda = float(rs_lmbda_override)
                    algo.V = algo.lmbda * np.eye(algo.d)
                    algo.curr_H = algo.lmbda * np.eye(algo.d)
                    algo.prev_H = algo.lmbda * np.eye(algo.d)
                    algo.max_logdet_prev_H = algo._logdet(algo.prev_H)
                    algo.max_logdet_curr_H = algo._logdet(algo.curr_H)
                algo_arr.append(algo)
                algo_labels.append("RS-GLinUCB")
            elif k == "GLOC":
                algo_seed = int(base_rng.integers(0, 2**31 - 1))
                algo_rng = np.random.default_rng(algo_seed)
                algo = Gloc(
                    env.get_first_action_set(),
                    env.kappa,
                    env.R,
                    env.S,
                    env.model,
                    delta,
                    rng=algo_rng,
                )
                algo_arr.append(algo)
                algo_labels.append(algo.name)
            elif k == "GLM-UCB":
                algo_seed = int(base_rng.integers(0, 2**31 - 1))
                algo_rng = np.random.default_rng(algo_seed)
                algo = GlmUCB(
                    env.get_first_action_set(),
                    env.kappa,
                    env.R,
                    env.S,
                    env.model,
                    env.T,
                    delta,
                    rng=algo_rng,
                )
                algo_arr.append(algo)
                algo_labels.append(algo.name)

        for _ in range(env.T):
            act_arr = [algo.play_arm() for algo in algo_arr]
            rewards, regrets, next_arm_set = env.step(act_arr)
            for j, algo in enumerate(algo_arr):
                algo.update(rewards[j], regrets[j], next_arm_set)

        trial_sec = time.time() - t_tr0
        trial_info = {"trial": n + 1, "elapsed_sec": round(trial_sec, 3), "algorithms": {}}
        for label, algo in zip(algo_labels, algo_arr):
            arr = np.asarray(algo.regret_arr, dtype=float)
            cum = float(np.sum(arr))
            per_trial_cum.setdefault(label, []).append(cum)
            if label not in regret_sum:
                regret_sum[label] = arr.copy()
            else:
                regret_sum[label] += arr

            diag = {
                "cumulative_regret": cum,
            }
            if hasattr(algo, "counter1"):
                diag["counter1"] = int(algo.counter1)
                diag["counter2"] = int(algo.counter2)
            if hasattr(algo, "count1_cutoff"):
                diag["count1_cutoff"] = int(algo.count1_cutoff)
                diag["count2_cutoff"] = int(algo.count2_cutoff)
                diag["thresh1_cross"] = bool(algo.thresh1_cross)
                diag["thresh2_cross"] = bool(algo.thresh2_cross)
                diag["lmbda"] = float(algo.lmbda)
                diag["warmup_threshold"] = float(algo.warmup_threshold)
                diag["gamma"] = float(algo.gamma)
                diag["beta"] = float(algo.beta)
                diag["theta_hat_w_norm"] = float(np.linalg.norm(algo.theta_hat_w))
                diag["theta_hat_tau_norm"] = float(np.linalg.norm(algo.theta_hat_tau))
            elif hasattr(algo, "lmbda"):
                diag["lmbda"] = float(algo.lmbda)
                diag["warmup_threshold"] = float(algo.warmup_threshold)
            trial_info["algorithms"][label] = diag

        per_trial_records.append(trial_info)
        env.reset()

        summary_str = " | ".join(
            f"{lbl}={trial_info['algorithms'][lbl]['cumulative_regret']:.2f}"
            for lbl in algo_labels
        )
        print(
            f"[{tag} S={s_value}] Trial {n+1}/{num_trials} ({trial_sec:.1f}s): {summary_str}",
            flush=True,
        )

    total_sec = time.time() - t_all0
    out_dir.mkdir(parents=True, exist_ok=True)
    s_str = str(s_value).replace(".", "_")

    # Save mean regret curves (every round t=1..T) in compact JSON/NPZ
    mean_curves = {lbl: (arr / num_trials) for lbl, arr in regret_sum.items()}
    np.savez_compressed(
        out_dir / f"{tag}_probit_S_{s_str}_curves.npz",
        **{lbl: mean_curves[lbl] for lbl in mean_curves},
    )

    payload = {
        "tag": tag,
        "upstream_commit": "d9c93e118cfd9e60f9f3c09285eb99b3ae29dde3",
        "config": config,
        "delta": delta,
        "zeta": delta,
        "epsilon_arr": epsilon_arr,
        "num_trials": num_trials,
        "rs_lmbda_override": rs_lmbda_override,
        "kappa": float(env.kappa),
        "kappa_star": float(env.kappa_star),
        "theta_true": env.theta.tolist(),
        "total_elapsed_sec": round(total_sec, 3),
        "algorithms": {
            lbl: {
                "mean_cumulative_regret": float(np.mean(vals)),
                "std_cumulative_regret": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min_cumulative_regret": float(np.min(vals)),
                "max_cumulative_regret": float(np.max(vals)),
                "per_trial_cumulative_regret": [float(v) for v in vals],
            }
            for lbl, vals in per_trial_cum.items()
        },
        "trials": per_trial_records,
    }
    json_path = out_dir / f"{tag}_probit_S_{s_str}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[{tag} S={s_value}] Saved {json_path} (total {total_sec:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 2 of arXiv:2602.00417v2")
    parser.add_argument("--s-values", type=float, nargs="+", default=[2.0, 2.5, 3.0])
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=109832)
    parser.add_argument("--delta", type=float, default=0.02)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[4, 6, 8])
    parser.add_argument("--rs-lmbda-override", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "raw")
    parser.add_argument("--tag", type=str, default="table2_exact")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "1":
        print("DRY RUN OK")
        return

    eps_clean = [int(e) if float(e).is_integer() else float(e) for e in args.epsilons]
    for s in args.s_values:
        run_single_s(
            s_value=s,
            num_trials=args.num_trials,
            horizon=args.horizon,
            seed=args.seed,
            delta=args.delta,
            epsilon_arr=eps_clean,
            rs_lmbda_override=args.rs_lmbda_override,
            out_dir=args.out_dir,
            tag=args.tag,
        )


if __name__ == "__main__":
    main()
