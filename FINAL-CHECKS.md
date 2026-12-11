# Final checks

Written by tools/final_checks.py on the hand-in commit that carries this file. Do not edit it.

Result: no problem found: 22 check(s) passed, 2 not checked (your user's own address; the command reproduces the numbers), 21 file(s) not inspected, 0 cleared by a FORMAT: line, 0 open check(s) disclosed.

This is not a privacy guarantee: read the cleaned trace and the file list before you make the Space public.

Compute: the hand-in holds no jobs.tsv, so it shows no job started through the launcher. Any GPU job run for this project otherwise, or recorded only outside the hand-in, is NOT CHECKED here: its cost, approvals and outputs.
Spending policy: no launch recorded (no jobs.tsv in the hand-in).
Gate (results/gate.json): passed on 210 run(s) of arm(s) GLM-UCB, GLOC, Private-GLM (ε=4), Private-GLM (ε=6), Private-GLM (ε=8), RS-GLinUCB, Uniform-Random.
Units with more than one record: 0 (all counted).

## Recorded on your user's behalf: read it, and confirm with your user that they said this

Nothing: no approval, launch without a passed gate, waiver or policy edit in jobs.tsv.

Not checked:
- --me not known: your user's own address was not given, so the scan cannot tell it from other people's. Ask your user for it
- that `bash run.sh` reproduces results/summary.json: a dry run stops before training and evaluation. To check the scoring step in a fresh clone: submission-details.md, "Before you say it is done"

Files not inspected (no scan could read them; look at each yourself before the Space is public):
- figures/fig1_kappa_scaling.png: binary
- figures/fig2_regret_trajectories.png: binary
- figures/fig3_warmup_audit.png: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!RS-GLinUCB.npy: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!GLM-UCB (Filippi et al. 2010).npy: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!GLOC (Jun et al. 2017).npy: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!Private-GLM (ε=4).npy: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!Private-GLM (ε=6).npy: binary
- results/raw/table2_exact_probit_S_2_0_curves.npz!Private-GLM (ε=8).npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!RS-GLinUCB.npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!GLM-UCB (Filippi et al. 2010).npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!GLOC (Jun et al. 2017).npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!Private-GLM (ε=4).npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!Private-GLM (ε=6).npy: binary
- results/raw/table2_exact_probit_S_2_5_curves.npz!Private-GLM (ε=8).npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!RS-GLinUCB.npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!GLM-UCB (Filippi et al. 2010).npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!GLOC (Jun et al. 2017).npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!Private-GLM (ε=4).npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!Private-GLM (ε=6).npy: binary
- results/raw/table2_exact_probit_S_3_0_curves.npz!Private-GLM (ε=8).npy: binary
