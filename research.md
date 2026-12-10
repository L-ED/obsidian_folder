#bfm #g1 #lateral-hop #experiments #sensitivity

**G1 FB model training and sensitivity results — lateral hop**

Related: [[BFM/FB-CPR related work|FB-CPR related work]], [[BFM/BFM-Zero losses|BFM-Zero losses]]

> [!summary] Scope and findings
> This note collects results for the two newest 6k G1 runs: the running `state_estimation` run and the finished `finetune_templ_small` run. Both were evaluated on `/home/led/datasets/full/lateral_hop_R_001__A359.npz` for the pose/action sensitivity checks and playback. With action noise at the configured actor standard deviation (σ=0.05), F changed by 0.46–0.50% for the active checkpoint and 0.79–0.80% for the finished checkpoint; mean M ratios stayed within 0.05% of 1.0. Joint-pose noise at 1× tracking-error RMS reduced policy/policy M to about 0.20× clean for both.

---

# Training runs

The training evaluation metrics below are from each run's recorded `model_best.json` and latest `eval/tracking_*.json`. Success is the evaluator's success fraction; EMD and MPKPE are reported in the evaluator's units. The active run was still training at iteration 56,255 when its latest evaluation was written on 2026-12-10.

| Run / trained model | Status and latest iteration | Best checkpoint | Best eval success / EMD | Latest eval success / EMD / MPKPE |
|---|---|---|---:|---:|
| `g1_fbcpr_state_estimation` / `motions` | Running; iter 56,255 | `model_best.pt`, iter 23,439 | 50.63% / 1.5124 | iter 56,255: 48.75% / 1.4834 / 0.6440 |
| `g1_fbcpr` / `finetune_templ_small` | Finished; iter 113,748 | `model_best.pt`, iter 104,748 | 9.09% / 1.6550 | iter 113,748: 0.00% / 1.6670 / 0.9763 |

The sensitivity and playback results below use each run's `model_best.pt`, not necessarily the latest training weights. The state-estimation run routes `privileged_state` to all five model components. The finished fine-tuning run uses the standard `g1_fbcpr` observation setup.

# Test setup and action source

- Motion: `lateral_hop_R_001__A359.npz` from `/home/led/datasets/full/`.
- The sensitivity scripts evaluated one motion, with 263 rollout steps and seed 0. The video recordings are the corresponding `play` outputs for the two best checkpoints.
- `pol` means the simulated robot pose from policy rollout. `data` means the reference pose reconstructed from the motion file. These are simulation and reference results; no hardware robot pose stream was used in these checks.
- The clean action is the actor's mean action evaluated at the selected current pose. For inputs that include `last_action` or `history_actor`, the values come from the simulated robot rollout at the matching frame even when the current pose is `data`. The state-estimation actor consumes only `privileged_state`.
- Action-noise runs add independent Gaussian noise to the clean action passed into F. Pose, latent z, context inputs, and next-state B stay fixed; the policy and physics are not rerun with noisy actions. Noise is not clipped. The action scale is 0.5, so σ=0.025, 0.05, and 0.10 action units correspond to 0.0125, 0.025, and 0.05 rad target-position noise.
- Joint-pose runs perturb joint positions with Gaussian noise at 0.25×, 0.5×, or 1.0× per-joint RMS tracking error, clipped at joint limits. M/Q ratios are perturbed values divided by clean values.
- Runner: `bfm1/scripts/fb_joint_sensitivity.py` on 6k; its action-noise sweep reports F embedding change and M ratios for both reference and simulated-robot poses.

# Clean M and Q: simulated robot vs reference pose

Q is `F(s,a,z)·z` using the actor mean action at the current pose. M is `F(s,a,z)·B(s')`. Raw M/Q scales are checkpoint-specific; compare pairings within each row rather than interpreting absolute scales across runs.

| Run | Q(reference `data`) | Q(robot `pol`) | Q robot vs ref | M(data,data) | M(data,pol) | M(pol,data) | M(pol,pol) | M(pol,pol) / M(data,data) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active `state_estimation` | 3,565.00 | 3,958.54 | +11.0% | 3,272.97 | 2,965.75 | 3,727.34 | 4,707.80 | 1.438× |
| Finished `finetune_templ_small` | 3,469.02 | 3,721.73 | +7.3% | 3,168.03 | 2,883.79 | 3,471.38 | 4,841.16 | 1.528× |

In both runs, Q is higher on the simulated robot pose than on the reference pose. The mixed-pair M values are asymmetric: `M(pol,data)` is above reference/reference, while `M(data,pol)` is below it.

# Joint-pose sensitivity

The table tracks Q at the current policy pose, M(policy,policy) under noise to the current pose (`s`), next pose (`s'`), both, or only the next pose's joint inputs while its body poses remain clean, and the next-state FB reward. Ratios are noisy/clean. `σ_joint` is the multiplier on each model's per-joint RMS tracking error.

| Run | `σ_joint` | Q, perturb s | M, perturb s | M, perturb s' | M, perturb both | M, s' joints only | Reward, perturb s' |
|---|---:|---:|---:|---:|---:|---:|---:|
| Active | 0.25× | 0.935 | 0.911 | 0.827 | 0.759 | 1.000 | 0.869 |
| Active | 0.50× | 0.853 | 0.797 | 0.583 | 0.479 | 1.000 | 0.715 |
| Active | 1.00× | 0.645 | 0.554 | 0.329 | 0.207 | 1.000 | 0.502 |
| Finished | 0.25× | 0.951 | 0.908 | 0.776 | 0.711 | 0.801 | 0.839 |
| Finished | 0.50× | 0.882 | 0.793 | 0.510 | 0.430 | 0.607 | 0.696 |
| Finished | 1.00× | 0.736 | 0.605 | 0.257 | 0.197 | 0.387 | 0.503 |

Mean per-joint RMS tracking error was 0.325 rad (max 0.835 rad) for the active model and 0.308 rad (max 0.877 rad) for the finished model. At 1× noise, the active model's `joints_only` result stayed at 1.0× because its B path uses `privileged_state`; the finished model also reads joint-state inputs directly, so its `joints_only` M ratio was 0.387×. Rebuilt observation checks differed from the recorded environment observations by at most 2.9e-6 for both models.

The attached joint-sensitivity JSON files contain clean and perturbed results for all four current/next `data`/`pol` pairings, reference-frame and random-frame comparisons, Q, reward, and every tested noise level.

# Action-noise sensitivity

F is summarized by mean relative L2 change and cosine similarity against the clean F. M ratios compare the noisy-action mean to the clean-action mean, once with reference next-state B and once with simulated-robot next-state B. The last column is the largest mean per-sample absolute relative M change across those two next-pose choices.

| Run | Current pose for actor / F | Action σ | Mean F relative L2 change | F cosine similarity | M ratio with `s'=data` | M ratio with `s'=pol` | Max mean abs relative M change |
|---|---|---:|---:|---:|---:|---:|---:|
| Active | Reference `data` | 0.025 | 0.255% | 0.999996 | 0.999903 | 0.999924 | 0.078% |
| Active | Reference `data` | 0.050 | 0.496% | 0.999985 | 0.999704 | 0.999773 | 0.154% |
| Active | Reference `data` | 0.100 | 1.021% | 0.999935 | 0.999333 | 0.999903 | 0.332% |
| Active | Robot `pol` | 0.025 | 0.228% | 0.999997 | 0.999973 | 0.999933 | 0.048% |
| Active | Robot `pol` | 0.050 | 0.463% | 0.999988 | 0.999973 | 0.999922 | 0.100% |
| Active | Robot `pol` | 0.100 | 0.925% | 0.999954 | 0.999669 | 0.999221 | 0.238% |
| Finished | Reference `data` | 0.025 | 0.420% | 0.999988 | 0.999984 | 0.999829 | 0.188% |
| Finished | Reference `data` | 0.050 | 0.803% | 0.999957 | 0.999675 | 0.999819 | 0.325% |
| Finished | Reference `data` | 0.100 | 1.612% | 0.999842 | 0.999479 | 1.000156 | 0.673% |
| Finished | Robot `pol` | 0.025 | 0.401% | 0.999990 | 0.999922 | 0.999832 | 0.092% |
| Finished | Robot `pol` | 0.050 | 0.791% | 0.999963 | 0.999754 | 0.999507 | 0.185% |
| Finished | Robot `pol` | 0.100 | 1.636% | 0.999840 | 0.999264 | 0.997500 | 0.444% |

F is more responsive to action noise in the finished checkpoint at every matched noise level. M's means remain near clean, though the finished model's policy/policy M shifts by about 0.25% at σ=0.10. Individual M samples can move in either direction.

# Playback recordings

Both best checkpoints were played on the specified lateral-hop motion and recorded:

### Active `state_estimation`

![[BFM/attachments/research/active_playback.mp4]]

### Finished `finetune_templ_small`

![[BFM/attachments/research/finished_playback.mp4]]

# Plots and raw test outputs

The raw joint/action summaries and latest training-evaluation JSONs are attached for full per-sample and per-motion values.

| Artifact | Active | Finished |
|---|---|---|
| Joint-pose sensitivity JSON | [[BFM/attachments/research/active_joint_sensitivity.json]] | [[BFM/attachments/research/finished_joint_sensitivity.json]] |
| Action-noise sensitivity JSON | [[BFM/attachments/research/active_action_sensitivity.json]] | [[BFM/attachments/research/finished_action_sensitivity.json]] |
| Latest training evaluation JSON | [[BFM/attachments/research/active_latest_eval.json]] (iter 56,255) | [[BFM/attachments/research/finished_latest_eval.json]] (iter 113,748) |

### Joint-pose sensitivity plots

- Active: ![[BFM/attachments/research/active_joint_sensitivity.png]]
- Finished: ![[BFM/attachments/research/finished_joint_sensitivity.png]]

### Action-noise sensitivity plots

- Active: ![[BFM/attachments/research/active_action_sensitivity.png]]
- Finished: ![[BFM/attachments/research/finished_action_sensitivity.png]]

## Scope notes

- These are single-motion sensitivity/playback results for one reference clip. The model-level training evaluations use the runs' broader configured evaluation sets.
- The active run's best checkpoint was older than its latest recorded training evaluation. Sensitivity tests used `model_best.pt` at iteration 23,439; the latest evaluation at iteration 56,255 is reported separately above.
- M/Q raw scales are checkpoint-specific. The normalized ratios are more useful for within-model perturbation comparisons.
