---
tags:
  - parkour
  - humanoid
  - papers
  - unsupervised-rl
  - bfm
paper_date: 2026-10-11
paper: https://arxiv.org/abs/2610.15833
project: https://roboparty.github.io/P-BFM/
code: https://github.com/Roboparty/P-BFM
---

#parkour #humanoid #papers #unsupervised-rl #bfm

**P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning.** Xue Wang, Yitang Li, Yiming Zhang, Siqin Wang, Junhan Sun, Zhihao Liu, Yaojie Shen, Jingbo Yuan, Hao Zhao, and Qingdu Li. arXiv preprint, 11 October 2026; this note follows v1.

[Paper](https://arxiv.org/abs/2610.15833) · [Project](https://roboparty.github.io/P-BFM/) · [Code](https://github.com/Roboparty/P-BFM)

Related notes · [[Parkour/Parkour Methods|Parkour Methods]] · [[Parkour/Perceptive BFM|Perceptive BFM / PMT]] · [[Parkour/Perceptive Humanoid Parkour|Perceptive Humanoid Parkour]] · [[BFM/FB-CPR related work|FB-CPR related work]]

> [!summary] TL;DR
> P-BFM learns a **terrain-independent behavioral intent space** using forward–backward (FB) representations and a **depth-conditioned actor** that realizes that intent on different terrains. Forty flat-ground LaFAN motions guide behavior quality; online interaction supplies terrain adaptation. Explicit Root Instructions (ERI) improve heading and forward progress. A frozen policy supports tracking, goal reaching and reward inference on G1. **Goal/reward modes need no motion trajectory; tracking mode still derives commands from reference windows.** Evidence covers terrain traversal and recovery, rather than a demonstrated vaulting or full parkour-course system.

---

# Architecture

![[Parkour/attachments/P-BFM-architecture.png]]
*Original paper Fig. 2, PDF p. 4: joint pretraining and frozen zero-shot inference. [Paper](https://arxiv.org/pdf/2610.15833v1#page=4); [original full-size author figure](https://roboparty.github.io/P-BFM/paper/method.png).*

## Key components

1. **Terrain-agnostic backward encoder $B_\phi(x)$.** Body-state features $x=\chi(s)$ contain proprioceptive and privileged body information, but exclude depth, terrain maps and root instructions. Consequently, the same target state or reward can specify the same intent across terrains. The latent dimension is **256**, normalized to norm $\sqrt{256}=16$.
2. **Perceptive forward model $F_\psi(\xi,a,z)$.** Its context $\xi$ includes history, terrain and instruction information. FB training approximates discounted future-state occupancy, making the intent-conditioned value $Q_{\mathrm{FB}}=F^\top z$. Terrain affects action feasibility and value without changing the meaning of the backward embedding.
3. **CNN + GRU depth encoder.** A 37-frame buffer supplies eight frames spaced five control steps apart, covering 0.7 s at 50 Hz. Each frame is cropped to **18 × 32**, smoothed and clipped to 2.5 m. A shared CNN produces 256-D frame features; a GRU aggregates them into a **256-D visual feature**. GRU state is reset for each window.
4. **Deployable velocity estimator.** A **721 → 512 → 256 → 3** MLP combines vision with proprioception/action history to estimate yaw-frame root velocity. Simulator velocity provides supervision during training. The actor receives the estimate through **stop-gradient**; its direct visual-input path can still train the depth encoder.
5. **Latent-conditioned actor + ERI.** Inputs are current proprioception, previous action, four historical proprioception/action frames, visual features, estimated root velocity, $z$, heading instruction $c_h$, and planar-velocity instruction $c_v$. The actor outputs **29 joint commands**, executed through low-level PD control. ERI separates global transport requirements from local behavior and terrain adaptation.
6. **Training-only discriminator and critics.** A conditional discriminator uses the 40 flat-ground motion sequences as positive behavior examples. Separate value ensembles represent the motion-prior signal, physical costs, heading tracking and velocity tracking. Privileged simulator state supports training; these critics and the forward model are not needed for action selection at deployment.

[Architecture and data flow: §§ 3–4, Appendices A.1–A.3](https://arxiv.org/html/2610.15833v1#S4).

# Training objective

FB factorizes the discounted successor-state measure:

$$
M^{\pi_z}(ds'\mid s,a)\approx F(s,a,z)^\top B(s')\,\rho(ds').
$$

Here $\rho$ is the state distribution used in the factorization. The FB Bellman objective and backward-embedding orthonormality regularization learn a space in which reward-weighted state embeddings specify useful behavior.

The appendix's actor objective combines conservative ensemble values:

$$
L_\pi=-\langle Q_{\mathrm{FB}}^-\rangle-\alpha\left(0.01\langle Q_D^-\rangle+0.02\langle Q_A^-\rangle+0.002\langle Q_H^-\rangle_{m_H}+0.002\langle Q_V^-\rangle_{m_V}\right),
$$

$$
\alpha=\operatorname{sg}\left(\langle|Q_{\mathrm{FB}}^-|\rangle\right),\qquad
L_{\mathrm{est}}=\tfrac13\mathbb E\|\hat v^{\mathrm{yaw}}-v_{\mathrm{sim}}^{\mathrm{yaw}}\|^2.
$$

- $Q_D$: conditional motion prior; its discriminator is trained with binary cross-entropy and a gradient penalty. Its reward is clipped-probability log-odds.
- $Q_A$: action-change, joint-limit, impact, foot-slip, ankle-roll and stumbling costs. Their combined reward is normalized by running standard deviation.
- $Q_H,Q_V$: explicit heading and planar-velocity tracking; validity masks exclude transitions without applicable instructions. A valid zero-velocity command means stop. Instruction-context changes interrupt corresponding bootstrapping.
- $\operatorname{sg}$ detaches a value from backpropagation. $L_{\mathrm{est}}$ updates the velocity estimator and shared depth encoder; policy gradients do not pass through the velocity estimate.

These are **critic-value weights in the actor loss**, not instantaneous reward weights. Training combines unsupervised behavioral learning, motion-prior regularization, physical shaping and supervised root-instruction/velocity objectives; it is not entirely reward-free. [Eq. 5–6 and Appendix A.3](https://arxiv.org/html/2610.15833v1#A1.SS3).

# Training algorithm

*High-level reconstruction from §§ 4.1–4.3 and Appendices A.3–A.5. This describes the training dependencies, not an asserted exact optimizer-call order. Latent-mixture sampling and implementation-level update details should follow the released code.*

```text
Inputs: 40 flat-ground LaFAN sequences, G1 simulator, varied terrains
Initialize actor pi, backward B, two forward networks F,
    discriminator D, scalar critic ensembles Q_D/Q_A/Q_H/Q_V,
    CNN+GRU depth encoder, velocity estimator E, target networks, replay

repeat online pretraining:
    reset/randomize terrain and simulator conditions as configured
    select behavior intent z and applicable root-instruction context
    build depth window and proprioception/action history
    visual <- CNN+GRU(depth window)
    velocity_hat <- E(history, visual)
    action <- pi(history, visual, stopgrad(velocity_hat), z, heading, velocity)
    step simulator; store transition and instruction validity/context in replay

    sample replay transitions and flat-ground motion-prior examples
    train conditional D with expert positives / policy negatives + gradient penalty
    update F and B with FB Bellman loss + B orthonormality regularization
    update scalar critics from motion-prior, physical, and valid ERI rewards
        preserve collected ERI contexts; mask invalid instruction transitions
    update actor using FB value + detached-scale auxiliary critic values
    update E and shared depth encoder using simulator-velocity MSE
        stop actor gradients through velocity_hat, not through direct vision input
    soft-update F/B targets at rate 0.01
    soft-update scalar-critic targets at rate 0.005

# Reported budget: 192M environment steps, about 10 h on 8 NVIDIA H200 GPUs
freeze learned parameters
retain actor, perception/velocity modules, and B for intent inference
```

The FB successor-measure bootstrap uses the **mean** of the two target-forward predictions; scalar critics use the **minimum** of their ensemble predictions. Deployment executes the actor mean rather than training-time action noise. [Appendix A.5](https://arxiv.org/html/2610.15833v1#A1.SS5).

# Inference and control class

Define $\mathcal P$ as normalization to the trained latent norm. The frozen backward representation supports:

$$
z_{\mathrm{track}}=\mathcal P\!\left(\frac1{L_t}\sum_{k=0}^{L_t-1}B(x^{\mathrm{ref}}_{t+k})\right),\quad
z_{\mathrm{goal}}=\mathcal P(B(x^\star)),\quad
z_{\mathrm{reward}}=\mathcal P\!\left(\frac1N\sum_i r(x_i)B(x_i)\right).
$$

Tracking uses up to **eight reference states**. Reward inference uses body states sampled from a replay distribution to evaluate the requested reward; it does not require an online trajectory optimizer or task-specific policy update.

| Deployment mode | Reference trajectory needed? | Classification |
| --- | --- | --- |
| Motion tracking | **Yes:** moving reference window specifies $z_t$ and reference-derived ERI | Reference-conditioned, even though the actor sees the encoded latent rather than the raw trajectory |
| Teleoperation | **Yes, online body targets:** retargeted commands use the tracking interface | Reference-conditioned / target-conditioned |
| Goal reaching | **No motion sequence:** a target body state specifies intent | Reference-free deployment |
| Reward inference | **No motion sequence:** a reward and replay states specify intent | Reference-free deployment |

Heading and planar-velocity instructions are used whenever valid. Goal-conditioned or random latents do not automatically receive reference-derived velocity commands. There is **no separate online full-body trajectory generator followed by a tracking policy**. [§ 4.4](https://arxiv.org/html/2610.15833v1#S4.SS4).

# Results and scope

- **Simulation:** seven terrain types with ten configured difficulty levels; tracking evaluation includes **994 unseen SOMA motions**. Table 1 reports **0.13 rad** joint-angle error, **0.21 m/s** root-velocity error, **6.7°** heading error and **61.4% recovery** for P-BFM on unseen motions. These are simulation metrics, not hardware course-completion rates.
- **Recovery definition:** heading error below 30° and velocity error at most 0.5 m/s within 5 s after a perturbation, sustained for at least 1 s and through rollout end. Trials that stay within tolerance also count. Recovery rate is not a generic get-up success rate.
- **Comparison caveat:** the seen-motion comparison uses different reference coverage for the released PMT checkpoint and P-BFM/UFO. The authors explicitly caution that this comparison is not strictly matched.
- **Real G1:** onboard RealSense D435i depth supports tracking, teleoperation, target-pose reaching, reward-driven stair-like traversal, and recovery near obstacles/stairs.
- **Parkour boundary:** the verified evidence is terrain adaptation and recovery. Do not equate this with validated vaulting, high-wall climbing, or long-horizon dynamic parkour skill chaining. Broader complex whole-body contacts remain future work.

[§§ 5–6 and Table 1](https://arxiv.org/html/2610.15833v1#S5).

# Distinction from Perceptive BFM / PMT

**P-BFM (RoboParty, arXiv 2610.15833)** learns an FB latent space and terrain-conditioned execution through online unsupervised RL. It supports reference-free goal/reward modes.

**[[Parkour/Perceptive BFM|Perceptive BFM / PMT]] (arXiv 2606.08059)** synthesizes terrain-conformal references offline, trains a teacher, and transfers behavior to a raw-reference-conditioned student. Its deployed motion command remains a reference trajectory. The similar names refer to different methods.

# Sources

- [Paper v1](https://arxiv.org/html/2610.15833v1): §§ 3–6; Fig. 2; Table 1; Appendices A.1–A.5.
- [Official project and demos](https://roboparty.github.io/P-BFM/).
- [Official repository](https://github.com/Roboparty/P-BFM).
