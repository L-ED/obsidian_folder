---
tags:
  - humanoid
  - locomanipulation
  - papers
  - diffusion
  - rl
paper_date: 2026-10-17
paper: https://arxiv.org/abs/2610.24847
project: https://atarilab.github.io/diplo-website/
---

#humanoid #locomanipulation #papers #diffusion #rl

**DiPLO: Self-distilled Diffusion Planning for Loco-manipulation.** Shafeef Omar, Sebastian Sanokowski, Elham Daneshmand, Dian Yu, Daniel Cremers, Cordelia Schmid, Majid Khadiv. arXiv, 2026.
Paper: [arXiv 2610.24847](https://arxiv.org/abs/2610.24847). Project: [ATARI Lab DiPLO](https://atarilab.github.io/diplo-website/). The viewed project page marks code and dataset links as forthcoming; no released implementation was verified.
Related notes: [[LocoManipulation/LocoManipulation]], [[LocoManipulation/Weave]], [[LocoManipulation/OmniContact]], [[LocoManipulation/GRAIL]]

> [!summary] TL;DR
> DiPLO separates **motion planning** from **stabilizing execution**. A DiT diffusion planner jointly generates future robot/object motion; a single RL tracker executes it. **SD:DPO** removes the planner's dependence on an IK-retargeted task reference, then **DA:PPO** improves task completion with the tracker frozen. The key distinction is between generating trackable motion and generating motion that actually places the object at the goal.

---

# Architecture

![[LocoManipulation/attachments/DiPLO-pipeline.png]]
*Original paper Fig. 2, PDF p. 2. Figure extracted from the PDF at higher resolution than the HTML asset. [Source](https://arxiv.org/pdf/2610.24847v1#page=2).*

## Key components

1. **Dynamically feasible training corpus.** Start from 29 IK-retargeted demonstrations, reported as 2.7 minutes of source motion. Sampling-based trajectory optimization (**SBTO**) refines them under dynamics/contact constraints from perturbed initial conditions and different seeds. Mirroring and box quarter-turn symmetries enlarge the corpus. The project reports 7,184 feasible robot motions after augmentation. This is more than straightforward IK replay.
2. **Diffusion motion generator $G_\phi$.** Predict a 64-frame robot/object state chunk from current/history state, goal, and initially a kinematic reference. The planner generates **motion states**, not direct torques or joint actions. Per-frame network features include robot motion and object pose; root/object rotations use diffusion on $SO(3)$ rather than Euclidean noise alone.
3. **Generalist RL tracker $\pi_\theta$.** Train separately with PPO on feasible motion references. The tracker sees current robot state and future reference features at offsets {1, 2, 4, 8}. Its residual joint outputs are added to reference joint positions and sent to PD control. Freeze this policy during both planner post-training stages.
4. **SD:DPO: remove the task-prior input.** A student receives history + goal with the reference token nulled. A reference-conditioned teacher supplies denoising targets at contexts encountered in closed-loop simulation. Matching happens on the **same noisy proposal and diffusion level**, with gradients through the student only. It is not simply behavior cloning the teacher's final joint action.
5. **DA:PPO: improve task completion.** Treat individual reverse-diffusion decisions as actions in an augmented MDP. Execute each generated plan through the frozen tracker, attach the resulting execution reward to the final denoising decision, and propagate it backward through the denoising chain with the augmented value recursion. A maximum-entropy log-ratio regularizer preserves exploration/diversity while optimizing task return.
6. **Receding-horizon execution.** Generate a future chunk, execute a prefix, update history from measured execution, and replan. The real tracker runs at **50 Hz**, PD at **200 Hz**, and the generator reaches about **12.5 Hz** with **10 denoising steps**. A 64-frame chunk spans **1.28 s**.

## Denoiser block scheme

![[LocoManipulation/attachments/DiPLO-denoiser.png]]
*Original Fig. 6, PDF p. 15: diffusion Transformer and timestep-modulated blocks. [Source](https://arxiv.org/pdf/2610.24847v1#page=15).*

- MLP embeddings tokenize the noisy target chunk, kinematic reference, measured state history/current state, and goal. Time-series tokens receive positional encodings.
- **Joint self-attention** mixes conditioning and target tokens; the appendix specifies token conditioning rather than a separate cross-attention path.
- The diffusion timestep enters via adaptive normalization, with zero-initialized modulation. The configured model has **4 layers, 4 heads, width 256, feed-forward width 1024**, about **5.1M parameters**.
- Euclidean features use cosine variance-preserving diffusion and $v$-prediction. Rotations use an isotropic $SO(3)$ process and tangent-noise prediction. Input rotations have continuous 6D encodings.

# Training objectives

## Pretraining

Supervise the denoiser on feasible motion chunks, conditioning on measured history, goal and IK reference; mask the reference token in 50% of examples. Use group-weighted smooth-L1 losses for Euclidean and rotational prediction targets (Appendix B). Separately train the tracking policy with PPO motion-tracking rewards.

## SD:DPO

The main-text distillation term is

$$
L_{\mathrm{distill}}=\mathbb E\left[\|\hat v_{\phi}^{k,\emptyset}-\operatorname{sg}(\hat v_{\bar\phi}^{k,\mathrm{IK}})\|^2+\|\hat\epsilon_{\phi}^{R,k,\emptyset}-\operatorname{sg}(\hat\epsilon_{\bar\phi}^{R,k,\mathrm{IK}})\|^2\right].
$$

Here $\emptyset$ removes the reference, IK retains it, $k$ is the sampled diffusion level, and the two terms cover Euclidean and rotational predictions. Buffered proposals and noisy inputs are detached. Retain the original supervised pretraining loss and an anchor loss to a frozen pretrained copy; Sec. IV-C describes an EMA teacher update. Failure-associated proposals remain in the learning buffer.

> [!note] Source detail to resolve before implementation
> Fig. 2 and Appendix J describe same-network/same-weight teacher and student passes with different conditioning, while Sec. IV-C explicitly describes an EMA teacher plus a separate frozen anchor. The pseudocode below follows the main-text Sec. IV-C description. A released implementation is needed to resolve this difference precisely; the frozen tracker is consistent across the descriptions.

## DA:PPO

The augmented process includes noisy chunks and denoising levels, not only physical environment states. The PPO loss uses reverse-kernel importance ratios and a corrected advantage accounting for the changing log-ratio regularizer (Sec. III-C, Eq. 8). **Ordinary action-level PPO plus a generic entropy bonus is not an equivalent specification.** The planner and its critic are updated; the execution tracker remains frozen.

# Training algorithm

*Reconstructed from Secs. III-C, IV-B to IV-D and Appendix J. This is explanatory pseudocode; exact DA:PPO surrogate and weights are in the source.*

```text
Require: IK robot/object references, simulator, goal representation
D <- SBTO variations of IK motions + mirror / object-symmetry augmentation
train tracker πθ with PPO to follow feasible references D
train DiT planner Gφ on D using mixed Euclidean / SO(3) denoising losses
    condition on state history, goal and IK reference
    null reference token in 50% of pretraining examples
freeze πθ
anchor <- frozen pretrained planner
teacher <- pretrained planner                         # main-text EMA variant

repeat SD:DPO iterations:
    hold collection student weights fixed
    collect closed-loop contexts:
        student_plan <- Gφ(history, goal, null_reference)
        teacher_plan <- teacher(history, goal, IK_reference)
        execute prefix of either plan with probability 1/2 through frozen πθ
        store student_plan, starting context and IK_reference regardless of choice
        keep buffered proposals even if execution later fails
    for buffered proposal / context:
        noisy_plan <- corrupt(stopgrad(student_plan), sampled noise level k)
        target <- stopgrad(teacher(noisy_plan, k, context, IK_reference))
        prediction <- Gφ(noisy_plan, k, context, null_reference)
        loss <- Euclidean + rotation prediction matching
                + original supervised loss + frozen-anchor regularization
        update student; update teacher by EMA as specified in Sec. IV-C

repeat DA:PPO iterations:
    sample reverse-diffusion trajectories conditioned on history + goal only
    execute a plan prefix with frozen tracker; collect task reward
    build augmented denoising transitions
    assign physical reward to final denoising transition
    compute regularized values / GAE through the denoising chain
    update planner and augmented critic with DA:PPO (Sec. III-C)
return post-trained planner and unchanged tracker
```

# Results and scope

- **Simulation pick-carry-place:** approximately **45% → 99%** task success after both post-training stages. Survival and task success are separate metrics; surviving without dropping the object does not ensure correct placement.
- **Real 29-DOF G1:** **10/10** repeated-goal executions and **5/5** distinct-goal executions in Table VII. These are small hardware evaluations, not a 99% hardware success estimate.
- **Perception assumption:** encoders/IMU provide proprioception; an external motion-capture system supplies robot base and object poses. This is not an RGB-only autonomous perception system.
- **Transfer:** no real-world fine-tuning is reported. Novel-goal and additional kicking/push-pull evaluations should not be conflated with the real pick-carry-place trials.
- **Relation to other notes:** [[LocoManipulation/Weave]] learns a contact-aware reference executor; DiPLO additionally learns and post-trains a goal-conditioned planner. [[LocoManipulation/OmniContact]] uses a heuristic contact-flow generator instead of a learned diffusion planner.

# Sources

- [Paper](https://arxiv.org/html/2610.24847v1): Secs. III-C, IV, V-G to V-I; Tables VII-VIII; Appendices A-B and J.
- [Official project](https://atarilab.github.io/diplo-website/). Figure images extracted from the author PDF.
