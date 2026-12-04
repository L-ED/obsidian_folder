---
tags:
  - humanoid
  - locomanipulation
  - papers
  - contact
  - hierarchical-rl
paper_date: 2026-06-24
paper: https://arxiv.org/abs/2606.26201
project: https://omnicontact.github.io/
---

#humanoid #locomanipulation #papers #contact #hierarchical-rl

**OmniContact: Chaining Meta-Skills via Contact Flow for Generalizable Humanoid Loco-Manipulation.** Runyi Yu, Xiaoyi Lin, Ji Ma, Yinhuai Wang, Koukou Luo, Jiahao Ji et al. Noitom Robotics / HKUST and collaborators; arXiv, 2026.
Paper: [arXiv 2606.26201](https://arxiv.org/abs/2606.26201). Project: [OmniContact](https://omnicontact.github.io/). Code links: [OmniContact](https://github.com/Ingrid789/OmniContact), [sim2sim](https://github.com/Ingrid789/OmniContact_sim2sim).
Related notes: [[LocoManipulation/LocoManipulation]], [[LocoManipulation/DiPLO]], [[LocoManipulation/Weave]]

> [!summary] TL;DR
> A **contact-flow interface** connects a lightweight heuristic generator (**CF-Gen**) to a single learned controller (**CF-Track**). Contact flow carries sparse future body targets and binary end-effector contact timing. Hand-designed phases, object-centric IK and interpolation generate commands; PPO + an adversarial motion prior train the executor. Closed-loop object-error monitoring triggers replanning after failed contact or a dropped object.

---

# Architecture

![[LocoManipulation/attachments/OmniContact-pipeline.png]]
*Original pipeline diagram: PDF Fig. 2 on p. 5 (the HTML rendering labels the overview figure differently). [PDF source](https://arxiv.org/pdf/2606.26201v1#page=5).*

## Key components

1. **Contact flow (CF).** At time $t$, specify sparse body targets and binary contacts over nonuniform future offsets:
   $$F_t=\{(b_{t+\tau},c_{t+\tau})\}_{\tau\in\mathcal T},\qquad c_{t+\tau}\in\{0,1\}^{4}.$$
   $b$ contains wrist, torso and ankle targets; $c$ specifies four end-effector contact states. The paper uses $\mathcal T=\{0,1,2,3,4,8,12,16,24,32,50\}$. Transform targets into the current torso-yaw frame. The representation retains interaction timing without prescribing every joint at every instant.
2. **CF-Gen phase templates.** Select a reusable skill template, for example approach → pre-grasp/contact → lift → carry → release. A stage state chooses the active object, skill and goal. These templates are designed, not learned by a VLA.
3. **Object-centric keyframes and constrained IK.** Determine ankle/wrist targets from approach geometry and contact anchors. Solve for pelvis height, pelvis pitch and joint posture, excluding waist roll/yaw from optimization. The IK objective minimizes end-effector error plus nominal-posture regularization, with at most 20 iterations. Pure locomotion phases can use ankle targets and a nominal joint posture without contact IK.
4. **Interpolation and CF extraction.** LERP interpolates translations/joints; SLERP interpolates orientations. Convert the dense synthesized motion to sparse future contact-flow commands at the specified offsets. Dense kinematics are an intermediate planning representation, not the low-level tracking contract.
5. **CF-Track unified executor.** A single policy observes CF targets, five recent robot/object observations, and previous actions. Object state includes relative 6D pose and box dimensions. The policy outputs low-level motor commands, learning to stabilize the humanoid around imperfect kinematic plans. The actor/critic are MLPs with hidden sizes [512, 256, 128] in the reported configuration.
6. **AMP regularization.** Train a discriminator from motion/state windows to supply an adversarial motion-prior reward. It complements target tracking: contact-flow rewards specify task motion; AMP regularizes movement style and dynamics-compatible behavior.
7. **Closed-loop chaining and recovery.** At 50 Hz compare observed versus predicted object state. If error exceeds a threshold, abort/replan from the current state; otherwise advance completed phases. A VLM can supply semantic skill/goal decomposition above this interface, but the contact generator remains heuristic.

## Main features

- **Explicit, interpretable contact timing:** the planner can reason about when hands/feet should contact without generating a full dynamically feasible joint trajectory.
- **One executor across interaction modes:** carrying, pushing, kicking and locomotion share CF-Track rather than separate specialists.
- **Recovery is part of execution:** a dropped/moved object changes the next synthesized plan, rather than forcing continued tracking of a stale clip.
- **Important boundary:** CF-Gen uses kinematic heuristics and the controller handles physical execution; this is not online whole-body kinodynamic trajectory optimization.

# Training objective

CF-Track uses

$$
r_t=\lambda_{\mathrm{track}}r_t^{\mathrm{track}}+\lambda_{\mathrm{amp}}r_t^{\mathrm{amp}}+\lambda_{\mathrm{reg}}r_t^{\mathrm{reg}}.
$$

Tracking rewards constrain the sparse body/object/contact behavior, AMP encourages human-like movement, and regularization penalizes abrupt actions. The task/AMP balance controls the trade-off between accurate interaction and plausible motion. Training data come from the collected MoCap-based HOI corpus; synthesized CF-Gen targets enable execution in novel configurations at inference. See Sec. 3.3 and Appendix D.

# Training algorithm

*Reconstructed from Sec. 3.3 and Appendix D. The high-level planner is heuristic; its parameters are not trained by the following PPO loop.*

```text
Require: MoCap-based HOI reference corpus and contact annotations
initialize unified CF-Track actor, critic and AMP discriminator
repeat training iterations:
    sample reference interactions / states in parallel simulation
    derive future contact-flow targets and robot/object observation histories
    roll out CF-Track; collect transitions and policy motion windows
    compute target-tracking and motion-regularization rewards
    compute AMP reward from discriminator
    form combined rewards and PPO advantages / value targets
    update actor and critic with PPO
    train AMP discriminator using reference and policy/replay windows
return unified contact-flow executor
```

## Execution and replanning pseudocode

```text
select object, skill and goal (optional VLM task decomposition)
while task unfinished:
    choose next phase template
    generate object-centric end keyframe; solve contact IK where needed
    interpolate keyframes and attach contact labels
    while phase active:
        CF <- query future targets in current torso-yaw frame
        execute CF-Track(CF, robot/object history)
        if observed object deviates beyond failure threshold:
            discard current segment; replan from measured state
        if phase complete:
            advance phase / object / skill
```

# Results and deployment scope

- **Simulation Table 2:** Carry Box **98.7%**, Push Suitcase **82.5%**, final Stack Boxes stage **56.5%**, final Push-Stack Boxes stage **76.5%**. Stage-wise and full-task success should not be merged into one number.
- **Long-horizon tests:** the paper includes continuous-goal/replanning protocols, including 40-minute simulated executions. These are not 40-minute hardware success claims.
- **Hardware is demonstrated:** Appendix D.1 specifies deployment on **Unitree G1**, after MuJoCo sim2sim checks. **Noitom motion capture tracks pelvis and object at 100 Hz; the policy runs at 50 Hz.** The main numerical comparison is explicitly simulated.
- **Training:** Isaac Lab, four RTX 4090 GPUs, 4,096 environments per GPU, approximately 36 hours for a typical run. These figures describe the reported configuration, not minimum resource requirements.
- **Limitations:** hand-designed phases and contact anchors; rule-based planning struggles with highly dynamic situations. Underactuated grippers limit dexterity. External object/root tracking is required by the reported hardware setup.

# Sources

- [Paper](https://arxiv.org/html/2606.26201v1): Secs. 3.2-3.5, Table 2, Appendix C.4 and D.1-D.2.
- [Official project](https://omnicontact.github.io/) and repositories linked there. The architecture figure is an original paper asset.
