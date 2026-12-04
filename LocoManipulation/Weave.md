---
tags:
  - humanoid
  - locomanipulation
  - papers
  - retargeting
  - dexterous-manipulation
paper_date: 2026-09-15
paper: https://arxiv.org/abs/2609.16683
project: https://xiaohu-art.github.io/Weave/
---

#humanoid #locomanipulation #papers #retargeting #dexterous-manipulation

**Weave: Learning Whole-Body Dexterous Loco-Manipulation from Human-Object Interactions.** Liu Cao, Xingze Wu, Jingzhi Cui, Botian Xu, Mingzhi Pei, Ruoqu Chen, Mengdi Xu. arXiv, 2026.
Paper: [arXiv 2609.16683](https://arxiv.org/abs/2609.16683). Project: [Weave](https://xiaohu-art.github.io/Weave/). Code: [xiaohu-art/Weave](https://github.com/xiaohu-art/Weave). Dataset is linked from the official project.
Related notes: [[LocoManipulation/LocoManipulation]], [[LocoManipulation/GRAIL]], [[LocoManipulation/DiPLO]], [[LocoManipulation/OmniContact]]

> [!summary] TL;DR
> Weave turns captured **SMPL-X human/object interactions** into complete robot references using **whole-body IK → contact-aware arm/finger refinement → Kimodo approach completion**. One **PPO-trained, geometry/contact-aware SimBaV2 policy** then coordinates 29 body and 12 actuated finger joints across nine objects. **Evaluation is entirely in simulation** with ground-truth object pose and odometry; the paper does not establish real-hardware transfer.

---

# Architecture

![[LocoManipulation/attachments/Weave-pipeline.png]]
*Original paper Fig. 2, PDF p. 3: reference construction and contact-rich policy architecture. [Source](https://arxiv.org/pdf/2609.16683v1#page=3).*

## Key components

1. **Captured interaction input.** Each demonstration pairs SMPL-X human body/hand motion with the manipulated object's trajectory. It describes an interaction near the object, which does not automatically include a feasible approach from farther away.
2. **GMR-style whole-body inverse kinematics.** Align selected G1 links with human counterparts. Constrain pelvis position in the horizontal plane and determine height using ground contact instead of a single scale calibration. Joint-limit, velocity and acceleration penalties encourage feasible, smooth references. This establishes gross body/arm motion but not a stable grasp.
3. **Contact-aware arm and finger refinement.** Optimize arm and finger joints together, keeping pelvis/legs at the IK solution. Pull expected-contact fingertips to the corresponding nearest object-surface points, maximize a differentiable force-closure approximation, and penalize penetration. Contact attraction alone can produce a touching configuration that cannot resist object disturbances.
4. **Approach completion with Kimodo.** Generate a locomotion prefix constrained to end at the initial interaction pose/heading. Concatenate approach and interaction trajectories. Different approach azimuths yield multiple references: three prefixes per training interaction and five per test interaction in the reported construction.
5. **Explicit contact annotation.** For each robot link, distance to the object surface yields a ternary label: **contact (+1), neutral (0), separated (-1)**. The neutral band prevents ambiguous near-contact states from imposing a hard contact objective.
6. **Reference-conditioned unified policy.** Encode and concatenate proprioception, object geometry/state, and short-horizon robot/object/contact references. The object descriptor contains ground-truth relative pose, fingertip-to-surface vectors, object-contact flags and **BPS-SDF geometry features**. A **SimBaV2** backbone maps these features to body and proximal-finger joint-position targets.
7. **Asymmetric critic and physics execution.** The critic receives privileged base velocity and tracked-body poses beyond actor observations. Joint PD control executes actions at **50 Hz** with **200 Hz simulation**. The actor commands **29 body + 12 finger DOFs**; distal/intermediate finger joints follow fixed mimic couplings in the underactuated Inspire hands.

## Main features

- **Contact survives the embodiment change:** arm/finger refinement optimizes grasp quality, not just body-pose similarity.
- **Complete task references include approach:** the policy learns to arrive at contact rather than starting with hands already positioned.
- **Geometry is a policy input:** a shared policy can condition on different object surfaces rather than assigning a separate policy to every object.
- **Body and fingers are controlled together:** locomotion, object motion and dexterous contact share one tracking objective, without a frozen locomotion decoder or a separately trained high-level task planner.

# Training objectives

## Reference refinement

The hand objective in Sec. IV-B combines contact attraction, negative force-closure quality, penetration penalties and regularization:

$$
L_{\mathrm{hand}}=\lambda_a L_{\mathrm{attract}}-\lambda_q\hat Q_{\mathrm{FC}}+\lambda_p L_{\mathrm{penetration}}+L_{\mathrm{reg}}.
$$

$\hat Q_{\mathrm{FC}}$ approximates the weakest disturbance wrench the grasp can resist using sampled wrench directions and feasible forces in a linearized friction cone with soft-finger torsion. This is a grasp optimization criterion; it is not direct measured force control at deployment.

## Policy learning

$$
r_t=\sum_{i\in\mathcal I}w_i\exp(-e_{t,i}/\sigma_i^2)+w_{\mathrm{opp}}r_t^{\mathrm{opp}}+w_c r_t^{\mathrm{contact}}+r_t^{\mathrm{regularization}}.
$$

- Tracking terms cover pelvis pose, tracked-body pose and object pose.
- **Hand opposition** rewards the thumb and opposing fingers being on different sides of the object when a grasp is expected.
- **Contact matching** compares desired contact/separation with normalized simulated contact-force magnitude, ignoring neutral reference labels.
- Regularization penalizes foot sliding, action variation and non-finger joint-limit violations. See Table I and Eqs. 8-9.

Policy/value training uses PPO. **Muon** updates 2D weight matrices; **AdamW** updates biases and other parameters. Reference-state initialization and early termination keep on-policy rollouts close to feasible interaction references.

# Training algorithm

*Reconstructed from Sec. IV-B to IV-C. Not a verbatim algorithm or reproduction-ready configuration; numeric thresholds and optimizer settings are defined in the paper/code.*

```text
Require: paired SMPL-X / object-motion demonstrations, meshes, G1 + Inspire model
references <- empty
for each captured interaction:
    robot_motion <- GMR-style whole-body IK(human_motion)
    hold pelvis and leg configuration fixed
    refine arm/finger joints using attraction + force closure + penetration losses
    for sampled approach azimuths:
        prefix <- Kimodo(path, terminal interaction pose / heading)
        reference <- concatenate(prefix, refined interaction, object trajectory)
        annotate per-link contact / neutral / separated states
        add reference to appropriate training or held-out split

initialize unified SimBaV2 actor and privileged critic
repeat PPO training iterations:
    sample object / reference / phase across parallel environments
    reset robot and object from reference state; randomize dynamics
    roll out actor using proprioception, geometry/object state and future reference
    apply body + proximal-finger PD targets
    compute robot/object tracking + opposition + contact matching + regularization
    terminate on excessive tracking error or sustained missing expected contacts
    estimate advantages and PPO actor/value losses
    optimize 2D weight matrices with Muon; remaining parameters with AdamW
return unified reference-conditioned body-and-hand policy
```

# Results and scope

- **Nine objects**, including boxes, chairs, tables, a tripod, floor lamp and clothes stand.
- **Reference splits:** 7,869 training trajectories / 19.56 h, and 1,605 test trajectories / 3.67 h. Test references have broader approach-prefix variation; this is **held-out sequence generalization**, not evidence of arbitrary unseen-object generalization.
- **Reported success:** approximately **92.5%** on trained interactions and **65.0%** on held-out sequences, without additional training. These numbers come from simulation. The project’s physically executed rollouts refer to physics-simulated executions, not robot hardware trials.
- **Multi-object benefit:** the unified policy matches or improves success relative to single-object specialists across the nine objects, though imitation error and task success do not always move together.
- **Deployment gaps:** ground-truth odometry/object pose must be replaced with estimation or a perception-distilled student. Contact-rich sim2real transfer is not evaluated. Underactuated hands limit finger fidelity; heavy/highly articulated objects are outside the evaluated range.
- **Planning boundary:** references must be supplied. Choosing/composing interactions with a task planner or VLA remains future work; compare [[LocoManipulation/DiPLO]] and [[LocoManipulation/OmniContact]].

# Sources

- [Paper](https://arxiv.org/html/2609.16683v1): Secs. IV-V and conclusion/limitations; Fig. 2, Table I.
- [Official project](https://xiaohu-art.github.io/Weave/) and [repository](https://github.com/xiaohu-art/Weave). The embedded architecture is an original paper figure.
