---
tags:
  - humanoid
  - locomanipulation
  - papers
  - active-perception
  - bfm
paper_date: 2026-06-17
paper: https://arxiv.org/abs/2606.18772
project: https://halomi-humanoid.github.io/
---

#humanoid #locomanipulation #papers #active-perception #bfm

**HALOMI: Learning Humanoid Loco-Manipulation with Active Perception from Human Demonstrations.** Zehui Zhao, Yuxuan Zhao, Gaojing Zhang, Chenxi Liu, Maolin Zheng, Wenzhao Lian. arXiv, 2026.
Paper: [arXiv 2606.18772](https://arxiv.org/abs/2606.18772). Project: [HALOMI](https://halomi-humanoid.github.io/). A separate official code repository was not verified from the viewed sources.
Related notes: [[LocoManipulation/LocoManipulation]], [[BFM/BFM-Zero losses]], [[LocoManipulation/GRAIL]], [[LocoManipulation/DiPLO]]

> [!summary] TL;DR
> Collect **head/hand motion and ego/wrist images without a humanoid**, align the images and action references to the robot, and fine-tune **π0.5** to predict sparse head-hand commands. A teacher/student controller plans in the **frozen BFM-Zero 128-D spherical latent space** to realize those targets. A separate analytic neck controller realizes head orientation. Coarse-to-fine **B-spline + CEM** reference adaptation compensates for the actual controller's tracking errors.

---

# Architecture

![[LocoManipulation/attachments/HALOMI-controller.png]]
*Original Fig. 4, PDF p. 4: manifold-constrained teacher/student controller and frozen BFM-Zero decoder. [Source](https://arxiv.org/pdf/2606.18772v1#page=4).*

## Key components

1. **Robot-free demonstrations.** UMI-style Pika Sense grippers and wearable egocentric sensing capture synchronized images, gripper values, and head/hand trajectories. Legs, feet and torso are not demonstrated as explicit control targets.
2. **Ego-view alignment.** Following EgoHumanoid, estimate a 3D scene from single-view depth, reproject to the humanoid camera viewpoint, and inpaint missing/disoccluded areas. This addresses camera-height and viewpoint differences; it is distinct from adapting the action trajectory.
3. **Controller-aware reference adaptation.** Replay a human-derived trajectory through the learned controller in simulation. Parameterize translational corrections for head and hands with B-splines. Use global coarse-to-fine optimization followed by local temporal-window corrections, evaluated by parallel rollouts and optimized with CEM. Accept the corrected full trajectory only if execution improves.
4. **High-level π0.5 VLA.** Fine-tune on aligned images, task language, and adapted action chunks. The output is relative head/left-hand/right-hand pose trajectories and gripper signals. Relative translations and rotations are anchored to their absolute poses before low-level execution.
5. **Body tracking in the BFM-Zero manifold.** The teacher sees privileged state, whole-body targets, and future references. It emits a 128-D latent projected onto BFM-Zero's sphere. The frozen BFM-Zero policy decodes it into joint commands. DAgger trains a deployable student from sparse head-hand errors and proprioceptive history.
6. **Analytic 3-DOF neck control.** The body controller tracks both hands' 6-DOF poses and the head's 3D position. Analytic IK maps desired head orientation to the added neck's yaw/pitch/roll. Otherwise a small gaze change can force unnecessary torso/leg motion on a G1 without an actuated neck.
7. **Asynchronous execution.** Image acquisition synchronizes cameras at 30 Hz; VLA action chunks are streamed as world-frame targets to the body controller at 50 Hz. The controller supplies the remaining whole-body coordination.

## Main features

- **Sparse interface, constrained completion:** head/hand targets underdetermine body motion; the pretrained latent prior restricts solutions to stable, natural behavior rather than aggressive raw-action tracking.
- **Active perception is an action:** the policy predicts head motion as well as manipulation, allowing gaze to change during approach and contact.
- **Execution-aware data correction:** references are corrected according to measured controller behavior, rather than assuming a perfectly tracking robot.
- **Two alignment problems are solved separately:** viewpoint reprojection for observations, rollout-based reference adaptation for actions.

# Controller-aware trajectory adaptation

![[LocoManipulation/attachments/HALOMI-reference-adaptation.png|650]]
*Original Fig. 5, PDF p. 5: rollout residuals, global/local B-spline correction, and parallel CEM evaluation. [Source](https://arxiv.org/pdf/2606.18772v1#page=5).*

Let $p_t^{\mathrm{ref}}$ stack the left-hand, right-hand and head target positions. With residual $r_t$, command $\tilde p_t=p_t^{\mathrm{ref}}+r_t$. Initialize the residual from tracking error and a feasibility projection:

$$
e_t=p_t^{\mathrm{ref}}-p_t^{\mathrm{exec},0},\qquad r_t^0=\Pi(G e_t),\qquad r=r^{\mathrm{global}}+r^{\mathrm{local}}.
$$

$G$ is a diagonal compensation gain; $\Pi$ constrains the correction. CEM optimizes B-spline control points by minimizing executed-position error to the **original desired trajectory**, plus smoothness regularization. It is not simply fitting the robot to its own corrected command. No differentiable simulator is required. Sec. III-C, Eqs. 2-4.

# Training objective

The teacher is trained with head/hand tracking rewards and smoothness regularization while BFM-Zero stays frozen. DAgger minimizes latent action mismatch on student-visited states:

$$
L_{\mathrm{stu}}=\left\|\pi_{\mathrm{stu}}(o_t^{\mathrm{stu}})-\operatorname{sg}\left[\pi_{\mathrm{tea}}(o_t^{\mathrm{tea}})\right]\right\|_2^2.
$$

The student uses deployable head-hand target errors and proprioceptive history; the teacher can use privileged state and future whole-body references. The high-level VLA is trained separately from the low-level tracking policy. See Secs. III-B and III-D; the equation above makes the fixed-label role of teacher outputs explicit.

# Training algorithm

*Reconstructed from Secs. III-B to III-D; schematic pseudocode, not a verbatim published algorithm. Optimizer settings not specified here are omitted.*

```text
Require: pretrained BFM-Zero, >6000 curated motion sequences, human demonstrations
freeze BFM-Zero parameters

repeat teacher training:
    sample whole-body reference and simulate tracking
    teacher sees privileged state + whole-body/future reference targets
    z <- project_to_BFM_sphere(teacher(observation))
    joint_commands <- frozen_BFM_Zero(z, robot_state)
    RL-update teacher from head/hand tracking + smoothness rewards

freeze teacher
repeat DAgger distillation:
    roll out student using head-hand targets + proprioceptive history
    query teacher at the visited states with its privileged observations
    update student by latent-action squared-error imitation
freeze deployable student controller

for each human demonstration:
    reproject ego images to robot viewpoint; inpaint missing regions
    execute raw head-hand references in simulation from the fixed start
    initialize feasible translational residual from tracking errors
    for global coarse-to-fine stages, then local temporal windows:
        represent residual with B-spline control points
        repeat CEM iterations:
            sample candidate control points
            execute candidates with frozen controller in parallel
            score original-target tracking error + smoothness
            refit candidate distribution to lowest-cost elites
    replay complete adapted trajectory
    retain adaptation only if it improves execution

form relative head/hand action chunks and gripper labels
fine-tune π0.5 on aligned visual observations, language and adapted chunks
```

# Results and limitations

- **Real Unitree G1 with an added 3-DOF neck.** Three quantitative tasks: Bag Transfer **90%**, Pick Bread and Place **85%**, Transfer Towel to Basket **80%**; mean **85%**. Each setting uses 20 rollouts. Tossing and Squat-and-Grasp are qualitative demonstrations, not part of that mean.
- **Data:** 102, 95 and 96 human demonstrations for the three quantitative tasks, respectively.
- **Ego alignment ablation:** Bag Transfer falls from 90% to 10% without alignment. Controller-aware adaptation reduces the reported tracking errors by about 6.7% on average; not all gains come from VLA scaling.
- **Not video-only retargeting:** the data collection interface explicitly measures sparse motion and gripper state. Body completion is learned through BFM-Zero and tracking, not recovered from monocular video.
- **Dependencies:** pretrained BFM-Zero, robot-specific neck/hardware calibration, a simulator/controller loop for reference adaptation, and reliable world-frame tracking targets.

# Sources

- [Paper](https://arxiv.org/html/2606.18772v1): Secs. III-A to III-D and IV-A to IV-C, Figs. 4-5, Table I.
- [Official project](https://halomi-humanoid.github.io/). Figures embedded locally from the paper.
