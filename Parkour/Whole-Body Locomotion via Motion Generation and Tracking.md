---
tags:
  - parkour
  - humanoid
  - papers
  - diffusion
  - rl
paper: https://arxiv.org/abs/2604.17335
project: https://wholebodylocomotion.github.io/
venue: IEEE Robotics and Automation Letters 2026
---

#parkour #humanoid #papers #rl

**Learning Whole-Body Humanoid Locomotion via Motion Generation and Motion Tracking**. Zewei Zhang, Kehan Wen, Michael Xu, Junzhe He, Chenhao Li, Takahiro Miki, Clemens Schwarke, Chong Zhang, Xue Bin Peng, and Marco Hutter. IEEE Robotics and Automation Letters (RA-L), 2026. Technical details below follow arXiv v2 (12 July 2026).

[arXiv 2604.17335](https://arxiv.org/pdf/2604.17335) · [Project](https://wholebodylocomotion.github.io/) · [Author page](https://xbpeng.github.io/projects/Humanoid_Parkour/index.html)

No official implementation link was listed on the two project pages checked.

Related notes · [[Parkour/Parkour Methods|Parkour Methods]] · [[Parkour/Generate, Track, Improve|Generate, Track, Improve]] · [[Parkour/OmniRetarget|OmniRetarget]]

> [!summary] TL;DR
> A diffusion model proposes terrain-aware references. Freeze the generator and fine-tune the PPO tracker in closed loop so it can handle imperfect references.

---

# Architecture

![[Parkour/attachments/Whole-Body-Locomotion-pipeline.png]]
*Original paper Fig. 2, PDF p. 3: data preparation → independent pretraining → closed-loop tracker fine-tuning. Extracted from the [v2 PDF](https://arxiv.org/pdf/2604.17335v2#page=3); diagram content and aspect ratio preserved.*

A diffusion generator produces short whole-body references from terrain height samples, desired heading, and recent robot states. A separate perceptive RL tracker converts those references into low-level actions. The generator supplies the motion pattern. The tracker sees the terrain too, so it can adjust execution when a generated reference has artifacts. [Paper, §§ II–III](https://arxiv.org/pdf/2604.17335)

# Key components

1. **Build terrain-paired data.** Use **GVHMR** to recover human motion from video; combine it with public motion datasets, then retarget with a **contact-constrained IK solver**. Terrain placement is manual after retargeting. The initial collection is approximately five minutes. Align obstacles with the references and vary the geometry through kinematic optimization. Use simulated tracking rollouts to refine the kinematic references into feasible robot trajectories. The resulting pretraining set contains about one hour of motions.
2. **Pretrain both components.** Fit the diffusion generator to terrain-paired trajectories. Train a DeepMimic-style PPO tracker on the same motion library using imitation and regularization rewards. Corrupt terrain and state inputs to improve robustness.
3. **Fine-tune the tracker in closed loop.** Freeze the generator and let it condition on the last two observed robot-state frames. Train the tracker on the generated references while varying heading commands and terrain geometry. A heading reward complements imitation and regularization. This stage exposes the tracker to generation errors it would rarely see when training on curated clips. [Paper, § III](https://arxiv.org/pdf/2604.17335)

## Generator-to-tracker interface

| Component | Inputs | Outputs / role |
| --- | --- | --- |
| MDM-style diffusion generator | Target heading, terrain height scan, past **two measured robot-state frames** | **25 frames / 0.5 s** of root position (3), root quaternion (4), joint positions (23), and body-link positions (23 × 3). It predicts kinematic references, not torques. |
| Perceptive PPO tracker | Reference velocities, 23 joint positions/velocities, nine key-body positions; five proprioception frames; **17 × 11** terrain samples | **23 target joint positions**. Terrain input lets execution depart from an unsafe reference. |
| Onboard perception | Livox MID360 LiDAR and IMUs | **DLIO** base pose and **Elevation Mapping CuPy** terrain map, supplied to motion generation and tracking. |

**Training versus deployment.** The modules are pretrained independently. In the final RL stage only the tracker is updated; the diffusion generator is frozen. Conditioning uses executed robot states, so tracking error feeds back into the next reference. At deployment, two denoising steps and TensorRT give approximately 20 ms generation latency; a 0.5 s prediction is refreshed every 0.25 s. The generator runs on Jetson Thor; tracking and remaining onboard modules run on the G1's Jetson Orin. [Paper §§ III-B–D](https://arxiv.org/html/2604.17335v2#S3).

# Training objective

For the generator, supervised sequence reconstruction is augmented with **velocity, joint-consistency, and terrain-penetration losses**. The paper describes these terms by reference to prior work; it does not give a new full weighted loss specification here. Height scans and history inputs are perturbed during training.

For tracker PPO:

$$
R_{\mathrm{pre}}=r_{\mathrm{mimic}}+r_{\mathrm{reg}},\qquad
R_{\mathrm{post}}=r_{\mathrm{mimic}}+r_{\mathrm{reg}}+r_{\mathrm{task}}.
$$

- $r_{\mathrm{mimic}}$: base pose/velocity, joint position/velocity, and key-body position tracking.
- $r_{\mathrm{reg}}$: action changes, joint/velocity/torque limits, torque magnitude, and body acceleration.
- $r_{\mathrm{task}}$: alignment of base velocity with the requested heading. It adds goal-directed behavior while retaining imitation guidance.

[Paper Eqs. 1–2 and Table I](https://arxiv.org/html/2604.17335v2#S3.T1).

# Training algorithm

*Explanatory reconstruction of §§ III-A–C, not a verbatim published algorithm. Optimizer settings and stopping thresholds not specified in these sections are omitted. $G_\phi$ denotes the generator; $\pi_\theta$ the tracker.*

```text
Inputs: human videos / motion clips, terrain meshes, robot simulator
human_motion <- GVHMR(video) + public motion data
robot_motion <- contact-constrained IK(human_motion)
manually align terrain with robot_motion
train DeepMimic-style tracking policies on retargeted clips
D <- record their dynamically feasible simulated executions

for terrain-geometry variations of existing clips:
    vary obstacle height; insert small boxes
    optimize motion for penetration and smoothness
    train a tracking policy on the augmented references
    append recorded feasible executions to D
# approximately 5 min of original clips -> approximately 1 h of D

initialize generator G_phi and generalist tracker pi_theta
# Independently pretrain both modules on D:
repeat generator pretraining:
    sample reference sequence with terrain
    derive heading from base displacement
    condition on terrain and first two motion frames; perturb inputs
    update phi using reconstruction + geometric losses
repeat tracker pretraining:
    collect simulated rollouts tracking references sampled from D
    compute mimic + regularization rewards
    update theta with PPO

freeze phi
repeat tracker fine-tuning:
    randomize terrain geometry, heading, initial state and observation noise
    collect closed-loop rollouts:
        history <- last two measured robot-state frames
        reference <- G_phi(history, terrain, heading; 2 denoising steps)
        execute pi_theta(reference, proprioception history, terrain)
        regenerate references from executed states, not prior predictions
        reward <- mimic + regularization + heading tracking
    update theta with PPO; keep phi unchanged

Output: frozen generator and fine-tuned perceptive tracker
```

**Why the last stage matters:** curated references and generated references have different error distributions. Closed-loop fine-tuning teaches the tracker to handle generation artifacts, noisy state estimates, and terrain mismatches. Contrast with [[Parkour/Generate, Track, Improve|Generate, Track, Improve]], which improves the generator using execution feedback.

# Deployment and evidence

The G1 uses LiDAR and IMU for state estimation and elevation mapping. The generator predicts a 0.5 s segment and replans every 0.25 s at deployment. Two denoising steps and TensorRT reduce inference latency. Hardware demonstrations include a 75 cm box, consecutive vaulting hurdles, stairs, and a mixed course. [Paper, §§ III-D and IV, Fig. 3](https://arxiv.org/pdf/2604.17335)

## Quantitative simulation evidence

Table III compares the same fine-tuned tracker with fixed references against online generation; each setting uses 500 simulated robots with randomized initial states. These means are over tested terrain configurations, not hardware success estimates.

| Task | Fixed-reference tracker | Tracker + generator |
| --- | ---: | ---: |
| Box climbing | 85.9% | 98.7% |
| Vaulting | 80.5% | 99.0% |
| Stair ascent | 84.5% | 99.7% |

At an 80 cm box, success changes from 23.0% to 96.2%; at 25 cm stair steps, from 11.4% to 98.6%. Fig. 4 separately compares pretrained versus fine-tuned tracking with the same generator. [Table III and Fig. 4](https://arxiv.org/html/2604.17335v2#S4).

**Scope and limitation.** This is terrain-aware locomotion control, including hand/knee support during traversal. Object manipulation is proposed as future work. Performance depends on LiDAR elevation-map quality; degraded mapping can substantially reduce reliability. Hardware demonstrations do not establish the simulation success rates above.

# Possible comparison in this project

*The following is a project idea, not a claim from the paper.*

For an FB-CPR comparison, the generator-to-tracker interface offers a clean swap point. An experiment could encode the same generated reference windows for both classic FB-CPR and bigF. This would test the trackers under a common upstream reference source.


# Sources

- [Paper, arXiv v2](https://arxiv.org/html/2604.17335v2): §§ III–V, Fig. 2, Tables I–III.
- [Official project](https://wholebodylocomotion.github.io/).
- [Author page and RA-L venue](https://xbpeng.github.io/projects/Humanoid_Parkour/index.html).
