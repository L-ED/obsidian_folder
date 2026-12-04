---
tags:
  - humanoid
  - locomanipulation
  - papers
  - synthetic-data
  - world-models
paper_date: 2026-06-03
paper: https://arxiv.org/abs/2606.05160
project: https://research.nvidia.com/labs/dair/grail/
---

#humanoid #locomanipulation #papers #synthetic-data #world-models

**GRAIL: Generating Humanoid Loco-Manipulation from World Models.** Tianyi Xie, Haotian Zhang, Jinhyung Park, Zi Wang et al. NVIDIA / UCLA; CoRL 2026. This note follows arXiv v2; the earlier title was *Generating Humanoid Loco-Manipulation from 3D Assets and Video Priors*.
Paper: [arXiv 2606.05160](https://arxiv.org/abs/2606.05160). Project: [NVIDIA GRAIL](https://research.nvidia.com/labs/dair/grail/). Code: [NVlabs/GRAIL](https://github.com/NVlabs/GRAIL/).
Related notes: [[LocoManipulation/LocoManipulation]], [[LocoManipulation/Weave]], [[LocoManipulation/DiPLO]]

> [!summary] TL;DR
> GRAIL creates humanoid interaction data entirely digitally: **known 3D scene + robot-proportioned human → generated video → metric human/object reconstruction → GMR retargeting → SONIC-based physics tracking → visual policy**. Known geometry and cameras constrain reconstruction; video generation alone does not provide executable robot actions. Real G1 evaluations cover object pickup and stair climbing. The object tracker and scene tracker are separate specializations, not one universal visual policy.

---

# Architecture

![[LocoManipulation/attachments/GRAIL-generation.jpg]]
*Original paper Fig. 2, PDF p. 4: asset-conditioned video generation and interaction-aware 4D reconstruction. [Source](https://arxiv.org/pdf/2606.05160v2#page=4).*

![[LocoManipulation/attachments/GRAIL-tracking.jpg]]
*Original paper Fig. 3, PDF p. 7: complementary adaptation of a pretrained whole-body controller. [Source](https://arxiv.org/pdf/2606.05160v2#page=7).*

## Key components, in pipeline order

1. **Scene assembly and video generation.** A known object mesh, its stable initial pose, an Infinigen environment, and a human character prefitted to G1 proportions are rendered in Blender. Camera intrinsics/extrinsics and scene scale are known. A VLM supplies an interaction prompt; a video foundation model, for example Kling, generates a static-camera human interaction. Human videos are used because available video priors and human reconstruction tools are stronger than their robot equivalents.
2. **Human reconstruction: GENMO + WiLoR.** GENMO estimates SMPL-X body poses with the prefitted body shape fixed. WiLoR estimates MANO hand poses; missing detections are interpolated and smoothed with a Savitzky-Golay filter. Wrist IK integrates hands into the body model. Known camera extrinsics convert motion into world coordinates.
3. **Object reconstruction: RGB-adapted FoundationPose.** FoundationPose is fine-tuned with zeroed depth channels and initialized with the known first-frame object pose. It tracks the known mesh through the video. SAM2 masks help reject inconsistent tracks.
4. **Interaction-aware joint optimization.** Optimize residual human/object trajectories over the whole sequence while holding hand poses fixed. Keypoint projection, object projection, metric depth, contact alignment, and temporal/foot regularization resolve floating contacts, depth drift, and foot skating. MoGe-2 depth is aligned to the rendered background depth to recover metric scale.
5. **Human-to-G1 retargeting: GMR.** Retarget reconstructed SMPL-X motion to robot joint references with General Motion Retargeting; retain the reconstructed object trajectory. Robot-proportioned human geometry reduces, but does not eliminate, morphology mismatch. This is a kinematic reference, not yet a dynamically validated rollout.
6. **Object-aware latent adaptation of SONIC.** Freeze SONIC's motion encoder, finite scalar quantizer, and action decoder. Train an adaptor from proprioception and object/reference features to a **64-D latent residual** plus **two binary hand commands**. Object features include BPS shape encoding, object pose, hand-object transforms, contact forces, and reference-versus-current object deltas. Each hand command selects an open/close configuration mapped to seven finger joints.
7. **Scene-aware tracking.** For terrain traversal and sitting, fine-tune the controller with a convolutional local-height-map encoder. Mix generated scene references with original flat-ground motion data; an auxiliary kinematic reconstruction decoder regularizes the representation. This branch is trained differently from the frozen-controller manipulation adaptor.
8. **Visual deployment.** Distill the trackers into separate egocentric visual policies for pickup and stair climbing, with domain randomization. Head-camera RGB policies predict SONIC latent tokens. The reported setup streams observations/actions between G1 and an RTX 5090 desktop; visual inference runs at 10 Hz.

## Main features

- **Privileged scene information is supplied by construction:** mesh, texture, camera, metric scale, and initial object pose support reconstruction. This is not unconstrained video-to-robot recovery.
- **Interaction fidelity has explicit constraints:** geometric fit and contact alignment are optimized together.
- **Locomotion knowledge is reused:** object adaptation changes a small latent interface while preserving SONIC, whereas terrain adaptation changes the controller and scene encoder.
- **Generated references become action data through physics execution:** reference imitation alone is not treated as evidence of stable contact manipulation.

# Training objective

The reconstruction objective in Sec. 3.2 is

$$
L_{\mathrm{recon}}=\lambda_{\mathrm{kp}}L_{\mathrm{kp}}+\lambda_{\mathrm{proj}}L_{\mathrm{proj}}+\lambda_{\mathrm{depth}}L_{\mathrm{depth}}+\lambda_{\mathrm{cont}}L_{\mathrm{cont}}+\lambda_{\mathrm{reg}}L_{\mathrm{reg}}.
$$

The terms align human keypoints, preserve the object's image projection, match metric depth, align contact regions, and regularize foot contact/velocity/smoothness. Contact alignment uses a depth-only Chamfer distance over overlapping projected contact regions; it is disabled for terrain-only sequences.

For object tracking, the adaptor emits $(\Delta z_t,a_t^{\mathrm{hand}})$. Its residual is scaled by $\lambda=0.1$ before quantization/decoding of the adjusted latent. PPO rewards combine body tracking, object pose tracking, contact-gated grasp terms, and regularization, with an additional latent-residual penalty. Grasp terms encourage sustained contact, thumb/index opposition, and fingertip proximity. The scene branch uses motion tracking and regularization without the object-grasp terms. See Sec. 3.3 and Appendix B.

# Training algorithm

*High-level reconstruction from Secs. 3.1-3.4; not a verbatim published algorithm. Per-stage optimizer settings and visual-policy details are omitted rather than inferred.*

```text
Require: object assets, simulator scenes, robot-fitted human model, pretrained SONIC

for each asset / scene / interaction prompt:
    render initial frame with known cameras, scale and object pose
    video <- video foundation model(initial frame, interaction prompt)
    human <- GENMO body + WiLoR hands; integrate with wrist IK
    object <- RGB-adapted FoundationPose(video, known mesh, initial pose)
    jointly refine human/object residual trajectories using L_recon
    reject failed reconstructions using the paper's quality checks
    robot_reference <- GMR(refined human motion)
    add synchronized robot/object reference to its task-family pool

freeze SONIC encoder, quantizer and action decoder for manipulation
initialize object adaptor
repeat object-tracking training iterations:
    sample reference motions and reference-state resets
    adaptor predicts latent residual and binary hand commands
    execute through frozen SONIC in simulation
    compute body/object/contact/grasp rewards and residual regularization
    PPO-update adaptor and its critic; keep SONIC frozen

initialize scene branch with SONIC and height-map encoder
repeat scene-tracking training iterations:
    sample scene references mixed with original flat-ground references
    roll out height-conditioned controller
    update scene controller/height encoder with PPO
    apply auxiliary motion-reconstruction loss

collect physics-executed tracking demonstrations
train separate randomized egocentric visual policies for pickup / stairs
deploy visual latent commands through SONIC on G1
```

# Results and scope

- **Paper dataset:** over 20,000 generated sequences, based on 1,000 object assets and 1,000 terrain configurations. The live project page advertises an expanded release of over 35,000 physically validated motions; these are different snapshots.
- **Real G1:** 84% pickup success, 80% on unseen objects, and 90% stair-climbing success (Sec. 4.3). These are task-specific evaluations, not a success rate over every generated interaction.
- **Assumptions:** known 3D assets and a simulator-ready scene; generated videos must depict a recoverable interaction. Occlusion, fast motion, appearance drift, and unsuitable videos still cause filtering failures.
- **Boundary:** grasp control uses binary hand primitives, not unrestricted dexterous finger control. Compared with [[LocoManipulation/Weave]], GRAIL prioritizes scalable synthetic interaction generation and visual deployment.

# Sources

- [Paper v2](https://arxiv.org/html/2606.05160v2): Secs. 3.1-3.4, 4.2-4.3, 6, Appendix B.
- [Official project](https://research.nvidia.com/labs/dair/grail/) and [repository](https://github.com/NVlabs/GRAIL/). Figures are original author figures embedded locally.
