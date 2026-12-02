#parkour #humanoid #papers #rl

**Learning Whole-Body Humanoid Locomotion via Motion Generation and Motion Tracking**. Zewei Zhang and colleagues · 2026.

[arXiv 2604.17335](https://arxiv.org/pdf/2604.17335) · [Project](https://wholebodylocomotion.github.io/)

Related notes · [[Parkour Methods]]

> [!summary] TL;DR
> A diffusion model proposes terrain-aware references. Freeze the generator and fine-tune the PPO tracker in closed loop so it can handle imperfect references.

---

# Architecture

A diffusion generator produces short whole-body references from terrain height samples, desired heading, and recent robot states. A separate perceptive RL tracker converts those references into low-level actions. The generator supplies the motion pattern. The tracker sees the terrain too, so it can adjust execution when a generated reference has artifacts. [Paper, §§ II–III](https://arxiv.org/pdf/2604.17335)

# Key components

1. **Build terrain-paired data.** Recover human motions from video and existing datasets, then retarget with contact-constrained inverse kinematics. Align obstacles with the references and vary the geometry through kinematic optimization. Use simulated tracking rollouts to refine the kinematic references into feasible robot trajectories. The resulting pretraining set contains about one hour of motions.
2. **Pretrain both components.** Fit the diffusion generator to terrain-paired trajectories. Train a DeepMimic-style PPO tracker on the same motion library using imitation and regularization rewards. Corrupt terrain and state inputs to improve robustness.
3. **Fine-tune the tracker in closed loop.** Freeze the generator and let it condition on the last two observed robot-state frames. Train the tracker on the generated references while varying heading commands and terrain geometry. A heading reward complements imitation and regularization. This stage exposes the tracker to generation errors it would rarely see when training on curated clips. [Paper, § III](https://arxiv.org/pdf/2604.17335)

# Deployment and evidence

The G1 uses LiDAR and IMU for state estimation and elevation mapping. The generator predicts a 0.5 s segment and replans every 0.25 s at deployment. Two denoising steps and TensorRT reduce inference latency. Hardware demonstrations include a 75 cm box, consecutive vaulting hurdles, stairs, and a mixed course. [Paper, §§ III-D and IV, Fig. 3](https://arxiv.org/pdf/2604.17335)

For an FB-CPR comparison, the generator-to-tracker interface offers a clean swap point. An experiment could encode the same generated reference windows for both classic FB-CPR and bigF. This would test the trackers under a common upstream reference source.
