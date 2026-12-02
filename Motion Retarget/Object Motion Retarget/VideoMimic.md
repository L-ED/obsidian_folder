#motion-retargeting #humanoid #papers #contact

**VideoMimic**. Allshire, Choi, Zhang, McAllister et al., CoRL 2025.

[arXiv 2505.03729](https://arxiv.org/abs/2505.03729) · [Code](https://github.com/hongsukchoi/VideoMimic) · [Project](https://www.videomimic.net/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Ordinary monocular video → human motion + 3D scene → retargeted references → scene-aware RL. One policy learns contextual skills such as stair climbing and sitting.

---

Jointly reconstructs people and environments from everyday video and learns scene-aware whole-body skills.

# Input and output

VideoMimic takes single-camera videos of people performing everyday skills. It reconstructs a scene and human motion, retargets the motion to a humanoid, and uses the paired scene and motion to train a contextual control policy.

# Key components

1. Recover the moving human and static environment in a consistent 3D frame. Put the resulting scene mesh in the simulator.
2. Retarget human motion to robot references that can supervise motion imitation in the reconstructed scene.
3. Train through motion-capture pretraining, scene-conditioned reference tracking, distillation, and reinforcement learning fine-tuning. The release includes checkpoints and deployment tooling.

# Evidence and comparison

The system demonstrates terrain traversal, climbing, and sitting or standing on furniture. VideoMimic is an end-to-end video-to-policy comparison for OmniRetarget. Its useful starting point is the reconstruction of both motion and scene from ordinary video, while OmniRetarget focuses on preserving interactions during the retargeting step.
