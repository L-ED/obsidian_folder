#parkour #humanoid #papers #rl

**Generate, Track, Improve: Perceptive Multi-Skill Humanoid Locomotion with RL-Fine-Tuned Motion Generators**. Zachary Olkin, William D. Compton, and Aaron D. Ames · 2026.

[arXiv 2609.31577](https://arxiv.org/pdf/2609.31577) · [Project](https://zolkin1.github.io/generate-track-improve/)

Related notes · [[Parkour Methods]]

> [!summary] TL;DR
> A depth-conditioned flow-matching generator proposes whole-body trajectories. Freeze the tracker and improve the generator with off-policy RL on simulated execution.

---

# Architecture

A flow-matching generator maps raw depth and robot context to a short whole-body trajectory. A perceptive tracking policy executes it. The motion library starts from human motion capture and uses dynamic optimization to align the trajectories with terrain and robot dynamics. The tracker is trained with control Lyapunov function-guided RL, and the generator is initially trained to reproduce the terrain-consistent clips. [Paper, §§ II-A–II-D](https://arxiv.org/html/2609.31577v1)

# Generator fine-tuning

1. **Collect execution data.** Run the generator and a fixed tracker together in simulation. The high-level action is the proposed trajectory at each replan. Store these replans in a rolling replay buffer so training can reuse experiences across updates.
2. **Score terrain consistency.** Use signed distances to penalize body penetration and missed intended contacts. Velocity tracking and goal completion are weighted by whether the proposed motion is consistent with the terrain.
3. **Estimate advantages and improve proposals.** Fit a value head with fitted value iteration, using the frozen encoder from the original generator. Structured search provides alternative trajectory proposals. Advantage-weighted regression makes the generator more likely to produce the better-scoring trajectories. This stage can use terrain configurations without matching offline demonstration clips. [Paper, § II-E](https://arxiv.org/html/2609.31577v1#S2.SS5)

# Deployment and evidence

On the G1, the tracker runs at 50 Hz and the generator replans a 1.24 s trajectory every 0.24 s. The authors demonstrate stairs, box jumps, and indoor and outdoor locomotion with raw depth. In their evaluation, fine-tuning improved traversal success by up to 25 percentage points and skill selection by up to 80 percentage points. These are the best reported gains across the evaluated conditions. [Paper, § III](https://arxiv.org/html/2609.31577v1#S3) · [Project demos](https://zolkin1.github.io/generate-track-improve/)

[[Whole-Body Locomotion via Motion Generation and Tracking]] adapts the **tracker** to a frozen generator. Here the tracker is held fixed for generator RL, so execution feedback improves the **proposed motion**.
