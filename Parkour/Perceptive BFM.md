#parkour #humanoid #papers #rl #bfm

**Perceptive Behavior Foundation Model: Adapting Human Motion Priors to Robot-Centric Terrain**. Zifan Wang, Yizhao Li, Teli Ma, and colleagues. CoRL 2026.

[arXiv 2606.08059](https://arxiv.org/abs/2606.08059) · [Project](https://acodedog.github.io/perceptive-bfm/) · [Code](https://github.com/Mondo-Robotics/PMT)

Related notes · [[Parkour Methods]] · [[Perceptive Humanoid Parkour]] · [[FB-CPR related work]]

> [!summary] TL;DR
> The command is a raw human-motion reference. A perceptive tracker uses a robot-centric height scan to adapt contacts and posture to the terrain while retaining motion intent. An offline synthesizer supplies terrain-adapted training targets. Deployment uses the original reference.

---

# Key components

1. **Terrain-Conformal Reference Synthesis (TCRS).** Pair raw clips with sampled height fields. Rebuild support contacts, optimize mid-foot swing trajectories with MPPI so the foot clears edges, reconstruct the root from support geometry, and repair collisions with multi-point inverse kinematics.
2. **Blind adapted-reference teacher.** Train a Transformer tracker with PPO on the adapted references. It learns how to execute terrain-consistent motions using reference and privileged state information.
3. **Identity-gated perceptive student.** Give the student raw motion, proprioceptive history, and a local height grid. A terrain encoder feeds residual pathways that alter the motion representation and action mean. Zero-initialized gates preserve the initial raw-reference tracker before the model learns terrain corrections.
4. **Align teacher and student actions.** The teacher predicts a joint residual around the TCRS reference. Re-express its joint target as a residual around the raw reference before distillation. Otherwise the same numerical action would represent different targets for teacher and student.
5. **Fine-tune with PPO.** The vision student learns to execute the motion in simulation using terrain information. At deployment, it tracks the raw reference and adapts online from the height scan. [Paper, § 3](https://arxiv.org/html/2606.08059#S3)

# Action alignment

Let $q_{\mathrm{TCRS}}$ and $q_{\mathrm{raw}}$ be the adapted and raw joint references, and let $\mu_{\mathrm{tea}}$ be the teacher's joint residual. In joint-target units, the distilled residual is

$$
a^* = q_{\mathrm{TCRS}} + \mu_{\mathrm{tea}} - q_{\mathrm{raw}}.
$$

Adding $a^*$ to the raw reference recovers the teacher's target. [Paper, § 3.3](https://arxiv.org/html/2606.08059#S3.SS3)

# Results and scope

The authors report real-G1 demonstrations using one policy, including flat-ground mocap commands executed over stair blocks, dancing on raised supports, and backflips from platforms. The paper separates simulation evaluation from hardware demonstrations. Its terrain synthesis assumes a rigid height field, and upper-body clearance remains a limitation. [Paper, §§ 4 and 6](https://arxiv.org/html/2606.08059)

PHP learns to choose **which maneuver** fits a depth observation and velocity command. Perceptive BFM receives the **motion to execute** and learns how to adapt it to the surface. Its implementation is Perceptive Motion Tracking (PMT), with PPO and a Transformer tracker. [PMT repository](https://github.com/Mondo-Robotics/PMT)
