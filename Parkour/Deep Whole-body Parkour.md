#parkour #humanoid #papers #rl

**Deep Whole-body Parkour**. Ziwen Zhuang, Shaoting Zhu, Mengjie Zhao, and Hang Zhao · 2026.

[arXiv 2601.07701](https://arxiv.org/pdf/2601.07701) · [Project](https://project-instinct.github.io/deep-whole-body-parkour/) · [Shadowing-task code](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/shadowing/README.md)

Related notes · [[Parkour Methods]]

> [!summary] TL;DR
> A reference-conditioned tracker uses depth to correct whole-body execution on uneven terrain. A failure-based curriculum revisits difficult parts of each clip.

---

# What the method learns

One whole-body tracking policy executes several contact-rich skills. It receives future reference motion, a depth image, and a history of robot measurements. Depth provides feedback about obstacle placement during the maneuver. The reference specifies the skill and its timing. [Paper, §§ III–IV](https://arxiv.org/html/2601.07701v1)

# Key components

1. **Pair motions with scenes.** Capture human demonstrations and the associated environment, retarget the poses to the humanoid, and align the resulting motion with the terrain. Procedurally generated environments extend the variety seen during training. An isolated per-environment ray caster makes it possible to simulate depth in parallel.
2. **Train an asymmetric PPO tracker.** The actor sees upcoming joint and root references, one corrupted depth frame, and eight proprioceptive frames. The critic gets privileged state information, including terrain height samples and link transforms. Rewards track global root pose, local link pose, and link velocities, with penalties for abrupt actions, joint and torque limits, and unwanted contacts.
3. **Allow local correction.** The link-tracking frame uses the robot's horizontal position and yaw but takes height, roll, and pitch from the reference. This lets the tracking reward preserve the motion shape while allowing local horizontal and heading adjustments. Global root rewards still encourage alignment.
4. **Sample hard parts of clips.** The training curriculum divides each motion into time bins and favors bins near failures. Early termination also detects when execution gets stuck. Simulated depth corruption helps bridge the gap to real camera input. [Paper, § III](https://arxiv.org/html/2601.07701v1#S3)

# Evidence and scope

The project shows kneeling climbs, dive rolls, roll vaults, and jump-to-sit, including examples of position correction from depth. Its release links to the shadowing implementation, G1 reference data, and checkpoints. For a PHP-style system, this paper is most directly relevant to the **execution** layer. Choosing which maneuver to run and composing a course would be upstream of this reference-conditioned tracker. [Project demos and release](https://project-instinct.github.io/deep-whole-body-parkour/)
