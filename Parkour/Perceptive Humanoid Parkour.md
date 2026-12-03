#parkour #humanoid #papers #rl #motion-matching

**Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching**. Zhen Wu, Xiaoyu Huang, Lujie Yang, and colleagues. RSS 2026.

[arXiv 2602.15827](https://arxiv.org/pdf/2602.15827) · [Project](https://php-parkour.github.io/) · [Code](https://github.com/amazon-far/php_parkour)

Related notes · [[Parkour Methods]] · [[Parkour/OmniRetarget|OmniRetarget]] · [[Perceptive BFM]]

> [!summary] TL;DR
> PHP turns short human parkour clips into varied training trajectories with offline motion matching. Privileged tracking experts teach a single depth-conditioned controller. At deployment, a velocity command steers the G1 and the policy chooses the maneuver from what it sees.

---

# Key components

1. **Atomic skills.** Retarget human demonstrations with OmniRetarget. Keep a locomotion database for walking and running and a separate database for each maneuver. Pair each maneuver clip with its terrain asset and annotate its entry window and end frame.
2. **Offline motion matching.** The query combines desired short-horizon travel and facing with the current local foot positions, foot velocities, and root velocity. Search the eligible database frames for the closest feature vector. Blend briefly when switching clips.
3. **Compose approaches and exits.** Generate locomotion → skill → locomotion sequences. Search the annotated approach window to enter the skill, place the paired terrain relative to the matched pose, and play the contact-rich maneuver sequentially. Resume locomotion matching afterward. Vary approach distance, stride phase, and obstacle pose to diversify when the maneuver begins.
4. **Train privileged experts.** The skill-specific policies use reference tracking, pelvis state, and a local height scan. Tracking rewards and adaptive sampling of difficult motion segments help the experts learn the harder maneuvers.
5. **Distill one perceptive student.** DAgger supervises the student on states it visits. PPO complements action imitation with feedback about outcomes, which matters when a small action difference determines whether a vault or climb succeeds. The deployed student uses onboard depth, proprioception, and a discrete planar velocity command. Motion matching runs during reference synthesis. [Paper, § III](https://arxiv.org/pdf/2602.15827)

# Motion-matching objective

For current query features $\hat{x}_t$ and eligible frames $\mathcal C_t$, choose the frame with the smallest feature distance:

$$
i_t^* = \arg\min_{i\in\mathcal C_t} \|\hat{x}_t-x_i\|_2^2.
$$

Restricting $\mathcal C_t$ to the selected skill's approach window keeps the match near a viable entry phase. Returning to the locomotion database gives different skills a common transition mechanism. [Paper, § III-B](https://arxiv.org/pdf/2602.15827)

# Results and scope

The authors report a 1.25 m wall climb, a speed vault, and a continuous 60 s obstacle-course demonstration on Unitree G1. The student also adjusted approach and maneuver timing when obstacles were shifted during execution. Navigation still comes from velocity commands. The policy handles the choice and timing of individual obstacle maneuvers. [Paper, § IV and Fig. 1](https://arxiv.org/pdf/2602.15827)
