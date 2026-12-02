#motion-retargeting #humanoid #papers #contact

**HOI-Retarget**. Shin et al., 2026.

[arXiv 2609.34674](https://arxiv.org/abs/2609.34674) · [Code](https://github.com/leggedrobotics/hoi-retarget) · [Project](https://shinben0327.github.io/hoi-retarget/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Map labeled contacts into the object frame, then refine robot motion over time windows. The solver balances contact error, body tracking, foot support, and smoothness.

---

Uses object-frame contact targets and windowed trajectory optimization to transfer human–object interactions.

# Input and output

The input is a human–object interaction clip with human body motion, an object pose trajectory, and labeled contacts. The output is a robot-compatible reference that aligns robot body parts with the intended object contact locations. The public release includes code and retargeted data.

# Key components

1. Initialize robot motion with inverse kinematics and scale the demonstrated object and trajectory for the target embodiment.
2. Represent each labeled contact in the object frame. The target moves with the object as it translates or rotates.
3. Refine the robot trajectory over time windows. The objective balances body tracking, object contacts, foot support, and temporal smoothness under robot kinematic limits.
4. Reapply the pipeline across object sizes and robot embodiments. The framework also accepts contacts from reconstructed video and supports multiple robots interacting with one object.

# Comparison with OmniRetarget

HOI-Retarget makes object contacts explicit with labeled anchors. OmniRetarget represents a broader neighborhood of spatial relationships with an interaction mesh. The contact labels are a key input to check when choosing HOI-Retarget for a dataset.
