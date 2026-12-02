#motion-retargeting #humanoid #papers #contact

**MeshMimic**. Zhang et al., 2026.

[arXiv 2602.15733](https://arxiv.org/abs/2602.15733) · [Project](https://meshmimic.github.io/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Monocular video → aligned human motion + terrain mesh → kinematic refinement → contact-preserving robot references. The tracker learns from the motion and terrain together.

---

Reconstructs human motion and terrain from monocular video, then retargets the motion while preserving terrain contacts.

# Input and output

The input is an in-the-wild monocular video of a person interacting with terrain. The pipeline builds an aligned human trajectory and 3D terrain reconstruction, then produces a terrain-paired humanoid reference for motion imitation.

# Key components

1. Reconstruct the scene and human motion from video. Both enter the same geometric frame so the pipeline can reason about where feet and other body parts meet the terrain.
2. Refine the reconstructed motion using kinematic consistency. This stage improves noisy estimates before they become imitation targets.
3. Transfer the interaction through contact-invariant retargeting. The robot's proportions and joint structure differ from the human's, so the solver adapts the body motion while keeping the meaningful relationships with the terrain.
4. Use the resulting motion and scene together to train a terrain-aware humanoid controller.

# Comparison with OmniRetarget

MeshMimic addresses the upstream problem of recovering usable motion and scene geometry from ordinary video. Its emphasis is terrain interaction, which makes it particularly relevant to vaults and climbs captured outside a motion-capture studio.
