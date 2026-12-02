#motion-retargeting #humanoid #papers #contact

**OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction**. Yang, Huang, Wu et al., ICRA 2026.

[arXiv 2509.26633](https://arxiv.org/abs/2509.26633) · [Code](https://github.com/amazon-far/holosoma) · [Project](https://omniretarget.github.io/)

Related notes · [[Object Motion Retarget Methods]] · [[Parkour/OmniRetarget|OmniRetarget for parkour]]

> [!summary] TL;DR
> An interaction mesh preserves body–terrain and body–object relationships during retargeting. The resulting references can be varied across scene geometry and tracked by a proprioceptive RL policy.

---

Preserves spatial relationships among the body, terrain, and objects through interaction-mesh optimization.

# Input and output

OmniRetarget takes human motion and relevant terrain or object geometry. It produces kinematically feasible robot references for scene interaction and loco-manipulation.

# Key components

1. Build an interaction mesh over human body points, terrain, and objects. The mesh captures local relationships such as a hand near a handle or a foot on a step.
2. Optimize robot motion to preserve the mesh's Laplacian coordinates while satisfying constraints such as joint limits, nonpenetration, and stance-foot consistency.
3. Change terrain height, object shape, or placement and solve again to derive reference variants from the same demonstration.
4. Train a reference-conditioned RL tracker. The hardware policies use proprioception and reference information, while geometric adaptation takes place during offline reference generation.

# Evidence and scope

The project demonstrates a G1 moving a chair into position, using it to ascend, and dismounting into a roll. The interaction mesh is a common representation for both terrain and object relationships, which makes this paper the reference point for the methods in this index.

See also the existing [[Parkour/OmniRetarget]] note for the parkour-specific discussion.
