#parkour #humanoid #papers #rl

**OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction**. Lujie Yang, Xiaoyu Huang, Zhen Wu, and colleagues · ICRA 2026.

[arXiv 2509.26633](https://arxiv.org/pdf/2509.26633) · [Project and dataset](https://omniretarget.github.io/) · [Holosoma code](https://github.com/amazon-far/holosoma)

Related notes · [[Parkour Methods]] · [[Motion Retarget/Object Motion Retarget/OmniRetarget|OmniRetarget for object motion]]

> [!summary] TL;DR
> An interaction mesh preserves body–terrain and body–object relationships during retargeting. The resulting references can be varied across scene geometry and tracked by a proprioceptive RL policy.

---

# Interaction-preserving retargeting

The optimizer represents the human, terrain, and relevant objects in a shared **interaction mesh**. The mesh encodes local spatial relationships such as a foot on a step or a hand near a support. The robot trajectory is optimized to preserve the mesh's Laplacian coordinates, which describe how each point sits relative to its neighbors. This transfers the interaction across different limb lengths and joint structures.

The optimization also enforces kinematic constraints such as joint limits, nonpenetration, and reduced sliding during foot contact. Those constraints matter because a visually plausible pose can still be unusable if a support contact slips or the robot intersects the terrain. [Paper, § III-A](https://arxiv.org/html/2509.26633#S3.SS1)

# Augmentation and control

- **Modify the scene and retarget again.** Changing terrain height, object dimensions, or object placement produces new references that preserve the intended interactions. This makes it possible to expand one nominal demonstration into a family with different geometries.
- **Train a reference-conditioned RL tracker.** Its deployable inputs are motion references and proprioceptive measurements. The shared training formulation uses body tracking, object tracking where relevant, action rate, soft joint limits, and self-collision penalties. Reference generation handles the geometric adaptation offline. [Paper, §§ III-B and IV](https://arxiv.org/html/2509.26633)

# Evidence and scope

On the G1 the authors demonstrate a parkour sequence lasting about 30 seconds that includes positioning a chair, using it to ascend, and dismounting into a roll. Other demonstrations include a 0.9 m platform climb and crawling on slopes. The project provides videos, data, and the associated code. [Paper, § V](https://arxiv.org/html/2509.26633#S5) · [Project](https://omniretarget.github.io/)

In a PHP-style system, OmniRetarget supplies the scene-aligned **reference library**. A terrain-aware selector or generator can use that library to choose which reference variant to execute online.
