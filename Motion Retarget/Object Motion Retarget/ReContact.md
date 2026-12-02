#motion-retargeting #humanoid #papers #contact

**ReContact**. Gu et al., 2026.

[arXiv 2611.02968](https://arxiv.org/abs/2611.02968) · [Project named in paper](https://recontact-robot.github.io/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Recover contact anchors, pressing directions, and contact modes from video. A residual policy over a frozen tracker learns to realize the planned contacts.

---

Recovers object-centric contact plans from video and trains a residual policy to realize the planned contacts.

# Input and output

ReContact starts from human manipulation video and reconstructs an object-centric contact plan along with a robot motion reference. The plan includes contact phases, interacting surfaces, contact anchors, pressing directions, and whether contact sticks or slides.

# Key components

1. Use body–object contact priors to stabilize object pose estimates during occlusion.
2. Retarget the human motion with whole-body optimization that adapts posture to the robot and preserves the planned anchors and directions.
3. Freeze a whole-body tracker and train a residual policy. The residual is rewarded for realizing contacts at the planned locations and for aligning forces with the desired pressing directions.

# Evidence and comparison

The authors demonstrate seven manipulation and two loco-manipulation tasks on a real G1. The key distinction from OmniRetarget is that contact supervision continues into execution. Tracking an object's path can leave the intended support contact unrealized, so ReContact also checks how the robot applies force.
