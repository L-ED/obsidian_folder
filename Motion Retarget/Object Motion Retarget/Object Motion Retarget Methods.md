#motion-retargeting #humanoid #papers

Methods for transferring human motion to humanoids while preserving contacts with objects or the surrounding scene.

Related notes · [[Parkour Methods]]

> [!summary] Methods at a glance
> - **Terrain from video.** MeshMimic and VideoMimic recover human motion and scene geometry together.
> - **Object contacts.** HOI-Retarget uses labeled anchors, OTRetarget jointly solves robot and object poses, and ReContact adds force-direction supervision.
> - **Reference coverage.** OmniRetarget varies scene geometry, and InterMimicGen expands the dataset through simulated execution.

---

# Papers

| Method | Brief overview | Paper | Code or project |
| --- | --- | --- | --- |
| [[Motion Retarget/Object Motion Retarget/MeshMimic\|MeshMimic]] | Reconstructs human motion and terrain from monocular video, then retargets the motion while preserving terrain contacts. | [Paper](https://arxiv.org/abs/2602.15733) | [Project](https://meshmimic.github.io/) |
| [[Motion Retarget/Object Motion Retarget/HOI-Retarget\|HOI-Retarget]] | Uses object-frame contact targets and windowed trajectory optimization to transfer human–object interactions. | [Paper](https://arxiv.org/abs/2609.34674) | [Code](https://github.com/leggedrobotics/hoi-retarget) · [Project](https://shinben0327.github.io/hoi-retarget/) |
| [[Motion Retarget/Object Motion Retarget/OTRetarget\|OTRetarget]] | Uses optimal transport to match interaction geometry and jointly adjusts robot and object motion. | [Paper](https://arxiv.org/abs/2609.36602) | [Project](https://simple-robotics.github.io/publications/otretarget/) |
| [[Motion Retarget/Object Motion Retarget/ReContact\|ReContact]] | Recovers object-centric contact plans from video and trains a residual policy to realize the planned contacts. | [Paper](https://arxiv.org/abs/2611.02968) | [Project named in paper](https://recontact-robot.github.io/) |
| [[Motion Retarget/Object Motion Retarget/VideoMimic\|VideoMimic]] | Jointly reconstructs people and environments from everyday video and learns scene-aware whole-body skills. | [Paper](https://arxiv.org/abs/2505.03729) | [Code](https://github.com/hongsukchoi/VideoMimic) · [Project](https://www.videomimic.net/) |
| [[Motion Retarget/Object Motion Retarget/InterMimicGen\|InterMimicGen]] | Expands retargeted human–object demonstrations by iterating between reference edits, tracker training, and simulated execution. | [Paper](https://arxiv.org/abs/2610.06850) | [Project](https://sirui-xu.github.io/InterMimicGen/) |
| [[Motion Retarget/Object Motion Retarget/OmniRetarget\|OmniRetarget]] | Preserves spatial relationships among the body, terrain, and objects through interaction-mesh optimization. | [Paper](https://arxiv.org/abs/2509.26633) | [Code](https://github.com/amazon-far/holosoma) · [Project](https://omniretarget.github.io/) |
