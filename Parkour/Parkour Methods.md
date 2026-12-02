# Parkour Methods

Four approaches to perceptive humanoid parkour and the motion data that supports it.

| Method | Brief overview | Paper | Code or project |
| --- | --- | --- | --- |
| [[Deep Whole-body Parkour]] | A depth-conditioned whole-body policy adapts the execution of reference vaults, climbs, and rolls to the terrain. | [PDF](https://arxiv.org/pdf/2601.07701) | [Project](https://project-instinct.github.io/deep-whole-body-parkour/) · [Shadowing-task code](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/shadowing/README.md) |
| [[Whole-Body Locomotion via Motion Generation and Tracking]] | A diffusion model generates terrain-aware references online. An RL tracker is fine-tuned in closed loop with the frozen generator. | [PDF](https://arxiv.org/pdf/2604.17335) | [Project](https://wholebodylocomotion.github.io/) |
| [[Generate, Track, Improve]] | A depth-conditioned flow-matching generator proposes trajectories for a perceptive tracker. Off-policy RL improves the generator using simulated execution. | [PDF](https://arxiv.org/pdf/2609.31577) | [Project](https://zolkin1.github.io/generate-track-improve/) |
| [[OmniRetarget]] | An interaction-mesh optimizer generates terrain- and object-aligned robot references for proprioceptive RL trackers. | [PDF](https://arxiv.org/pdf/2509.26633) | [Code](https://github.com/amazon-far/holosoma) · [Project](https://omniretarget.github.io/) |
