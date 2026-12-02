#parkour #humanoid #papers

Four approaches to perceptive humanoid parkour and the motion data that supports it.

Related notes · [[Object Motion Retarget Methods]]

> [!summary] Methods at a glance
> - **Perceptive tracking.** Deep Whole-body Parkour adds depth to the reference tracker.
> - **Generate and track.** One method fine-tunes the tracker with a frozen generator. Generate, Track, Improve fine-tunes the generator with a fixed tracker.
> - **Reference data.** OmniRetarget builds scene-aligned references offline.

---

# Papers

| Method                                                       | Brief overview                                                                                                                                              | Paper                                   | Code or project                                                                                                                                                                                                    |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [[Deep Whole-body Parkour]]                                  | A depth-conditioned whole-body policy adapts the execution of reference vaults, climbs, and rolls to the terrain.                                           | [arXiv 2601.07701](https://arxiv.org/pdf/2601.07701) | [Project](https://project-instinct.github.io/deep-whole-body-parkour/) · [Shadowing-task code](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/shadowing/README.md) |
| [[Whole-Body Locomotion via Motion Generation and Tracking]] | A diffusion model generates terrain-aware references online. An RL tracker is fine-tuned in closed loop with the frozen generator.                          | [arXiv 2604.17335](https://arxiv.org/pdf/2604.17335) | [Project](https://wholebodylocomotion.github.io/)                                                                                                                                                                  |
| [[Generate, Track, Improve]]                                 | A depth-conditioned flow-matching generator proposes trajectories for a perceptive tracker. Off-policy RL improves the generator using simulated execution. | [arXiv 2609.31577](https://arxiv.org/pdf/2609.31577) | [Project](https://zolkin1.github.io/generate-track-improve/)                                                                                                                                                       |
| [[Parkour/OmniRetarget\|OmniRetarget]]                                             | An interaction-mesh optimizer generates terrain- and object-aligned robot references for proprioceptive RL trackers.                                        | [arXiv 2509.26633](https://arxiv.org/pdf/2509.26633) | [Code](https://github.com/amazon-far/holosoma) · [Project](https://omniretarget.github.io/)                                                                                                                        |
