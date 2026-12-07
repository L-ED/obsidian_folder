#parkour #humanoid #papers

Seven approaches relevant to perceptive humanoid parkour, from reference generation to terrain-aware execution and unsupervised control.

Related notes · [[Object Motion Retarget Methods]]

> [!summary] Methods at a glance
> - **Skill selection.** Perceptive Humanoid Parkour uses depth and velocity commands to choose and chain maneuvers.
> - **Perceptive tracking.** Deep Whole-body Parkour adds depth to the reference tracker. Perceptive BFM adapts raw motion commands using a local height scan.
> - **Generate and track.** One method fine-tunes the tracker with a frozen generator. Generate, Track, Improve fine-tunes the generator with a fixed tracker.
> - **Unsupervised control.** [[Parkour/P-BFM|P-BFM]] learns terrain-aware latent control, with reference-free goal and reward modes.
> - **Reference data.** OmniRetarget builds scene-aligned references offline.

---

# Papers

| Method                                                       | Brief overview                                                                                                                                              | Paper                                   | Code or project                                                                                                                                                                                                    |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [[Deep Whole-body Parkour]]                                  | A depth-conditioned whole-body policy adapts the execution of reference vaults, climbs, and rolls to the terrain.                                           | [arXiv 2601.07701](https://arxiv.org/pdf/2601.07701) | [Project](https://project-instinct.github.io/deep-whole-body-parkour/) · [Shadowing-task code](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/shadowing/README.md) |
| [[Whole-Body Locomotion via Motion Generation and Tracking]] | A diffusion model generates terrain-aware references online. An RL tracker is fine-tuned in closed loop with the frozen generator.                          | [arXiv 2604.17335](https://arxiv.org/pdf/2604.17335) | [Project](https://wholebodylocomotion.github.io/)                                                                                                                                                                  |
| [[Generate, Track, Improve]]                                 | A depth-conditioned flow-matching generator proposes trajectories for a perceptive tracker. Off-policy RL improves the generator using simulated execution. | [arXiv 2609.31577](https://arxiv.org/pdf/2609.31577) | [Project](https://zolkin1.github.io/generate-track-improve/)                                                                                                                                                       |
| [[Parkour/OmniRetarget\|OmniRetarget]]                                             | An interaction-mesh optimizer generates terrain- and object-aligned robot references for proprioceptive RL trackers.                                        | [arXiv 2509.26633](https://arxiv.org/pdf/2509.26633) | [Code](https://github.com/amazon-far/holosoma) · [Project](https://omniretarget.github.io/)                                                                                                                        |
| [[Perceptive Humanoid Parkour]] | Uses offline motion matching and DAgger + PPO to learn obstacle-driven skill selection from depth. | [arXiv 2602.15827](https://arxiv.org/pdf/2602.15827) | [Code](https://github.com/amazon-far/php_parkour) · [Project](https://php-parkour.github.io/) |
| [[Perceptive BFM]] | Adapts raw motion references online using a terrain-conditioned tracker trained on offline terrain-conformal supervision. | [arXiv 2606.08059](https://arxiv.org/abs/2606.08059) | [Code](https://github.com/Mondo-Robotics/PMT) · [Project](https://acodedog.github.io/perceptive-bfm/) |
| [[Parkour/P-BFM\|P-BFM]] | FB-based unsupervised RL learns terrain-aware latent control from flat-ground motion priors and online interaction; goal/reward modes need no trajectory, while tracking remains reference-conditioned. | [arXiv 2610.15833](https://arxiv.org/abs/2610.15833) | [Code](https://github.com/Roboparty/P-BFM) · [Project](https://roboparty.github.io/P-BFM/) |
