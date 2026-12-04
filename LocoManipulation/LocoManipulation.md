---
tags:
  - humanoid
  - locomanipulation
  - papers
  - index
---

#humanoid #locomanipulation #papers #index

Humanoid loco-manipulation methods that coordinate locomotion, body posture and object interaction. The requested papers are listed newest first by initial arXiv submission date.
Related: [[BFM/BFM-Zero losses]]

> [!summary] How these methods differ
> **GRAIL** generates synthetic interaction data; **HALOMI** transfers robot-free head/hand demonstrations through BFM-Zero; **DiPLO** learns and post-trains a diffusion planner; **OmniContact** chains explicit contact-flow skills; **Weave** learns dexterous reference execution. These are different layers of the humanoid stack, so their success rates are not directly comparable.

# Method index

| Name | Paper link | Overview | Project page |
|---|---|---|---|
| [[LocoManipulation/DiPLO\|DiPLO]] (2026-10-17) | [Paper](https://arxiv.org/abs/2610.24847) | SBTO-refined demonstrations → DiT planner → SD:DPO → DA:PPO with frozen RL tracker. G1 hardware uses motion capture; ~99% is simulation success. | [Project](https://atarilab.github.io/diplo-website/) |
| [[LocoManipulation/Weave\|Weave]] (2026-09-15) | [Paper](https://arxiv.org/abs/2609.16683) | Contact-aware IK and force-closure refinement + Kimodo approach prefixes → unified SimBaV2/PPO body-and-finger tracker. Simulation-only evaluation. | [Project](https://xiaohu-art.github.io/Weave/) |
| [[LocoManipulation/OmniContact\|OmniContact]] (2026-06-24) | [Paper](https://arxiv.org/abs/2606.26201) | Heuristic CF-Gen synthesizes sparse future body/contact commands; PPO + AMP CF-Track executes and recovers through replanning. G1 demonstrations use motion capture. | [Project](https://omnicontact.github.io/) |
| [[LocoManipulation/HALOMI\|HALOMI]] (2026-06-17) | [Paper](https://arxiv.org/abs/2606.18772) | Aligned robot-free human demonstrations → π0.5 head/hand chunks → DAgger-distilled tracking in frozen BFM-Zero latent space; analytic neck IK. Real G1. | [Project](https://halomi-humanoid.github.io/) |
| [[LocoManipulation/GRAIL\|GRAIL]] (2026-06-03) | [Paper](https://arxiv.org/abs/2606.05160) | Known scenes → generated videos → GENMO/WiLoR/FoundationPose reconstruction → GMR → SONIC adaptation and visual-policy distillation. Real G1 pickup/stairs. | [Project](https://research.nvidia.com/labs/dair/grail/) |

# Reading paths

- **Human data and retargeting:** [[LocoManipulation/HALOMI]] → [[LocoManipulation/Weave]] → [[LocoManipulation/GRAIL]].
- **Planning and execution:** [[LocoManipulation/Weave]] → [[LocoManipulation/OmniContact]] → [[LocoManipulation/DiPLO]].
- **BFM connection:** [[BFM/BFM-Zero losses]] → [[LocoManipulation/HALOMI#Architecture]].

Each method note includes original architecture/pipeline figures, component explanations, training pseudocode reconstructed from the cited paper sections, and evaluation scope. Figures are stored in `LocoManipulation/attachments/`.
