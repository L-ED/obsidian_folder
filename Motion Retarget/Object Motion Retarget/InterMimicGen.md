#motion-retargeting #humanoid #papers #contact

**InterMimicGen**. Zhang et al., 2026.

[arXiv 2610.06850](https://arxiv.org/abs/2610.06850) · [Project](https://sirui-xu.github.io/InterMimicGen/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Retarget demonstrations → train a generalist tracker → edit references → keep successful simulated executions. The accepted motions seed the next round.

---

Expands retargeted human–object demonstrations by iterating between reference edits, tracker training, and simulated execution.

# Input and output

The system starts with heterogeneous human–object motion-capture datasets. It produces a growing collection of executable robot motion references and a generalist tracker.

# Key components

1. Consolidate the source clips and retarget them to robot embodiments while preserving whole-body coordination and dexterous hand–object relationships.
2. Train a generalist physics-based tracker on these references.
3. Edit references around existing examples, for instance by changing object placement or robot posture. Recompute the interaction features for the edited geometry and train the tracker on the new candidates.
4. Keep successfully executed motions and use them as the starting data for later rounds. Repeated small edits expand coverage around each original demonstration.

# Evidence and comparison

The authors show hardware examples across several platforms, including G1, with tasks such as box placement, suitcase pulling, and chair relocation. OmniRetarget generates variations through geometric optimization. InterMimicGen adds an iterative execution test to decide which variations become new training examples.
