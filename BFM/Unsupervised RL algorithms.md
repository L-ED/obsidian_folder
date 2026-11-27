#bfm #rl #unsupervised-rl #zero-shot-rl #robotics

Unsupervised (reward-free) RL methods related to [[FB-CPR related work|FB-CPR]], grouped by family. These methods pretrain **without a task reward**. A task is given at test time as a reward, goal, motion or skill, and it is solved zero-shot, few-shot or with a high-level policy.
Related notes: [[BREEZE]], [[BFM-Zero losses]].

**Real** = a real-robot deployment was reported.

> [!summary] Families
> 1. **Successor-measure / FB / SF (zero-shot RL, behavior foundation models).** Learn $M \approx F^\top B$ or successor features $\psi$. The task is inferred as $z = \mathbb E[r(s) B(s)]$ (or by regression on $\phi$), then $\pi_z$ is used directly.
> 2. **Functional reward encoders.** An encoder maps a reward (samples) to z, pretrained on random reward families.
> 3. **Humanoid latent-skill models.** Motion data (adversarial imitation or tracking) gives a latent skill space that is reused for downstream tasks.
> 4. **Unsupervised skill discovery.** Maximize mutual information or distance between skill z and states; skills are then reused.
> 5. **Self-supervised goal-reaching.** The agent sets its own goals; the "reward" is reaching them (hindsight relabelling).
> 6. **Intrinsic-motivation exploration / world models.** Curiosity or novelty bonuses collect data and learn models; tasks are planned or learned afterwards.

---

# 1. Successor-measure / forward-backward / successor-feature family

| Method | Paper | Year | Key idea | Task → z | Setting |
|---|---|---|---|---|---|
| **USFA** | [Universal Successor Features Approximators](https://arxiv.org/abs/1812.07626) | 2018 (ICLR'19) | universal SFs $\psi(s,a,z)$ + GPI | reward weights $w$ | sim |
| **VISR** | [Fast Task Inference with Variational Intrinsic Successor Features](https://arxiv.org/abs/1906.05030) | 2019 (ICLR'20) | SFs over a skill-discovery feature $\phi$ (DIAYN-like) | regress $r$ on $\phi$ | Atari, sim |
| **FB** | [Learning One Representation to Optimize All Rewards](https://arxiv.org/abs/2103.07945) | 2021 | low-rank successor measure $M = F(s,a,z)^\top B(s')$, $\pi_z = \arg\max F^\top z$ | $z = \mathbb E[r B]$ | sim |
| **FB vs SF benchmark (SF-LAP, SF-ICM, …)** | [Does Zero-Shot Reinforcement Learning Exist?](https://arxiv.org/abs/2209.14935) | 2022 (ICLR'23) | systematic comparison of FB and SF with many feature learners; Laplacian features [(Wu et al.)](https://arxiv.org/abs/1810.04586) | as FB / SF | ExORL (DMC) |
| **VC-FB / MC-FB** | [Zero-Shot RL from Low Quality Data](https://arxiv.org/abs/2309.15178) | 2023 (NeurIPS'24) | CQL-style conservatism on $Q$ (VC) or $M$ (MC) for small / narrow datasets | as FB | ExORL, D4RL |
| **HILP** | [Foundation Policies with Hilbert Representations](https://arxiv.org/abs/2402.15567) | 2024 (ICML) | temporal-distance-preserving (Hilbert) embedding $\phi$; directional latent skills | $z$ from $\phi$ differences / regression | ExORL, Kitchen, AntMaze |
| **FB-AWARE** | [Finer Behavioral Foundation Models via Auto-Regressive Features and Advantage Weighting](https://arxiv.org/abs/2412.04368) | 2024 (RLC'25) | auto-regressive $B$ features (coarse-to-fine z) + advantage-weighted policy | as FB | ExORL, D4RL |
| **Proto Successor Measure** | [Proto Successor Measure: Representing the Behavior Space of an RL Agent](https://arxiv.org/abs/2411.19418) | 2024 (ICML'25) | policy-independent affine basis of all successor measures | linear program over the basis | sim |
| **RLZero** | [RLZero: Direct Policy Inference from Language Without In-Domain Supervision](https://arxiv.org/abs/2412.05718) | 2024 | language → imagined observations → z of a pretrained BFM | via video / B | sim |
| **FB-CPR (Meta Motivo)** | [Zero-Shot Whole-Body Humanoid Control via Behavioral Foundation Models](https://arxiv.org/abs/2504.11054) | 2025 (ICLR) | online FB + latent-conditional discriminator toward unlabelled mocap | reward / goal / motion via B | SMPL humanoid, sim |
| **Fast adaptation (ReLA, LoLA)** | [Fast Adaptation with Behavioral Foundation Models](https://arxiv.org/abs/2504.07896) | 2025 (RLC) | few-episode z search / residual adaptation on top of a pretrained BFM | inferred z, then refined | sim humanoid, DMC |
| **TD flows** | [Temporal Difference Flows](https://arxiv.org/abs/2503.09817) | 2025 (ICML) | flow-matching generative successor measure (geometric horizon model) | sampling-based | sim |
| **TD-JEPA** | [TD-JEPA: Latent-predictive Representations for Zero-Shot RL](https://arxiv.org/abs/2510.00739) | 2025 (ICLR'26) | TD latent-predictive state/task encoders; recovers SFs in latent space | as SF | ExORL, OGBench (also pixels) |
| **BREEZE** | [Towards Robust Zero-Shot Reinforcement Learning](https://arxiv.org/abs/2510.15382) | 2025 (NeurIPS) | offline FB + IQL in-sample V + advantage-weighted diffusion policy + attention F / Transformer B | as FB | ExORL, Kitchen |
| **BFM-Zero** | [BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised RL](https://arxiv.org/abs/2511.04131) | 2025 | FB-CPR + aux reward critic, domain randomization, asymmetric history; sim-to-real | motion / goal / reward via B | **Unitree G1, real** |

# 2. Functional reward encoders

| Method | Paper | Year | Key idea | Setting |
|---|---|---|---|---|
| **FRE** | [Unsupervised Zero-Shot RL via Functional Reward Encodings](https://arxiv.org/abs/2402.17135) | 2024 (ICML) | Transformer encodes $(s, r(s))$ samples into z; pretrained offline on random unsupervised rewards | AntMaze, ExORL, Kitchen |
| **Function encoders** | [Zero-Shot RL via Function Encoders](https://arxiv.org/abs/2401.17173) | 2024 (ICML) | reward or dynamics as coefficients over learned basis functions, given to the policy | sim |

# 3. Humanoid latent-skill models (motion data)

| Method | Paper | Year | Key idea | Reward-free? |
|---|---|---|---|---|
| **ASE** | [ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically Simulated Characters](https://arxiv.org/abs/2205.01906) | 2022 | AMP-style adversarial imitation + skill-discovery latent; high-level policy reuses it | yes (motion data, no task reward) |
| **CALM** | [CALM: Conditional Adversarial Latent Models for Directable Virtual Characters](https://arxiv.org/abs/2305.02195) | 2023 | motion encoder → z; conditional discriminator (the ancestor of FB-CPR's CPR) | yes (motion data) |
| **PULSE** | [Universal Humanoid Motion Representations for Physics-Based Control](https://arxiv.org/abs/2310.04582) | 2023 (ICLR'24) | distil the PHC tracker into a latent space with a learned prior | no: distilled from a tracker |
| **MaskedMimic** | [MaskedMimic: Unified Physics-Based Character Control Through Masked Motion Inpainting](https://arxiv.org/abs/2409.14393) | 2024 | masked-goal motion tracking; one controller for many modalities | no: tracking reward |

# 4. Unsupervised skill discovery

| Method | Paper | Year | Objective | Setting |
|---|---|---|---|---|
| **DIAYN** | [Diversity is All You Need](https://arxiv.org/abs/1802.06070) | 2018 | max $I(s; z)$ + entropy, discriminator $q(z \mid s)$ | MuJoCo |
| **VALOR** | [Variational Option Discovery Algorithms](https://arxiv.org/abs/1807.10299) | 2018 | trajectory-level VAE view of option discovery, curriculum over contexts | MuJoCo |
| **SMM** | [Efficient Exploration via State Marginal Matching](https://arxiv.org/abs/1906.05274) | 2019 | match a target state marginal; mixture of skills | sim + robot arm (sim) |
| **DADS** | [Dynamics-Aware Unsupervised Discovery of Skills](https://arxiv.org/abs/1907.01657) | 2019 (ICLR'20) | max $I(s'; z \mid s)$ ⇒ predictable skills + skill dynamics, MPC over skills | MuJoCo |
| **DADS on hardware** | [Emergent Real-World Robotic Skills via Unsupervised Off-Policy RL](https://arxiv.org/abs/2004.12974) | 2020 | off-policy DADS; skills learned directly on the robot | **Minitaur quadruped, real** |
| **APS** | [APS: Active Pretraining with Successor Features](https://arxiv.org/abs/2108.13956) | 2021 | SFs + particle-based entropy (APT) | URLB |
| **CIC** | [CIC: Contrastive Intrinsic Control for Unsupervised Skill Discovery](https://arxiv.org/abs/2202.00161) | 2022 | contrastive $(\tau, z)$ + entropy bonus | URLB |
| **LSD** | [Lipschitz-constrained Unsupervised Skill Discovery](https://arxiv.org/abs/2202.00914) | 2022 (ICLR) | Lipschitz-constrained representation ⇒ large-displacement, dynamic skills | Ant, Humanoid, Fetch |
| **Choreographer** | [Choreographer: Learning and Adapting Skills in Imagination](https://arxiv.org/abs/2211.13350) | 2022 (ICLR'23) | skills learned in a world model's latent space, meta-controller adaptation | URLB, Jaco |
| **CSD** | [Controllability-Aware Unsupervised Skill Discovery](https://arxiv.org/abs/2302.05103) | 2023 (ICML) | controllability-aware distance ⇒ hard-to-control (manipulation) skills | Fetch, Kitchen |
| **BeCL** | [Behavior Contrastive Learning for Unsupervised Skill Discovery](https://arxiv.org/abs/2305.04477) | 2023 (ICML) | contrastive learning between behaviours of the same skill | URLB |
| **METRA** | [METRA: Scalable Unsupervised RL with Metric-Aware Abstraction](https://arxiv.org/abs/2310.08887) | 2023 (ICLR'24) | max temporal-distance (Wasserstein) coverage in latent space; scales to pixels | quadruped, humanoid, Kitchen |
| **Constrained Skill Discovery** | [Constrained Skill Discovery: Quadruped Locomotion with Unsupervised RL](https://arxiv.org/abs/2410.07877) | 2024 | distance-constrained MI with a norm-matching objective; zero-shot Cartesian goal reaching | **ANYmal quadruped, real** |
| **CSF** | [Can a MISL Fly? Analysis and Ingredients for Mutual Information Skill Learning](https://arxiv.org/abs/2412.08021) | 2024 (ICLR'25) | simplified METRA: contrastive representation + successor features | METRA benchmarks |
| *DOMiNO* (not reward-free) | [Discovering Policies with DOMiNO](https://arxiv.org/abs/2205.13521) | 2022 (ICLR'23) | diverse policies that stay near-optimal **for a task reward** | quadruped, humanoid (sim) |

# 5. Self-supervised goal-reaching

| Method | Paper | Year | Key idea | Setting |
|---|---|---|---|---|
| **RIG** | [Visual Reinforcement Learning with Imagined Goals](https://arxiv.org/abs/1807.04742) | 2018 | VAE latent goals, self-generated; latent-distance reward | **Sawyer, real** |
| **Skew-Fit** | [Skew-Fit: State-Covering Self-Supervised RL](https://arxiv.org/abs/1903.03698) | 2019 | maximum-entropy goal sampling by re-weighting the goal VAE | **Sawyer door opening, real** |
| **GCSL** | [Learning to Reach Goals via Iterated Supervised Learning](https://arxiv.org/abs/1912.06088) | 2019 | hindsight-relabelled behaviour cloning | sim |
| **C-Learning** | [C-Learning: Learning to Achieve Goals via Recursive Classification](https://arxiv.org/abs/2011.08909) | 2020 | classify future vs random states ⇒ discounted occupancy | sim |
| **Actionable Models** | [Actionable Models: Unsupervised Offline RL of Robotic Skills](https://arxiv.org/abs/2104.07749) | 2021 | offline goal-conditioned Q-learning + hindsight relabelling + negatives | **real manipulation fleet** |
| **LEXA** | [Discovering and Achieving Goals via World Models](https://arxiv.org/abs/2110.09514) | 2021 | world-model explorer + goal achiever | Kitchen, robot benchmarks (sim) |
| **Contrastive RL** | [Contrastive Learning as Goal-Conditioned RL](https://arxiv.org/abs/2206.07568) | 2022 | goal-conditioned Q as a contrastive critic | sim |
| **QRL** | [Optimal Goal-Reaching RL via Quasimetric Learning](https://arxiv.org/abs/2304.01203) | 2023 (ICML) | quasimetric value function | sim |
| **Stable Contrastive RL** | [Stabilizing Contrastive RL: Techniques for Robotic Goal Reaching from Offline Data](https://arxiv.org/abs/2306.03346) | 2023 (ICLR'24) | architecture and normalization fixes for offline contrastive RL | **real manipulation** |
| **HIQL** | [HIQL: Offline Goal-Conditioned RL with Latent States as Actions](https://arxiv.org/abs/2307.11949) | 2023 (NeurIPS) | hierarchical IQL with latent subgoals | AntMaze, Kitchen |

# 6. Intrinsic-motivation exploration and world models (data collectors)

| Method | Paper | Year | Intrinsic signal | Setting |
|---|---|---|---|---|
| **ICM** | [Curiosity-driven Exploration by Self-supervised Prediction](https://arxiv.org/abs/1705.05363) | 2017 | inverse-model feature prediction error | games |
| **RND** | [Exploration by Random Network Distillation](https://arxiv.org/abs/1810.12894) | 2018 | prediction error of a random target network | Atari; ExORL data |
| **Disagreement** | [Self-Supervised Exploration via Disagreement](https://arxiv.org/abs/1906.04161) | 2019 | ensemble disagreement of forward models | sim + **real arm** |
| **Plan2Explore** | [Planning to Explore via Self-Supervised World Models](https://arxiv.org/abs/2005.05960) | 2020 | latent ensemble disagreement, planned in imagination | DMC |
| **APT** | [Behavior From the Void: Unsupervised Active Pre-Training](https://arxiv.org/abs/2103.04551) | 2021 | particle-based (kNN) state entropy | URLB |
| **ProtoRL** | [Reinforcement Learning with Prototypical Representations](https://arxiv.org/abs/2102.11271) | 2021 | prototypes + kNN entropy | DMC; ExORL data |
| **CEE-US** | [Curious Exploration via Structured World Models Yields Zero-Shot Object Manipulation](https://arxiv.org/abs/2206.11403) | 2022 (NeurIPS) | GNN world-model ensemble disagreement, then zero-shot MPC | object manipulation (sim) |
| **ALAN** | [ALAN: Autonomously Exploring Robotic Agents in the Real World](https://arxiv.org/abs/2302.06604) | 2023 (ICRA) | environment-centric change + uncertainty about it | **Franka, real** |
| **SWIM** | [Structured World Models from Human Videos](https://arxiv.org/abs/2308.10901) | 2023 (RSS) | world model pretrained on human videos (affordance action space), reward-free fine-tuning | **real manipulation** |

# Benchmarks and datasets

| Name | Paper | What |
|---|---|---|
| **URLB** | [URLB: Unsupervised Reinforcement Learning Benchmark](https://arxiv.org/abs/2110.15191) | online reward-free pretraining (DMC walker / quadruped / Jaco) + fine-tuning |
| **ExORL** | [Don't Change the Algorithm, Change the Data: Exploratory Data for Offline RL](https://arxiv.org/abs/2201.13425) | offline reward-free datasets from RND / APS / PROTO / DIAYN…; the standard zero-shot RL benchmark |
| **D4RL** | [D4RL: Datasets for Deep Data-Driven RL](https://arxiv.org/abs/2004.07219) | offline datasets incl. Franka Kitchen, AntMaze |
| **OGBench** | [OGBench: Benchmarking Offline Goal-Conditioned RL](https://arxiv.org/abs/2410.20092) | offline goal-conditioned locomotion / manipulation, incl. pixels |

---

> [!note] Real-robot results
> - **Humanoid (whole body):** BFM-Zero (G1) is essentially the only reward-free pretrained controller deployed so far.
> - **Quadruped:** DADS (Minitaur), Constrained Skill Discovery (ANYmal).
> - **Manipulation:** RIG, Skew-Fit, Actionable Models, Stable Contrastive RL, ALAN, SWIM.
> - Everything else is simulation only.
