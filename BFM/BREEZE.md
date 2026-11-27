#bfm #rl #fb #offline-rl #diffusion

**Towards Robust Zero-Shot Reinforcement Learning** (BREEZE: *Behavior-REgularizEd Zero-shot RL with Expressivity enhancement*). Zheng, Teyssier, Zheng, Luo, Zhan. NeurIPS 2025.
Paper: [arXiv 2510.15382](https://arxiv.org/abs/2510.15382). Code: [github.com/Whiterrrrr/BREEZE](https://github.com/Whiterrrrr/BREEZE) (`agents/breeze/`).
Related: [[FB-CPR related work]], [[BFM-Zero losses]]

> [!summary] TL;DR
> Offline FB (forward-backward) zero-shot RL suffers from two problems:
> 1. **OOD extrapolation.** The policy's next action $\pi_z(s')$ in the FB / Q targets is out of the data, so it is overestimated.
> 2. **Low expressivity.** MLP F / B and a Gaussian actor can't model complex dynamics or multimodal actions.
>
> BREEZE fixes these with:
> - **Behavior regularization (IQL-style, in-sample).** An expectile value $V(s,z)$ is learned only from dataset actions. It replaces $\bar F(s', \pi(s'))^\top z$ in the Q-regularizer of F, and it defines an advantage.
> - **Policy extraction by advantage-weighted diffusion.** A task-conditioned diffusion policy is trained with weights $\exp(\alpha A)$. At action time, $K$ samples are drawn and the one with the best $F^\top z$ is kept (rejection sampling).
> - **Attention-based F and B.** F is a 2-token self-attention model; B is a full encoder-decoder Transformer.

---

# Key components (methods used)

1. **Forward-Backward representations (FB)** [Touati & Ollivier]. Successor measure $M^{\pi_z}(s,a,ds_+) \approx F(s,a,z)^\top B(s_+)\rho(ds_+)$, $Q_z = F^\top z$, $\pi_z = \arg\max_a F(s,a,z)^\top z$. Task inference: $z = \mathbb E_\rho[r(s) B(s)]$.
2. **FB TD loss** on $M$ (diagonal / off-diagonal Monte Carlo form) with **target networks** $\bar F, \bar B$ and **clipped double learning** (2 F heads, min over heads for the target).
3. **Orthonormality regularizer** on $B$: $\mathbb E[BB^\top] \approx I$.
4. **Q-regularizer on F** with the implicit reward $r_z(s') = B(s')^\top \mathbb E[BB^\top]^{-1} z$ (from VCFB / MCFB). BREEZE changes the bootstrap to $V(s')$ ("F-reg").
5. **IQL expectile regression** for an in-sample value $V(s,z) \approx \max_{a:\mu(a|s)>0} F(s,a,z)^\top z$.
6. **KL-constrained policy improvement.** Closed form $\pi^* \propto \mu \exp(\alpha A)$ (AWR / AWAC family).
7. **Weighted-regression diffusion policy** (exact energy guidance, from the authors' FISOR work). IDQL noise network (MLP-ResNet) with **FiLM** conditioning on $z$, VP noise schedule, DDPM sampling.
8. **EMA target policy** for all sampling.
9. **Rejection sampling** (IDQL / SfBC style) in two places:
   - training: $K_{train}$ candidates for the next action in the FB target;
   - evaluation: $K_{eval}$ candidates, argmax of $F^\top z$.
10. **Attention architectures.** F: two MLP encoders give a length-2 token sequence $[(s,z), (s,a)]$, then single-head self-attention blocks and two linear heads. B: `nn.Transformer` (encoder + decoder with a learnable query), with output normalized to radius $\sqrt d$.
11. **Mixed z sampling.** Half uniform on the $\sqrt d$ sphere, half $B(s)$ of dataset states.
12. **Dataset normalization** of states and actions (standard for diffusion policies).
13. **Optimization details in the code:**
    - AdamW (weight decay 0.03, $\beta = (0.9, 0.99)$) for F, B, V; AdamW for the policy;
    - element-wise gradient clamp to $[-1, 1]$ on F, B and the policy;
    - `CosineAnnealingWarmRestarts` on the F / B learning rate.

---

# Notation

| Symbol | Meaning | ExORL value |
|---|---|---|
| $\mathcal D = \{(s,a,s',a')\}$ | offline, reward-free dataset (normalized) | ExORL RND / APS / PROTO / DIAYN, full or 100k subsample |
| $b$ | mini-batch | 512 |
| $d$ | latent dim of z, F, B | 50 |
| $\gamma$ | discount | 0.98 |
| $F_\phi = (F_1, F_2)$ | forward map, 2 heads | |
| $B_\psi$ | backward map, $\lVert B \rVert = \sqrt d$ | |
| $V_\omega(s,z)$ | in-sample state value | |
| $\epsilon_\theta(a_t, t, s, z)$ | diffusion noise model = policy $\pi_z$ | |
| $\bar F, \bar B$ | EMA targets, $\lambda = 0.01$ | |
| $\bar\epsilon$ | EMA policy, $\lambda = 0.001$ | |
| $\tau$ | expectile | 0.99 (Kitchen 0.7) |
| $\alpha$ | advantage temperature | 0.05 (Kitchen 0.08 to 0.1) |
| $w_1$ | orthonormality weight | 10 |
| $\omega_q$ | F-reg weight | 0.001 or 1e-4 |
| $T$ | diffusion steps | 5 or 10 |
| $K_{train}, \rho_a, K_{eval}$ | rejection-sampling candidates, dataset next-action ratio, eval candidates | see table below |

---

# Data: dataset and sampling during learning

> [!important] Data flow at a glance
> - **Fully offline.** No environment interaction during training; the environment is used only for eval rollouts.
> - **The dataset is reward-free.** ExORL transitions come from *unsupervised exploration agents* (RND, APS, PROTO, DIAYN), so actions carry **no task information**.
> - **z is drawn independently of the transition.** Every training sample $(s,a,s',a')$ is paired with a **fresh, random** z. Task conditioning comes **only** from the losses: the FB target, the advantage weights, and the F-reg reward $B(s')^\top \mathrm{Cov}^{-1} z$.
> - **Every loss uses dataset actions $a$:** FB, F-reg, V and the policy.
> - **Policy-generated actions appear in only two places:**
>   - the next action $a'$ inside the FB target $\bar F(s', a', z)$, a fraction $1 - \rho_a$ of the batch, without gradient;
>   - at evaluation.

### Dataset preparation (once)
- Load the transitions $(s, a, r_{task}, s', a', \text{discount})$. $a'$ is the dataset's next action, used for the $\rho_a$ share.
- **Normalize with fixed dataset statistics:** $s \leftarrow (s - \mu_s)/\sigma_s$, $a \leftarrow (a - \mu_a)/\sigma_a$, for both `observations / next_observations` and `actions / next_actions`.
  - The policy therefore models **normalized actions**, and they are un-normalized only when acting: $a_{env} = a\,\sigma_a + \mu_a$.
  - Diffusion samples are **not clipped**.
- Full dataset, or a uniform 100k subsample (the robustness experiments).

### Per gradient step
1. **Transition batch.** `torch.randint` gives $b = 512$ indices drawn uniformly over the whole dataset, so (s, a, s', a') are i.i.d. transitions.
2. **Task vectors z** (B.5), one per sample:
   - all $b$: $z \sim \mathrm{Unif}(\sqrt d\, \mathbb S^{d-1})$, i.e. normalized Gaussian times $\sqrt d$;
   - each with probability `z_mix_ratio` = 0.5: $z_i \leftarrow \sqrt d \cdot \mathrm{normalize}(B(s_{\sigma(i)}))$ for a **random permutation** $\sigma$ of the batch states. That is $B(s)$ of *another* dataset state, computed with the online $B$, without gradient.
3. **Discount.** A constant $\gamma = 0.98$ for every sample. The code overrides the dataset discounts; ExORL has no terminal states.
4. **Next actions $a'$ for the FB target** (B.6, "training phase"):
   - each sample with probability $\rho_a$ keeps the **dataset** next action;
   - the rest get $K_{train}$ samples from the **EMA** diffusion policy at $(s', z)$ and keep $\arg\max_k \min_e F_e(s', a^{(k)}, z)^\top z$, using the *online* F. With $K_{train} = 1$ it is a plain sample.
5. **Same z everywhere.** The same $(s, a, s', z)$ batch feeds the FB loss, the F-reg, the V loss and the policy loss.

### Evaluation (every 10k updates, 10 rollouts per task)
- **Task inference.** Draw 10,000 reward-labeled dataset transitions ("z inference steps") and set $z = \sqrt d \cdot \mathrm{normalize}\big(\tfrac{1}{n} \sum_i r(s_i) B(s_i)\big)$. For goal-reaching domains (Jaco, Kitchen) the paper uses $z = B(s_{goal})$.
- **Acting.** `agent.eval()`, so dropout is off.
  - Draw $K_{eval}$ samples from the EMA policy and keep $\arg\max \min_e F_e(s, a, z)^\top z$.
  - Un-normalize the action.
  - The score is the IQM over seeds.

```mermaid
flowchart LR
  D[(Offline dataset D<br/>normalized s, a, s', a')] -->|uniform b=512| Bt[s, a, s', a']
  S[sphere √d] --> Z[z per sample]
  Bt -->|B of permuted s, 50%| Z
  Bt --> FB[FB loss + ortho + F-reg]
  Z --> FB
  Pi[EMA diffusion policy] -->|K_train samples at s', share 1-ρa| FB
  Bt --> V[V expectile loss]
  Z --> V
  Bt --> P[weighted DDPM loss]
  Z --> P
  V -->|A = F·z - V| P
  FB -->|F| V
  P -->|EMA 0.001| Pi
```

---

# Models

| Model                                                                       | Architecture (official code)                                                                                                                                                                                                                                                                                                          | Input                      | Updated by / loss                                                                                                                           | Data used in the update                                                                             | Target / EMA                                                      | Optimizer                                                                                                                               |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **F** forward map $F_\phi(s,a,z) \to (F_1, F_2) \in \mathbb R^{2 \times d}$ | 2 MLP preprocessors (Linear 1024, ReLU, Linear 1024, ReLU, Linear 512, ReLU) on $[s,z]$ and $[s,a]$ → 2-token sequence → 2 × (single-head self-attention, RMSNorm-FFN(GELU, ×4) residual, dropout, LayerNorm) → flatten (1024) → 2 heads: Linear 256 → Linear $d$ (no activation in between)                                          | $s, a, z$ (all normalized) | $\mathcal L_{FB} + \omega_q \mathcal L_{F\text{-reg}}$                                                                                      | dataset $(s,a)$; $s'$; fresh $z$; target uses $a'$ from policy or dataset                           | $\bar F$: soft update, $\lambda = 0.01$ per step                  | AdamW, lr 1e-4, wd 0.03, $\beta = (0.9, 0.99)$, grad clamp ±1, cosine warm restarts ($T_0 = 5$, $T_{mult} = 2$, $\eta_{min} = 10^{-5}$) |
| **B** backward map $B_\psi(s) \in \sqrt d\, \mathbb S^{d-1}$                | Linear(obs → 256) as one encoder token; `nn.Transformer` (d_model 256, 8 heads, 2 encoder + 2 decoder layers, FF 2048, ReLU, dropout 0.1, post-norm); decoder input = learnable query + GELU(Linear(position 0)); output Linear(256 → d); L2-normalize × $\sqrt d$                                                                    | $s'$ (normalized)          | $\mathcal L_{FB} + w_1 \mathcal L_{ortho}$ + gradient through the implicit reward in $\mathcal L_{F\text{-reg}}$ (not detached in the code) | dataset next states $s'$ of the batch                                                               | $\bar B$: soft update, $\lambda = 0.01$                           | same optimizer as F (one AdamW, two param groups; B lr = F lr × 1)                                                                      |
| **V** value $V_\omega(s,z)$                                                 | MLP: Linear 512, LayerNorm, Tanh, Linear 512, ReLU, Linear 1 (orthogonal init)                                                                                                                                                                                                                                                        | $s, z$                     | expectile loss, Eq. 7                                                                                                                       | dataset $(s,a)$, regressed on $\min_e F_e(s,a,z)^\top z$ from the **pre-update** online F, detached | none                                                              | AdamW, lr 3e-4, wd 0.03, $\beta = (0.9, 0.99)$, no clamp                                                                                |
| **Policy** $\epsilon_\theta(a_t, t, s, z)$, a diffusion noise model (IDQL)  | time: random-Fourier "learned" embedding (64; kernel ~ $\mathcal N(0, 0.2^2)$), MLP 64 → 128 → 128 (Mish); input $[t_{emb}, a_t, s]$ → Linear 1024 → 3 × ResNet block (Dropout 0.1, LayerNorm, Linear 4096, Mish, **FiLM** $\gamma(z) \odot h + \beta(z)$ with zero-initialized γ, β, Linear 1024, residual) → Mish → Linear $\dim A$ | $a_t, t, s, z$             | weighted DDPM loss, Eq. 12                                                                                                                  | dataset $(s,a)$, weights from the **updated** F and V                                               | $\bar\epsilon$: EMA, $\lambda = 0.001$, **used for all sampling** | AdamW, lr 1e-4 (default wd 0.01, β), grad clamp ±1                                                                                      |
| **$\bar F, \bar B$**                                                        | copies of F, B                                                                                                                                                                                                                                                                                                                        |                            | soft update after every step                                                                                                                |                                                                                                     |                                                                   |                                                                                                                                         |
| **$\bar\epsilon$** EMA policy                                               | copy of the policy                                                                                                                                                                                                                                                                                                                    |                            | $\bar\epsilon \leftarrow 0.001\,\epsilon_\theta + 0.999\,\bar\epsilon$                                                                      |                                                                                                     | samples next actions (training) and eval actions                  |                                                                                                                                         |

Diffusion schedule (VP, discrete): $\beta_t = 1 - \exp\!\big(-\tfrac{b_{min}}{T} - \tfrac12 (b_{max} - b_{min}) \tfrac{2t - 1}{T^2}\big)$, with $b_{min} = 0.1$, $b_{max} = 10$, $t = 1..T$. Then $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod \alpha$.

---

# Losses

Batch $\{(s_i, a_i, s'_i, a'_i, z_i)\}_{i=1}^b$, heads $e \in \{1, 2\}$.

### 1. FB loss (F and B), Eq. 4
Successor-measure matrices, using $B$ of the batch next states as the "future" samples $s_+$:
$$
M_e[i,j] = F_e(s_i, a_i, z_i)^\top B(s'_j), \qquad
\bar M[i,j] = \min_e \bar F_e(s'_i, a'_i, z_i)^\top \bar B(s'_j)
$$
$$
\mathcal L_{FB} = \sum_e \Big[ \tfrac12 \underset{i \neq j}{\mathrm{mean}} \big(M_e[i,j] - \gamma \bar M[i,j]\big)^2 \;-\; \underset{i}{\mathrm{mean}}\, M_e[i,i] \Big]
$$
The diagonal is the one-step occupancy of the real next state; the off-diagonal is the TD bootstrap, with $s'_j$ standing in for an independent sample of $\rho$.

### 2. Orthonormality loss (B)
$$
\mathcal L_{ortho} = \underset{i \neq j}{\mathrm{mean}} \big(B(s'_i)^\top B(s'_j)\big)^2 - 2\,\underset{i}{\mathrm{mean}} \lVert B(s'_i) \rVert^2
$$
Weight $w_1 = 10$. It pushes $\mathbb E[BB^\top] \to I$. Our bfm1 version is half of this, so the equivalent coefficient there is 20.

### 3. Behavior-regularized F loss "F-reg" (F, and B through the reward), Eq. 9
$$
\hat r_i = B(s'_i)^\top \mathrm{Cov}^{-1} z_i, \qquad \mathrm{Cov} = \tfrac1b \textstyle\sum_j B(s'_j) B(s'_j)^\top
$$
$$
\mathcal L_{F\text{-reg}} = \tfrac12 \sum_e \underset{i}{\mathrm{mean}} \Big( F_e(s_i, a_i, z_i)^\top z_i - \hat r_i - \gamma\, V(s'_i, z_i) \Big)^2
$$
- $V(s')$ is computed **before** the V step and detached.
- This replaces the original FB Q loss (Eq. 5), whose target $\bar F(s', \pi(s'))^\top z$ evaluates an OOD action.
- Total representation loss: $\mathcal L_{FB} + w_1 \mathcal L_{ortho} + \omega_q \mathcal L_{F\text{-reg}}$, with $\omega_q = 10^{-3}$ or $10^{-4}$.

### 4. Value loss (V), Eqs. 6 and 7: IQL expectile, in-sample
$$
V(s,z) := \max_{a:\, \mu(a|s) > 0} F(s,a,z)^\top z
\quad\Rightarrow\quad
\mathcal L_V = \underset{i}{\mathrm{mean}}\; \big|\tau - \mathbb 1(u_i < 0)\big|\, u_i^2, \qquad u_i = \mathrm{sg}\big[\min_e F_e(s_i, a_i, z_i)^\top z_i\big] - V(s_i, z_i)
$$
- $\tau = 0.99$ approximates the max over **dataset actions only**, so there is no OOD action.
- Performance rises almost monotonically with $\tau$.

### 5. Policy loss (diffusion), Eqs. 10 to 12: advantage-weighted DDPM
KL-constrained improvement $\max_\pi \mathbb E_{a \sim \pi}[F^\top z - V]$ s.t. $D_{KL}(\pi \Vert \mu) \le \epsilon$ gives
$$
\pi_z^*(a|s) \propto \mu(a|s)\, \exp\big(\alpha (F(s,a,z)^\top z - V(s,z))\big)
$$
To sample from it, train a diffusion model by **weighted regression**:
$$
w_i = \min\Big(\exp\big(\alpha\, (\min_e F_e(s_i, a_i, z_i)^\top z_i - V(s_i, z_i))\big),\ 100\Big)
$$
$$
a_t = \sqrt{\bar\alpha_t}\, a_i + \sqrt{1 - \bar\alpha_t}\, \epsilon, \quad t \sim \mathcal U\{0..T-1\},\ \epsilon \sim \mathcal N(0, I)
$$
$$
\mathcal L_\pi = \underset{i}{\mathrm{mean}}\; w_i\, \lVert \epsilon - \epsilon_\theta(a_t, t, s_i, z_i) \rVert_2^2
$$
- The weights are **not normalized**, so $\alpha = 0.05$ is tied to the Q scale.
- The weights use F and V **after** this step's updates.

### 6. Action selection: rejection sampling, Eq. 13
DDPM ancestral sampling with $\bar\epsilon$, from $x_T \sim \mathcal N(0, I)$:
$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \Big(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar\alpha_t}}\, \bar\epsilon(x_t, t, s, z)\Big) + \mathbb 1[t > 0] \sqrt{\beta_t}\, \xi
$$
$$
a^* = \arg\max_{a^{(k)},\ k = 1..K} \min_e F_e(s, a^{(k)}, z)^\top z
$$
$K = K_{train}$ for the FB target and $K_{eval}$ (64) at test time.

---

# Algorithm (pseudocode, following the official code order)

```text
Require: dataset D, d=50, b=512, N=1e6, w1=10, ωq, τ=0.99, α=0.05, ρa, K_train, K_eval, T
normalize D: s ← (s-μs)/σs, a ← (a-μa)/σa      # fixed dataset statistics
init F (2 heads), B (orthogonal init), V; diffusion ε_θ
F̄ ← F, B̄ ← B, ε̄ ← ε_θ

for n = 1..N:
    (s, a, s', a'_D) ← uniform batch of b transitions from D
    # ---- task vectors ----
    z ← √d · normalize(N(0, I))                          # sphere
    mix ← Bernoulli(0.5)^b
    z[mix] ← √d · normalize(B(s[perm][mix]))             # B of other dataset states, no grad
    # ---- next actions (no grad) ----
    keep ← Bernoulli(ρa)^b ;  a' ← a'_D
    cand ← ε̄.sample(s'[~keep], z[~keep], K_train)         # EMA policy, T DDPM steps
    a'[~keep] ← cand[argmax_k min_e F_e(s', cand_k, z)ᵀz]
    V_next ← V(s', z)                                    # before the V step
    M̄ ← min_e F̄_e(s', a', z) · B̄(s')ᵀ                    # b×b target, no grad
    # ---- representation losses ----
    F1, F2 ← F(s, a, z) ;  B' ← B(s')
    L_FB    ← Σ_e [ ½ mean_{i≠j}(F_e B'ᵀ − γ M̄)²_ij − mean_i (F_e B'ᵀ)_ii ]
    r̂       ← (B' · inv(B'ᵀB'/b)) · z                     # implicit reward (row-wise)
    L_Freg  ← ½ Σ_e mean( F_e·z − r̂ − γ·V_next )²
    # ---- value step (uses pre-update F) ----
    u   ← stopgrad(min(F1·z, F2·z)) − V(s, z)
    L_V ← mean(|τ − 1(u<0)| · u²) ;  AdamW step on V
    # ---- F / B step ----
    L_ortho ← mean_{i≠j}(B'_i·B'_j)² − 2·mean_i ‖B'_i‖²
    step F, B on L_FB + w1·L_ortho + ωq·L_Freg            # grad clamp ±1, AdamW
    lr_scheduler.step()                                  # cosine warm restarts
    # ---- policy step (uses updated F, V) ----
    A ← min_e F_e(s, a, z)·z − V(s, z) ;  w ← min(exp(α·A), 100)   # no grad
    t ~ U{0..T−1}, ε ~ N(0, I) ;  a_t ← √ᾱ_t·a + √(1−ᾱ_t)·ε
    L_π ← mean( w · ‖ε − ε_θ(a_t, t, s, z)‖² ) ;  step ε_θ (grad clamp ±1)
    # ---- targets ----
    F̄ ← 0.01·F + 0.99·F̄ ;  B̄ ← 0.01·B + 0.99·B̄ ;  ε̄ ← 0.001·ε_θ + 0.999·ε̄

    every 10k steps: eval (dropout off)
        z_task ← √d · normalize(mean_i r(s_i) B(s_i)) over 10k labeled samples   (goal: z = B(goal))
        act: K_eval samples from ε̄ → argmax min_e F_e(s,a,z_task)ᵀz_task → un-normalize
```

Paper Algorithm 1 has the same content in a looser order: F/B update, then V, then policy.

---

# Hyperparameters

**General (Table 4):** AdamW; representation lr 1e-4, V lr 3e-4, policy lr 1e-4; $\gamma$ 0.98; 1M steps; batch 512; soft update 0.01 (representation) and 0.001 (policy); $d = 50$; z mix 0.5; 10,000 z-inference samples; $w_1 = 10$; VP schedule; advantage clip $(-\infty, 100]$.
Architecture: F (preprocessor 1024 × 2 → 512, 2 attention blocks, heads 256, dropout 0.1); B (8 heads, 2 + 2 layers, d_model 256, FF 2048, dropout 0.1, ReLU); V (512 × 2, ReLU); policy (3 blocks × 1024, Mish, learned time embedding).

**Domain-specific (Tables 5 and 6):**

| Setting | $K_{train}$ | $\rho_a$ | $K_{eval}$ | $\tau$ | $\omega_q$ | $T$ | $\alpha$ |
|---|---|---|---|---|---|---|---|
| Walker (full) | 9 | 0.1 | 64 | 0.99 | 1e-3 | 5 | 0.05 |
| Jaco (full) | 1 or 9 | 0 or 0.1 | 64 | 0.99 | 1e-3 or 1e-4 | 5 or 10 | 0.05 |
| Quadruped (full) | 1 | 0 | 64 | 0.99 | 1e-3 | 10 | 0.05 |
| Kitchen mixed / partial | 1 / 2 | 0 / 0.2 | 16 / 4 | 0.7 | 1e-3 | 5 | 0.1 / 0.08 |
| 100k subsets | 1 to 8 | 0 to 0.2 | 32 | 0.99 | 1e-4 to 1e-3 | 10 | 0.05 |

The repo `config.yaml` defaults are $\rho_a = 0$, $K_{train} = 1$, $K_{eval} = 64$, $\alpha = 0.05$, $\tau = 0.99$, $\omega_q = 0.001$, $T = 10$.

---

# Results and ablations (short)

- **ExORL, 12 tasks × 4 datasets:** best or near-best IQM almost everywhere.
- **Stability:** much smoother and faster learning curves; the 100k-subset gains over FB, VCFB and MCFB are large (Table 2).
- **Kitchen:** FB ≈ 0, BREEZE is comparable to or better than HILP.
- **Ablation:**
  - removing the attention F / B or the diffusion policy each hurts;
  - the combination matters most (Table 3);
  - simply scaling MLP F / B does **not** help (Fig. 2).
- **Hyperparameters:** $\tau$ performs best near 0.99 (monotone); $\alpha$ peaks at 0.05.
- **Cost:** diffusion sampling is slow ($K \times T$ network passes per action). Runs fit on one A6000 (< 23 GB).

---

# Code vs paper: details easy to miss

- **Next actions:** the FB target uses the EMA policy samples, and with $K_{train} > 1$ they are chosen by the **online** F (`predict_q`), not $\bar F$.
- **M target:** $\min(\bar M_1, \bar M_2)$, i.e. the min of the full matrices. This is the "clipped double M-learning".
- **Implicit reward:** computed with the **online** $B(s')$ and `torch.inverse(cov)` *with* gradient. $\mathcal L_{F\text{-reg}}$ therefore also trains B; only $V_{next}$ is detached.
- **Update order:** V is updated **inside** the FB step, on Q from the same forward pass of the pre-update F. The policy is updated afterwards, with the updated F and V.
- **No target V:** none is used anywhere ($V(s')$ comes from the online V).
- **Gradient clamp and schedule:** the element-wise grad clamp ±1 applies to F, B and the policy, not to V. The LR scheduler is stepped every update ($T_0 = 5$, $T_{mult} = 2$), so it decays to $10^{-5}$ over cycles that double in length.
- **Dropout:** it stays on during training, including when sampling next actions and computing targets. It is off only in `agent.eval()`.
- **B input:** the `position_encoding` flag is off, so the encoder input is a single token (input_proj(s)).
- **F heads:** two stacked Linear layers with no activation between them, so effectively a linear map of the 1024-d flattened tokens.

---

# Port in bfm1 (G1, online), for reference

`bfm1/src/bfm1/agents/breeze/`, task `Bfm1-Breeze-Unitree-G1`. It follows the official training: same losses, update order, AdamW, grad clamp, cosine LR, $d = 50$, $b = 512$, fresh z per update, and the actor advantage $F^\top z - V$ only. Differences forced by online humanoid tracking:
- **Data:** the replay buffer is the dataset. It is filled online by the EMA diffusion policy, with rollouts in eval mode.
  - **MotionLib** (expert mocap states, no actions) acts as the "dataset" for the B-encoded half of z: the expert window encoding $\mathrm{mean}_{8}\, B$.
  - The other half is the sphere.
- **Normalization:** running obs normalizer; actions raw in $[-1, 1]$ and clamped.
- **Discount:** keeps terminations.
- **F-reg:** off ($\omega_q = 0$). With it on, $V \leftrightarrow F$ diverged online.
- **FB-CPR extras:** the discriminator, its critic and $V_{disc}$ still train, but don't reach the policy.
