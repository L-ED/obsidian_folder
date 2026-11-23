---
tags: [trajectory-optimization, ddp, ilqr, humanoid, mpc]
created: 2026-11-23
---

# DDP methods for humanoid trajectory optimization

Related: [[Trajectory optimization]]

## Core variants
- **DDP** — Mayne 1966; Jacobson & Mayne 1970. Second-order dynamics derivatives: fast convergence, but expensive iterations for 30+ DoF robots.
- **iLQR / iLQG** — Li & Todorov 2004; Todorov & Li 2005. First-order dynamics derivatives only (Gauss–Newton). The most common choice; iLQG adds noise-aware feedback.
- **Regularized / line-search DDP** — Tassa, Erez & Todorov 2012. Levenberg–Marquardt style regularization of the value Hessian; robust whole-body humanoid MPC in MuJoCo. Basis of most later work.

## Handling constraints
- **Control-limited / box-DDP** — Tassa, Mansard & Todorov 2014. Torque limits via a box-constrained QP in the backward pass.
- **FDDP (feasibility-driven DDP)** — Mastalli et al. 2020, Crocoddyl. Multiple-shooting style gaps, so it can start from an infeasible warm start (e.g. a mocap clip). Used on Talos, ANYmal, Solo.
- **Box-FDDP** — Crocoddyl. FDDP with control limits.
- **Constrained DDP (active set / KKT)** — Xie, Liu & Hauser 2017. General equality and inequality constraints.
- **Augmented-Lagrangian DDP**
  - ALTRO — Howell, Jackson & Manchester 2019.
  - Proximal AL — Kazdadi, Carpentier & Ponce 2021.
  - ProxDDP / aligator — Jallet et al. 2022. Primal-dual multiple shooting for contact and kinematic constraints.
- **Interior-point DDP (IPDDP)** — Pavlov, Shames & Manzie 2021. Barrier functions for inequalities.
- **Nullspace-parametrized constrained DDP** — Mastalli et al. 2022, Crocoddyl. Equality constraints such as contacts.

## Contact and hybrid systems
- **Hybrid / multi-phase DDP** — Budhiraja, Carpentier, Mastalli & Mansard 2018; Li & Wensing 2020. Fixed contact sequence, impact maps at contact switches, switching-time optimization. Walking and jumping (MIT Mini Cheetah, humanoids).
- **DDP through contact-implicit (soft-contact) dynamics** — Tassa et al. 2012; Neunert et al. 2017. Works directly on MuJoCo's soft contact, no fixed contact schedule.
- **Contact-implicit DDP with complementarity relaxations** — relaxes the contact conditions so the solver discovers contact modes itself.

## Speed and real-time MPC
- **Parallel / multiple-shooting DDP** — Giftthaler et al. 2018 (GN-MS); Farshidian et al. (OCS2 SLQ-MPC). ANYmal and humanoids.
- **SLQ (sequential linear-quadratic)** — Sideris & Bobrow 2005; Farshidian et al. 2017. Continuous-time, constrained; whole-body MPC on legged robots.
- **Analytical-derivative DDP** — Pinocchio + Crocoddyl (Carpentier & Mansard 2018). Analytical instead of finite-difference derivatives; several times faster per step.
- **Sampling–DDP hybrids** — MPPI or CEM to warm-start or replace the backward pass (e.g. MuJoCo MPC planners alongside iLQG).

## Robustness and uncertainty
- **Min-max / H∞ DDP** — Morimoto & Atkeson 2003. Worst-case disturbances; biped walking.
- **Stochastic DDP / iLQG, risk-sensitive DDP** — Farshidian & Buchli 2015.
- **Unscented / sigma-point DDP** — Manchester & Kuindersma 2016. Expected cost under uncertainty via sigma points.

## Libraries
- **Crocoddyl** — FDDP, Box-FDDP, contact models.
- **aligator / ProxDDP** — constrained DDP.
- **OCS2** — SLQ / DDP MPC.
- **MJPC** — iLQG and sampling planners on MuJoCo.
- **ALTRO.jl** — augmented-Lagrangian iLQR (Julia).
- **Drake** — iLQR and other trajectory optimization.

## Notes for the G1 flip tracker (mjbatch `examples/g1_flip.py`)
Currently plain iLQR (no constraints) with receding-horizon commits.
- **Box-FDDP**: torque limits inside the solver instead of clipping; tolerates the infeasible mocap warm start.
- **Augmented-Lagrangian variant**: hard constraints (feet above the floor, joint limits) instead of cost weights.
