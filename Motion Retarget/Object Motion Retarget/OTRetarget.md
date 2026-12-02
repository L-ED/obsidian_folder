#motion-retargeting #humanoid #papers #contact

**OTRetarget**. Besset et al., 2026.

[arXiv 2609.36602](https://arxiv.org/abs/2609.36602) · [Project](https://simple-robotics.github.io/publications/otretarget/)

Related notes · [[Object Motion Retarget Methods]]

> [!summary] TL;DR
> Use entropic optimal transport to match surface interactions. Constrained IK solves for robot and object poses together, allowing the object path to adapt to the robot.

---

Uses optimal transport to match interaction geometry and jointly adjusts robot and object motion.

# Input and output

OTRetarget takes a human demonstration with object motion and geometry. It outputs humanoid and object trajectories that preserve interactions even when the robot has different reach or a replacement object has a different shape.

# Key components

1. Describe interactions using signed distances, nearest surface points, and relative directions.
2. Use entropic optimal transport to associate these features across human, robot, and object geometries. This provides contact targets even when the surfaces lack one-to-one correspondences.
3. Solve constrained inverse kinematics for both robot configuration and object poses at each frame. The solver balances contact preservation and motion style, including interactions between objects such as a box and a table.

# Evidence and comparison

The authors compare retargeting quality on OMOMO and deploy RL policies trained on the references on a physical G1, including two-handed box transfer onto a table. The defining difference from OmniRetarget is the use of surface correspondences and joint optimization of object motion in the native scene without global scene rescaling.
