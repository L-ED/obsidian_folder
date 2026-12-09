---
created: 2026-12-09
aliases:
  - Parkour motion datasets
---
#parkour #humanoid #datasets #mocap #motion-retargeting

Public motion datasets relevant to G1 / FB-CPR training, terrain traversal, and whole-body interaction. Compiled from the dataset search on 9 December 2026; links point to official releases and project pages. Dataset sizes refer to the release or collection described by each publisher, not necessarily independently captured motions.

Related notes · [[Parkour/Parkour Methods|Parkour Methods]] · [[Parkour/OmniRetarget|OmniRetarget]]

> [!summary] Where to start
> - **Parkour and terrain:** OmniRetarget and PARC provide motion–scene pairs; LAAS includes measured contact forces.
> - **Broad G1 motion training:** BONES-SEED, PHUMA, and Unitree's LAFAN1 retargeting release provide robot trajectories.
> - **Contact-rich manipulation:** OmniContact and OMOMO include object interactions.
> - **Behavioral diversity:** 100STYLE provides captured locomotion styles; Motion-X, Humanoid-X, and MotionMillion combine existing sources and/or video reconstruction.

---

# Humanoid robot trajectories

| Dataset | Description | Data / representation | Dataset download | Project / code and access notes |
| --- | --- | --- | --- | --- |
| **BONES-SEED** | 142,220 annotated motions; broad whole-body behavior, locomotion, and interaction. Parkour coverage within the released SEED subset has not been verified. | SOMA human motion and Unitree G1 trajectories; descriptions and temporal segmentation. | [Hugging Face](https://huggingface.co/datasets/bones-studio/seed) | [Official overview](https://bones.studio/datasets/seed) · [Viewer](https://github.com/bones-studio/seed-viewer) · [Custom license](https://bones.studio/info/seed-license). Gated; eligibility requirements apply. |
| **PHUMA** | Curated human motion with physics-constrained retargeting for G1 and H1-2. Relevant to broad locomotion and motion tracking. | `.npy` dictionaries: root translation, quaternion, joint positions, and FPS. | [Hugging Face](https://huggingface.co/datasets/DAVIAN-Robotics/PHUMA) | [Code and preparation](https://github.com/DAVIAN-Robotics/PHUMA). Hosted release excludes LAFAN1 and LocoMuJoCo portions; full preparation obtains those separately. Dataset card lists Apache-2.0. |
| **OmniRetarget** | 4 hours of G1 motion: 3 h object carrying, 0.5 h terrain interaction, and 0.5 h combined object–terrain interaction. Sources include OMOMO and in-house MoCap. | `.npz` containing `qpos` and `fps`; robot, object, and terrain assets. | [Hugging Face](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) | [Project](https://omniretarget.github.io/) · [Holosoma code](https://github.com/amazon-far/holosoma). Dataset card lists MIT; LAFAN1-derived data is excluded from this release. |
| **OmniContact** | Contact-rich box carrying, pushing, sliding, and soccer interactions. 690 processed source trajectories and 2,231 clips. | Raw human captures, portable BVH caches, G1 NPZ trajectories, object assets, and splits. | [Hugging Face](https://huggingface.co/datasets/lightcone02/OmniContact-Dataset) | [Project](https://omnicontact.github.io/). Gated; dataset card lists CC BY-NC 4.0. |
| **Unitree LAFAN1 Retargeting** | LAFAN1 motions retargeted to G1, H1, and H1-2 using IK and interaction constraints. | Robot trajectories and visualization scripts. | [Hugging Face](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) | Kinematic retargeting; dynamic and actuator constraints are not included. Consult the release and original LAFAN1 terms. |
| **GRAIL** | Synthetic, physics-validated G1 trajectories for stairs, slopes, curbs, sitting, pickup, and manipulation. Motion originates from a digital generation pipeline. | Robot trajectories, reconstructed human motion, object trajectories, source synthetic videos, and scene assets. | [Hugging Face](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL) | [Code](https://github.com/NVlabs/GRAIL) · [Documentation](https://nvlabs.github.io/GRAIL/). Dataset card lists CC BY-NC 4.0. |

# Human motion and large collections

| Dataset | Description | Data / representation | Dataset download | Project / code and access notes |
| --- | --- | --- | --- | --- |
| **AMASS** | Unifies optical motion-capture collections into a common parametric body representation. Diverse whole-body actions for motion priors. | Human body parameters; requires human-to-G1 retargeting. | [Official portal](https://amass.is.tue.mpg.de/) | Registration and dataset research terms apply; constituent collections overlap with many later releases. |
| **100STYLE** | Over 4 million frames of captured locomotion in 100 styles: walking, running, sidestepping, idling, and transitions. One performer across styles. | BVH at 60 FPS; frame-cut metadata and processed features. | [Zenodo](https://zenodo.org/records/8127870) | [Project and individual files](https://www.ianxmason.com/100style/). CC BY 4.0. |
| **Motion-X** | 81.1K expressive motion sequences, including body, hands, and face. Combines existing datasets and reconstructed online videos. | SMPL-X motion, semantic labels, and pose descriptions. | [Data access through project](https://motion-x-dataset.github.io/) | [Code](https://github.com/IDEA-Research/Motion-X). Source-specific access and licensing apply; not every sequence is optical MoCap. |
| **Humanoid-X** | Large collection combining existing motion datasets and video-derived motions, with text descriptions and humanoid representations. | Text descriptions, humanoid keypoints, and humanoid actions; only part of the human-pose data is directly released. | [Hugging Face](https://huggingface.co/datasets/USC-PSI-Lab/Humanoid-X) | [Code](https://github.com/sihengz02/UH-1). Remaining human-pose portions require upstream sources; original internet videos are not redistributed. |
| **MotionMillion** | Reports over 2 million sequences and 2,000 hours, combining video-derived motions and earlier collections. Includes martial arts, fitness, performance, dance, and sports. | Processed human-motion representations and annotations; some subsets require upstream preparation. | [Hugging Face](https://huggingface.co/datasets/InternRobotics/MotionMillion) | [Code](https://github.com/VankouF/MotionMillion-Codes). Gated; CC BY-NC-SA 4.0. Total scale includes aggregated data and mirrored subsets. |
| **OMOMO** | Approximately 10 hours of captured human–object interaction involving 15 objects. Useful for carrying and whole-body manipulation. | Human body motion, object trajectories, and geometry; requires retargeting. | [Downloads through official repository](https://github.com/lijiaman/omomo_release) | [Project](https://lijiaman.github.io/projects/omomo/). Check dataset and body-model terms separately from the code license. |

# Parkour and obstacle-focused sources

| Dataset | Description | Data / representation | Dataset download | Project / code and access notes |
| --- | --- | --- | --- | --- |
| **LAAS Parkour MoCap** | 65 sequences from 5 parkour experts: safety vault, kong vault, pull-up, and muscle-up. Includes measured contact forces. | C3D marker trajectories at 400 Hz, force measurements at 2 kHz, and RGB video. | [Official downloads](https://gepettoweb.laas.fr/parkour/) | No explicit data license was identified on the landing page. Requires skeletal reconstruction / retargeting for G1. |
| **Processed LAAS Parkour** | 28 trimmed sequences with 16-joint 3D positions and hand/foot contact forces, derived from the LAAS recordings above. | Processed motion/force files and aligned videos. | [Repository and data](https://github.com/zongmianli/Parkour-dataset) | Same underlying capture source as LAAS MoCap; not an independent dataset to add to its count. |
| **SFU / NUS Motion Capture** | Subject 0017 includes monkey vaults, parkour rolls, jumping off platforms into rolls, bench jumps, and runs. | BVH, FBX, C3D, and additional formats; individual files. | [Official database](https://mocap.cs.sfu.ca/) | Research use permitted; commercial use and resale prohibited by the database's stated terms. |
| **PARC** | Parkour motion–terrain pairs covering vaulting, climbing, jumping, running, platforms, and stairs. Includes initial captures and successive physics-generated augmentations. | Custom motion/terrain files; reader exposes root pose, joint rotations, contacts, and FPS. | [Hugging Face](https://huggingface.co/datasets/mxucg/PARC) | [Code and instructions](https://github.com/mshoe/PARC) · [Reader](https://github.com/mshoe/PARC/blob/main/scripts/read_motion_data.py). Dataset card lists MIT. |
| **LAFAN1 — original** | Broader locomotion collection with 17 obstacle sequences. Entire release: 77 sequences, 5 subjects, about 4.6 hours at 30 FPS. | Human BVH motion; requires retargeting. | [Official repository and archive](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | Supplementary terrain-traversal source. Check the original dataset license; Unitree's retargeting release uses the same captures. |

# Selection and integration notes

- **First candidates for bfm1:** OmniRetarget for parkour and scene interaction, PHUMA for general tracking, and BONES-SEED for broad G1 behavior coverage. Use 100STYLE when locomotion style diversity is the main goal.
- **Preserve scene context:** terrain and object interaction references depend on matching obstacle placement, scale, and contact timing. A trajectory alone does not reproduce the original task.
- **Convert representations:** G1 trajectories are not automatically compatible with bfm1's motion NPZ schema. Check root quaternion convention, joint/body order, FPS, and required velocities; compute body states with the target robot's forward kinematics where needed.
- **Avoid duplicate sources:** OmniRetarget includes OMOMO-derived motions; PHUMA and Humanoid-X reuse earlier collections; Motion-X and MotionMillion aggregate other datasets. Keep source IDs and split related clips together to prevent evaluation leakage.
- **Availability and licensing:** public download, gated access, and permissive licensing are different properties. License labels above summarize publisher pages rather than a legal review; upstream data and body-model terms may still apply.
