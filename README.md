# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## Cup stacking report and reproduction

The [English PDF](report.pdf) uses the public cup-stacking task and ACT. For
the full iteration history and historical commands, see the
[experiment notes](report.md). Run the commands below from the repository root.

### Assets and environment

| Asset | Local status |
|---|---|
| Dataset versions v1, v2b, v3, v4, v8, v9 | Retained under `datasets/local/` (`cup_v9n` is the v9 top-up before merging; `cup_v8fix` is a hard-linked v8 copy with a corrected metadata index, used only for the v9 merge) |
| Dataset v5 | Reconstructed from the retained v2b and v4 in the recorded merge order. Matches the original totals (292 episodes, 190,740 frames). Original byte identity is unverified. |
| Datasets v6 and v7 | The original recordings were removed after the experiments. See the experiment notes for collection seeds, merge sources and rollout logs. |
| v9 ACT with temporal ensembling (final policy) | Published on Hugging Face (table below); includes weights, processor configurations and statistics, inference config, and training config. |
| v8 ACT with temporal ensembling | Published on Hugging Face (same file layout). |
| v4 ACT with temporal ensembling (reference policy) | Published on Hugging Face (40k steps, seed 1000, same inference settings as v8). |
| Public release | Hugging Face (public, verified readable without a token on 2026-12-14). Datasets carry the tag `v3.0` that LeRobot reads. |

| Hugging Face resource | Revision |
|---|---|
| [MintIce/cup_v1](https://huggingface.co/datasets/MintIce/cup_v1) | `6260bbc4af7ea0d4a3ebe53a144e66fc12d30678` |
| [MintIce/cup_v2b](https://huggingface.co/datasets/MintIce/cup_v2b) | `5b03b24155bd976180228c5b414403ff299c34b1` |
| [MintIce/cup_v3](https://huggingface.co/datasets/MintIce/cup_v3) | `5a85635e7582db805d2c70d1b95280912c573056` |
| [MintIce/cup_v4](https://huggingface.co/datasets/MintIce/cup_v4) | `444a17c5e56127a15515b982f4a7f1604baf2058` |
| [MintIce/cup_v8](https://huggingface.co/datasets/MintIce/cup_v8) | `948501bcb3998ffa82190eb558d56a343f9504c9` |
| [MintIce/cup_v9](https://huggingface.co/datasets/MintIce/cup_v9) (final dataset) | `5202aef2ccd6a00a943aa2f887a808b41d1ed73a` |
| [MintIce/act_cup_v8_te](https://huggingface.co/MintIce/act_cup_v8_te) | `03d4858a2701cd7b820d694f346b4f952ab1ea41` |
| [MintIce/act_cup_v9_te](https://huggingface.co/MintIce/act_cup_v9_te) (final checkpoint) | `48eb68786b9de10e6cbfabfab54ac3f831e4d257` |
| [MintIce/act_cup_v4_te](https://huggingface.co/MintIce/act_cup_v4_te) (reference checkpoint) | `82d70e41d85193039f9ff1edc6f097aa32f322af` |

The project implementation and [evaluation configuration](eval/cup_stacking_eval.py)
are recorded in commit `86dcc6d3c49f5c67dd17e5a5657def2f4c0a30b9` of this repository.
The evaluation file's SHA-256 is
`5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.
The local v9 `model.safetensors` SHA-256 is
`3a619100f58e4fdd6577bb34fba55eef59d01b401917cabaf021f07a9061e7a3`
(v8: `0c9a599228e90209f3c1d236b040b4faf4eb125fd4521955849f26bd352e2482`);
both inference `config.json` files have SHA-256
`f5f85aff9209276868bb1e9e3cf1e2f4ecd1bd8897b4d3eed6ba9a422e66c82a`.
The v1 and v2b checkpoints (40,000 steps, training seed 1000, datasets
`cup_v1` and `cup_v2b` at the revisions above) are evaluated only in the round
comparison and are not published. Their retained `model.safetensors` files have
SHA-256 `43b32cbf2bb8e7769c1d9534e537532d0e33ddecc73ad66c41966407656d375d` (v1)
and `bce8312686470817f86fb2ed89ed0fa87ab4e760aeee0f0d8eb37cfe8ca89fe6` (v2b).
The v4, v8 and v9 open-loop results use the published weights with
ensembling disabled (v4: `fda851ef0e0a6aa9a6f569a4b6a525bdcda0238971165139ba41b0788cad0141`).
Record the Hub commit revision for each published dataset and model and
verify anonymous access before submission.

The workstation checked during this revision has an RTX 4070 (12 GB), an
Intel i7-10700, about 62 GiB of OS-visible RAM and Ubuntu 24.04.5 LTS.
The installed environments use Python 3.11.15 and LeRobot 0.4.4. Training
uses PyTorch 2.7.0. Simulation uses PyTorch 2.7.0+cu128, Isaac Sim 5.1.0.0
and Isaac Lab package version 0.54.3.

### Record and verify v8

With v4 already available, collect the additional data in the simulator
environment. v4 was recorded in four batches with seeds 600, 601, 701 and
702. The v8 recording uses seed 1300 and samples hover perturbations with
probability 0.5. The 114 retained additional episodes include 51 with a
logged perturbation marker. The [state machine](packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py)
defines the XY offset sampling, fade and action-label override.

```bash
source scripts/sim_env.sh
CUP_XY_NOISE_PROB=0.5 python scripts/datagen/generate.py \
  --task HCIS-CupStacking-SingleArm-v0 --num_demos 200 --device cuda \
  --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id local/cup_v8n --seed 1300
```

From the general environment, create a new merged dataset directory (skip the
merge if the original v8 directory is available) and run the three coverage
specs, the terminal-state audit and the official LeRobot viewer.

```bash
uv run python scripts/merge_datasets.py local/cup_v8 datasets/local/cup_v4 datasets/local/cup_v8n
uv run python scripts/store.py ingest --dataset datasets/local/cup_v8
uv run python scripts/store.py verify --store stores/cup_v8 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
uv run python scripts/audit_cup_stacking.py terminal datasets/local/cup_v8 --split-at 170
uv run lerobot-dataset-viz --repo-id local/cup_v8 --root datasets/local/cup_v8 \
  --episode-index 0 --num-workers 0
```

The audit checks every saved frame as well as the last frame per episode and
checks the inclusive [evaluation predicate](eval/cup_stacking_eval.py).
For v8, 272/284 pass (163/170 from v4 and 109/114 from the additional recording).
The maximum absolute offsets are 3.43 cm on X and 4.15 cm on Y, with maximum
radial XY distance 5.39 cm. Height is 8.57–9.26 cm. All 12 violations are
lateral. All 284 episodes pass at least once; all 12 terminal misses passed earlier. The existing dataset and model are kept for traceability. The
[official visualizer screenshot](report_figs/lerobot_v8_episode0.png) shows
v8 episode 0 and was captured in the local Rerun viewer.

### Record and verify v9

v9 adds long-transport demonstrations: the blue cup is sampled from the left
7 cm and the pink cup from the right 7 cm of their evaluation ranges (start
distance 26.9–41.6 cm). The transport and release phases are lengthened from
120/40 to 220/60 steps (`CUP_TRANSPORT_STEPS`, `CUP_RELEASE_STEPS`; the
defaults keep v4/v8 timing). The recording uses seed 1500 and keeps the v8
perturbation; 87 of 170 attempts succeeded (49 with a perturbation marker).
[`logs/run_v9_20261216.sh`](logs/run_v9_20261216.sh) runs recording, merge,
verification, training and all v9 evaluations; its core steps are:

```bash
source scripts/sim_env.sh
CUP_POSE_RANGES='{"blue_cup": {"x": [-0.10, -0.03]}, "pink_cup": {"x": [0.03, 0.10]}}' \
CUP_TRANSPORT_STEPS=220 CUP_RELEASE_STEPS=60 CUP_XY_NOISE_PROB=0.5 \
  python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 170 --device cuda \
  --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id local/cup_v9n --seed 1500
```

The merged `cup_v8` keeps its sources' values in the
`meta/episodes/file_index` column although it has a single metadata file, so
merging it again fails. The script fixes this column in a hard-linked copy
(`cup_v8fix`) and leaves `cup_v8` unchanged:

```bash
uv run python scripts/merge_datasets.py local/cup_v9 datasets/local/cup_v8fix datasets/local/cup_v9n
uv run python scripts/store.py ingest --dataset datasets/local/cup_v9
uv run python scripts/store.py verify --store stores/cup_v9 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
uv run python scripts/audit_cup_stacking.py terminal datasets/local/cup_v9 --split-at 284
```

All three specs are met. 355/371 pass at the last frame (272/284 from v8,
83/87 from the top-up); all 371 pass at least once. Episodes starting at
least 30 cm apart rose from 6 (v8) to 83.

After v9 was trained, a state-machine diagnosis (`CUP_SM_DEBUG=1`, logs
`logs/smdbg_longdist_*.log` and `logs/smab_*.log`) found that the release
target (9 cm above the pink cup) is unreachable once the cups stack, so the arm
keeps pressing. `CUP_RELEASE_Z=0.175` raised scripted success on seed 1700
from 7/30 to 23/30 (long distance) and 11/20 to 18/20 (default scenes). It is
off by default and was not used for any dataset in the report.

### Train and run the final ACT

Training seed is 1000. Steps scale with the episode count (v8: 70,000 steps for
284 episodes in 5 h 46 min; v9: 90,000 steps for 371 episodes in 7 h 25 min).

```bash
uv run lerobot-train --dataset.repo_id=local/cup_v9 --dataset.root=datasets/local/cup_v9 \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.push_to_hub=false --wandb.enable=false --seed=1000 \
  --batch_size=16 --steps=90000 --save_freq=10000 --num_workers=6 \
  --output_dir=outputs/train/act_cup_v9
```

For a newly trained policy, copy
`outputs/train/act_cup_v9/checkpoints/last/pretrained_model/` to a new inference
checkpoint directory. In the copied `config.json`, set
`temporal_ensemble_coeff` to `0.01` and `n_action_steps` to `1`, keeping
`chunk_size` at `100`. Keep the copied processor files and weights together.
The retained final checkpoint already has these settings.

To reproduce a held-out result (seed 2027, 100/100), download the final policy
and evaluate it:

```bash
uv run hf download MintIce/act_cup_v9_te --revision 48eb68786b9de10e6cbfabfab54ac3f831e4d257 \
  --local-dir outputs/act_cup_v9_te
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/act_cup_v9_te --policy_action_horizon=1 \
  --num_envs=1 --eval_rounds=100 --seed=2027 --device=cuda --enable_cameras --headless
```

All reported results use one evaluation environment: the course starter with
upstream commits `99327bf` (re-render after reset) and `60e3e6e` (joint
damping 10 in rollout, matching the recordings, and scene factors keyed to the
episode index). Preliminary runs on the earlier starter keep their logs but are
not used in the report. `scripts/diag_rollout.py` is `scripts/rollout.py` plus
per-trial lift/offset lines, optional gripper traces (`DIAG_TRACE=1`) and
optional frames (`DIAG_FRAMES_DIR`).

The reported results are reproduced by six scripts, run in this order:

- [`logs/run_cup_retrain_20261214.sh`](logs/run_cup_retrain_20261214.sh)
  trains v1, v2b and v4 (40k steps, seed 1000) and evaluates them.
- [`logs/run_cup_eval_aligned_20261214.sh`](logs/run_cup_eval_aligned_20261214.sh)
  evaluates v8 and v4 on seeds 42, 31, 7 and 2026.
- [`logs/run_cup_eval_v4r_openloop_20261215.sh`](logs/run_cup_eval_v4r_openloop_20261215.sh)
  evaluates v4 open loop on seeds 31, 7 and 2026.
- [`logs/run_cup_trace_ablation_20261215.sh`](logs/run_cup_trace_ablation_20261215.sh)
  reruns v4 and v8 on seed 2026 with gripper traces and frames (failure
  analysis, screenshots), then evaluates the two remaining inference-ablation
  cells on seed 42.
- [`logs/run_v9_20261216.sh`](logs/run_v9_20261216.sh) records, merges,
  verifies and trains v9, then evaluates v9 on seeds 42, 2026, 7, 31 and 2027
  and v8 on seed 2027.
- [`logs/run_v9_moreseeds_20261217.sh`](logs/run_v9_moreseeds_20261217.sh)
  evaluates v9 and v8 on the held-out seeds 2028 and 2029.
- [`logs/run_v9_openloop_frames_20261217.sh`](logs/run_v9_openloop_frames_20261217.sh)
  evaluates v9 open loop on seed 42 and saves rollout screenshots of v8 and
  v9 on held-out seed 2029 (episodes 0–4).

Training needs about 8.5 GB of GPU memory and Isaac about 5 GB, so the
scripts run one job at a time on a 12 GB GPU. The no-ensembling variants
`outputs/variants/act_cup_v8_noTE` and `outputs/variants/act_cup_v9_noTE` link
the v8 and v9 weights and set `temporal_ensemble_coeff: null` and
`n_action_steps: 100`.

| Policy | Inference | Seed 42 (50) | Seed 31 (100) | Seed 7 (100) | Seed 2026 (100) | 2027 | 2028 | 2029 |
|---|---|---|---|---|---|---|---|---|
| v1 | open loop | 1/50 | | | | | | |
| v2b | open loop | 13/50 | | | | | | |
| v4 | open loop | 45/50 | 85/100 | 80/100 | 76/100 | | | |
| v4 | re-plan every 25 steps | 14/50 | | | | | | |
| v4 | re-plan every step | 1/50 | | | | | | |
| v4 | ensembling | 41/50 | 80/100 | 79/100 | 76/100 | | | |
| v8 | open loop | 48/50 | | | | | | |
| v8 | re-plan every 25 steps | 24/50 | | | | | | |
| v8 | re-plan every step | 2/50 | | | | | | |
| v8 | ensembling | 49/50 | 97/100 | 98/100 | 87/100 | 93/100 | 90/100 | 91/100 |
| v9 (final) | open loop | 50/50 | | | | | | |
| v9 (final) | ensembling | 50/50 | 100/100 | 100/100 | 99/100 | 100/100 | 100/100 | 100/100 |

Seed 31 was the held-out test of v8 against v4, reserved until the v8 decisions
were final. v9 was designed from the failures on seeds 42, 31, 7 and 2026;
seeds 2027–2029 are its held-out tests (2027 fixed before v9 training, 2028 and
2029 added afterwards, none used for any decision). The paired audit checks matching
evaluator metadata, cup positions, lighting and instruction text before
calculating exact McNemar results (pooled: 51 improvements, 4 regressions,
p = 2.0e-11):

```bash
uv run python scripts/audit_cup_stacking.py paired \
  logs/rollout_act_cup_v4r_te_seed31.jsonl logs/rollout_cup_v8_aligned_te_seed31.jsonl \
  logs/rollout_act_cup_v4r_te_seed7.jsonl logs/rollout_cup_v8_aligned_te_seed7.jsonl \
  logs/rollout_act_cup_v4r_te_seed2026.jsonl logs/rollout_cup_v8_aligned_te_seed2026.jsonl
```

v8 against v9 (held-out seeds 2027–2029: 26 improvements, 0 regressions,
p = 3.0e-8; all seven seeds: 44 and 0, p = 1.1e-13):

```bash
for s in 2027 2028 2029; do uv run python scripts/audit_cup_stacking.py paired \
  logs/rollout_cup_v8_te_seed$s.jsonl logs/rollout_cup_v9_te_seed$s.jsonl; done
uv run python scripts/plot_distance.py report_figs/success_by_distance.png
```

To reproduce the combined marginal coverage check for the v8 seed-7 run:

```bash
uv run python scripts/store.py compare --store stores/cup_v8 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl \
  --rollout-log logs/rollout_cup_v8_aligned_te_seed7.jsonl --no-save --no-figures
```

The failure-analysis figure (outcomes, grasp and release offsets) comes from
the seed-2026 trace reruns:

```bash
uv run python scripts/plot_diag.py report_figs/diag_seed2026.png \
  v4=logs/rollout_act_cup_v4r_te_trace_seed2026.log v8=logs/rollout_cup_v8_te_trace_seed2026.log
uv run python scripts/plot_loss.py report_figs/loss_act_eval.png "ACT training loss of the evaluated checkpoints" \
  v1=logs/train_act_cup_v1r_loss.txt v2b=logs/train_act_cup_v2br_loss.txt v4=logs/train_act_cup_v4r_loss.txt \
  v8=logs/train_act_cup_v8_loss.txt v9=logs/train_act_cup_v9_loss.txt
uv run python scripts/plot_success.py report_figs/success_progression.png
uv run python scripts/plot_frames.py report_figs/rollout_seed2029_ep4.png \
  "Seed 2029 (held out), episode 4: cups 35.9 cm apart" \
  v8=outputs/frames/cup_v8_te_frames_seed2029/ep004_failed.npy \
  "v9 (final)=outputs/frames/cup_v9_te_frames_seed2029/ep004_succeeded.npy"
```

The [preliminary v4 pose trace](logs/cup_v4_seed2026_gripper_trace.txt) (earlier
starter, 30 trials) motivated the v8 corrective data.

### Submission package

Course specification Section 7 calls for `<group-id>_cp.zip` containing
`report.pdf` at the ZIP root, plus `video.mp4` if the institution requires
one. Deadlines, submission platform and the video requirement follow the
institution's announcements.

## License

MIT — see [LICENSE](LICENSE).
