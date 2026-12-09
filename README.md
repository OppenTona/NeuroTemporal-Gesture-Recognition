# CMP9783 Assessment 1: DVS Gesture teaching dataset

## What is in this repository

| Path | What it is |
|---|---|
| `31010038_CMP9783_A1.ipynb` | **Main notebook.** Data loading, conventional CNN baseline, hybrid CNN–SNN, training, early-decision, occlusion and ablation experiments, figures and final results. Start here. |
| `Report_5.pdf` | **Written report** for Assessment 1 (Task 1 theory, Task 2 CNN vs hybrid SNN). |
| `prepared_dvs_gesture/` | Prepared tensors, one `.npz` per recording: `train/` 924, `validation/` 252, `test/` 288 (1 464 in total). |
| `dvs_gesture_split.csv` | Authoritative manifest: participant, partition, label, duration, tensor path and SHA-256 checksum for every sample. |
| `scaling.json` | Per-polarity scaling parameters used to normalise the tensors. |
| `package_manifest.json` | Release identity: version, sample counts, partition sizes, checksums of the manifest and scaling file. |
| `verify_dataset.py` | Checks the tensors against the manifest and checksums before any experiment. |
| `requirements.txt` | Python dependencies (PyTorch, snnTorch, scikit-learn, JupyterLab, …). |
| `DATASET_CARD.md` | Dataset card: purpose, source, representation, protected split, appropriate uses, limitations and integrity. |
| `runs/checkpoints/` | Trained weights: CNN and hybrid models for seeds 2026, 3751, 9783, two ablations (`ablation_adaptation`, `ablation_persistence`). |
| `runs/checkpoints/search/` | Weights from the validation-only hyperparameter search (CNN learning rate × dropout, hybrid variants). |
| `runs/logs/` | Per-run training history (`*_history.csv`) and run record (`*_record.json`), aggregated `results.json`, `memory_timeline.json` and `train_log.txt`. |
| `runs/figures/` | Figures used in the report: data inspection, macro-F1 over time, early decisions, occlusion, confusion matrices, mechanism. |
| `LICENSE` | MIT licence for the code in this repository. |
| `LICENSE_IBM_DVS_GESTURE.txt` | CC BY 4.0 licence of the source IBM DVS Gesture dataset. |

To reproduce: install `requirements.txt`, run `verify_dataset.py` (see *First use* below), then run `31010038_CMP9783_A1.ipynb` top to bottom. The saved checkpoints and logs in `runs/` are reused by the notebook when present, so training is skipped for runs that already exist.

---

This release contains the fixed teaching data and starter materials for Assessment Item 1. Use this copy for all reported experiments. Do not replace the participant split, reconstruct the tensors from another download, or use the held-out test partition during model development.

## First use

1. Extract the complete archive without changing the folder structure.
2. Open a terminal in this directory.
3. Create and activate a clean Python environment if possible.
4. Install the supplied dependencies:

   `python -m pip install -r requirements.txt`

5. Verify the release before opening the notebook:

   `python verify_dataset.py --data-dir prepared_dvs_gesture --manifest dvs_gesture_split.csv`

Stop and contact the module co-ordinator if any verification check fails. Do not edit the manifest or replace a failed file.

## Fixed experimental partitions

- Training: participants 01-18
- Validation: participants 19-23
- Held-out test: participants 24-29

Every recording from a participant remains in one partition. The test set is reserved for the final locked evaluation. Hyperparameters, early stopping, confidence thresholds and architectural decisions must use training and validation data only.

## Tensor representation

Each `.npz` file contains:

- `tensor`: float32 array with shape `40 x 2 x 64 x 64`
- `target`: integer class index from 0 to 10
- `participant_id`: integer participant identifier
- `sample_id`: unique string matching the manifest

The 40 frames are consecutive 50 ms bins, giving a maximum observation period of 2 seconds. Channel 0 and channel 1 contain the two event polarities. Original 128 x 128 coordinates were reduced to 64 x 64 by pooling each 2 x 2 sensor neighbourhood. Samples shorter than 2 seconds are zero-padded and events after 2 seconds are excluded.

Counts were transformed with `log(1 + count)`. Each polarity was then clipped and divided by a scaling value fitted only on the non-zero training-partition counts. The precise parameters are recorded in `scaling.json`. This procedure preserves zeros and gives a range from 0 to 1. The same transformation is already applied to training, validation and test tensors.

## Manifest

`dvs_gesture_split.csv` is the authoritative index. It records participant, partition, target, source annotation, duration, observed activity, padding status, tensor path and SHA-256 checksum. Preserve it unchanged.

## Starter notebook

The original `starter_notebook.ipynb` (not included here; its workflow is built into `31010038_CMP9783_A1.ipynb`) provided the protected data-loading workflow, inspection prompts, the required conventional CNN baseline and evaluation scaffolding. Cells labelled `ASSESSED WORK` required the student's own implementation, choices or interpretation; the starter deliberately did not provide a hybrid spiking solution, results or conclusions.

## Citation and licence

The teaching package is derived from the IBM DVS Gesture dataset:

A. Amir et al. (2017), “A Low Power, Fully Event-Based Gesture Recognition System,” IEEE Conference on Computer Vision and Pattern Recognition, pp. 7388-7397. DOI: 10.1109/CVPR.2017.781.

The source dataset is released under the Creative Commons Attribution 4.0 International licence. The original licence text is included as `LICENSE_IBM_DVS_GESTURE.txt`. Cite the dataset paper in assessed work. Results from this teaching representation are not directly comparable with published results using different partitions, segmentation, temporal windows or spatial resolution.

## Package identity

`package_manifest.json` records the release version, source archive checksum, sample count, partition sizes and checksums of the manifest and scaling definition.
