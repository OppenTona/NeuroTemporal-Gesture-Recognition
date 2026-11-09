# CMP9783 Assessment 1: DVS Gesture teaching dataset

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

`starter_notebook.ipynb` provides the protected data-loading workflow, inspection prompts, the required conventional CNN baseline and evaluation scaffolding. Cells labelled `ASSESSED WORK` require your own implementation, choices or interpretation. The notebook deliberately does not provide a completed hybrid spiking solution, final results or conclusions.

## Citation and licence

The teaching package is derived from the IBM DVS Gesture dataset:

A. Amir et al. (2017), “A Low Power, Fully Event-Based Gesture Recognition System,” IEEE Conference on Computer Vision and Pattern Recognition, pp. 7388-7397. DOI: 10.1109/CVPR.2017.781.

The source dataset is released under the Creative Commons Attribution 4.0 International licence. The original licence text is included as `LICENSE_IBM_DVS_GESTURE.txt`. Cite the dataset paper in assessed work. Results from this teaching representation are not directly comparable with published results using different partitions, segmentation, temporal windows or spatial resolution.

## Package identity

`package_manifest.json` records the release version, source archive checksum, sample count, partition sizes and checksums of the manifest and scaling definition.
