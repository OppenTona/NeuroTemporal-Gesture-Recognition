# Dataset card: CMP9783 DVS Gesture teaching release

## Purpose

This package supports a controlled postgraduate comparison between a conventional CNN and a hybrid CNN-spiking temporal classifier. It is designed for teaching experimental method, temporal decision analysis, robustness testing and mechanism ablation. It is not a benchmark release and should not be used to claim state-of-the-art performance.

## Source

The source is the IBM DVS Gesture dataset introduced by Amir et al. (CVPR 2017). It contains 11 hand and arm gesture categories recorded from 29 people with a DVS128 event camera under three illumination settings. The official archive checksum used to create this release is recorded in `package_manifest.json`.

## Unit of observation

One sample is one annotated gesture interval. The source annotation supplies the class and start and end timestamps. The first 2 seconds of each annotation are retained. Shorter intervals are padded with empty temporal bins. The package contains all 1,464 annotated gesture intervals present in the official archive. There are 11 gesture classes, with one class repeated within each source trial as specified by the official annotation files.

## Representation

- temporal bins: 40
- bin width: 50 ms
- polarity channels: 2
- spatial resolution: 64 x 64
- dtype: float32
- range: 0 to 1

Sensor coordinates are mapped from 128 x 128 to 64 x 64 by integer 2 x 2 spatial pooling. Events are counted independently by temporal bin, polarity and output pixel. Counts receive a `log1p` transform. Per-polarity clipping and scaling parameters are fitted using training participants only and then frozen. See `scaling.json` for the exact values.

## Protected participant split

- train: participants 01-18
- validation: participants 19-23
- test: participants 24-29

The split prevents the same participant from appearing in model development and final testing. It does not remove all dependence among samples from the same recording, so sample-level random splitting is prohibited.

## Appropriate uses

- fixed-split gesture classification
- full-window and observation-time evaluation
- early-decision analysis
- controlled temporal occlusion
- comparison of computational activity proxies
- mechanism-level ablation of a hybrid temporal model

## Limitations

The participant cohort is small and was collected in controlled settings. Gesture intervals are annotated, so the task does not evaluate continuous gesture detection or onset discovery. The 2-second truncation can omit later information from longer gestures. Spatial pooling and fixed-width binning discard some native event precision. Software runtime and spike counts are not direct energy measurements. Class, participant and recording metadata may support unintended shortcut learning, so models should receive only the tensor and target during training.

## Integrity

Every tensor has a SHA-256 checksum in `dvs_gesture_split.csv`. Run the supplied verification command before use. The verifier checks file presence, checksum, shape, dtype, value range, embedded metadata, class coverage and participant ownership.
