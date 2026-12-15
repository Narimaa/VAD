# Video Anomaly Detection with an Adversarially Trained Dual-Decoder Autoencoder on Frozen Feature Windows

Adversarially trained dual-decoder autoencoder on frozen ResNet-18 appearance and motion features, for UCSD Ped2 and CUHK Avenue.

It includes two training regimes (`adversarial`, `plain`), a feature ablation (`appearance`, `motion`, `fused`) and three baselines (`single_ae`, `pca_recon`, `knn`).

## Structure

```
vad/
├── README.md
├── requirements.txt
├── .gitignore
├── run.py                      # entry point
└── vad/
    ├── __init__.py
    ├── config.py               # Config (dataclass) + CLI arguments
    ├── utils.py                # set_seed, sync, natural_sort_key, count_params
    ├── experiment.py           # Experiment: orchestrates the whole protocol
    ├── data/
    │   ├── base.py             # VideoDataset (abstract interface)
    │   ├── ucsd_ped2.py        # UCSDPed2
    │   └── avenue.py           # CUHKAvenue
    ├── features/
    │   ├── optical_flow.py     # compute_flow_hsv
    │   ├── extractor.py        # FeatureExtractor 
    │   └── pipeline.py         # FeaturePipeline, make_windows, WindowData
    ├── models/
    │   └── autoencoders.py     # Encoder, Decoder, DualDecoderAE, SingleAE
    ├── training/
    │   ├── schedule.py         # get_lr (warm-up + cosine decay)
    │   └── trainers.py         # DualAETrainer, SingleAETrainer
    ├── scoring/
    │   ├── errors.py           # AE, PCA and kNN errors
    │   └── aggregation.py      # windows → frames
    ├── evaluation/
    │   └── metrics.py          # evaluate, finalize, AUC/PR-AUC/EER
    ├── benchmark/
    │   └── speed.py            # measure_speed
    ├── methods/
    │   ├── base.py             # Method (abstract interface)
    │   ├── dual_ae.py          # DualAEMethod (adversarial / plain)
    │   ├── single_ae.py        # SingleAEMethod
    │   ├── pca_recon.py        # PCAReconMethod
    │   └── knn.py              # KNNMethod
    └── reporting/
        ├── summary.py          # console tables
        ├── plots.py            # loss_curves.pdf, roc_auc.pdf
        └── export.py           # metrics.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Data layout

```
Datasets/UCSDped2/{Train,Test}/TrainXXX|TestXXX/*.tif
Datasets/UCSDped2/Test/TestXXX_gt/*.bmp

Datasets/Avenue/{training_vol,testing_vol}/volXX.mat
Datasets/Avenue/testing_label_mask/{i}_label.mat
```

## Usage

```bash
python run.py --dataset ped2   --root Datasets/UCSDped2
python run.py --dataset avenue --root Datasets/Avenue

```


- Fcluded, and flow is timed on random-noise frames.
