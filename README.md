# Degradation-Aware Preprocessing for Robust CNN Image Classification

CNNs trained on clean images lose accuracy when test images are corrupted by noise, blur, low resolution, or compression. This project investigates whether classical image processing techniques applied before inference can recover that lost accuracy, and whether the best technique for each image can be selected automatically.

The final pipeline does it in three steps, without retraining the CNN:

1. **Detect**: six hand-crafted image-quality features, one per corruption (`src/features/`).
2. **Classify**: a random forest maps the features to a label: one of the six corruptions or `clean` (`src/classifier.py`).
3. **Restore**: the classical filter for that corruption is applied (`src/preprocess/`, dispatched by `src/pipeline.py`); `clean` images pass through untouched. The restored image then goes to the CNN.

See `notebooks/demo.ipynb` for a step-by-step walkthrough on example images (runs in a few seconds).

## Team
- Raúl Palomo Mazo
- Mark Girgis
- Jordan Cruz

## Data and model

* Model: ResNet-20 pretrained on CIFAR-10 ([chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models)), loaded from torch hub and used as-is with no retraining
* Clean data: CIFAR-10 test set, downloaded automatically to `data/` by `src/data.py`
* Corrupted data: [CIFAR-10-C](https://zenodo.org/records/2535967), five severity levels, extracted to `data/CIFAR-10-C/` (`<corruption>.npy` + `labels.npy`; rows `(severity - 1) * 10000 + i` are test image `i`)
* Corruptions: Gaussian noise, impulse noise, defocus blur, motion blur, JPEG compression, pixelate

Datasets and the trained classifier (`saved_models/`) are not stored in this repo (see `.gitignore`).

## Pipeline

| Corruption | Detection feature (`src/features/`) | Filter (`src/preprocess/`) |
|---|---|---|
| `impulse_noise` | fraction of isolated 0/255 values (`noise.py`) | adaptive median filter, window up to 7×7 (`noise.py`) |
| `gaussian_noise` | noise std estimated in the flattest 4×4 blocks (`noise.py`) | adaptive local noise reduction using that estimated std (`noise.py`) |
| `defocus_blur` | variance of the Laplacian (`blur.py`) | Laplacian sharpening if very blurred, unsharp masking otherwise (`blur.py`) |
| `motion_blur` | horizontal vs. vertical gradient energy imbalance (`blur.py`) | unsharp masking (`blur.py`) |
| `jpeg_compression` | fraction of ~zero high-frequency 8×8 DCT coefficients (`blocks.py`) | bilateral filter (`blocks.py`) |
| `pixelate` | fraction of almost identical neighboring pixels (`blocks.py`) | Gaussian smoothing or down/up-sampling, depending on the pixelation score (`blocks.py`) |

The random forest is trained on photos 0–4999 of the CIFAR-10 test set and evaluated on photos 5000–9999 (split by photo, so no photo appears in both sets).

## Results

Pipeline evaluation on 1000 test photos (`results/pipeline_test.csv`, plots in `results/pipeline_*.png`). *Baseline*: no preprocessing; *oracle*: filter chosen with the true corruption label; *adaptive*: filter chosen by the random forest.

| | Baseline | Oracle | Adaptive |
|---|---|---|---|
| Clean images | 93.0 % | 93.0 % | 92.4 % |
| Mean over all corruptions and severities | 64.7 % | 78.8 % | 78.6 % |

Severity 5:

| Corruption | Baseline | Adaptive |
|---|---|---|
| Impulse noise | 21.5 % | 88.9 % |
| Gaussian noise | 21.4 % | 44.5 % |
| Defocus blur | 49.4 % | 85.3 % |
| Motion blur | 56.6 % | 66.5 % |
| JPEG compression | 66.3 % | 70.6 % |
| Pixelate | 36.0 % | 64.7 % |

## Repository structure

* `src/`: all code (run every script from the repo root, e.g. `python src/eval_pipeline.py`)
  * Core
    * `data.py`: clean CIFAR-10 test set
    * `models.py`: pretrained ResNet-20
    * `evaluate.py`: shared accuracy function and CIFAR-10 normalization
    * `classifier.py`: feature table, random forest training and `predict`
    * `pipeline.py`: `METHODS` (label → filter) and `preprocess_images`
  * `features/`: detection features, one file per degradation family (`noise.py`, `blur.py`, `blocks.py`)
  * `preprocess/`: restoration filters, same files as `features/`
  * Evaluation scripts
    * `baseline.py` → `results/baseline.csv`: CNN accuracy with no preprocessing
    * `eval_noise.py` → `results/noise.csv`: noise filters
    * `eval_blur.py` → `results/blur.csv`: blur filters
    * `test_blur.py`: prints accuracy of the final blur filters vs. baseline
    * `eval_blocks.py` → `results/blocks.csv`: JPEG and pixelate filters
    * `eval_pipeline.py` → `results/pipeline.csv` (`results/pipeline_test.csv` when given a number of photos): full pipeline, baseline vs. oracle vs. adaptive
  * Plots
    * `plot_blur.py` → `results/<blur>_accuracy.png`
    * `plot_pipeline.py` → `results/pipeline_*.png` (reads `results/pipeline_test.csv`)
  * `export_dataset.py` → `transformed_dataset/`: preprocessed images saved as `.npz`
* `notebooks/`: demo and exploration notebooks (see `notebooks/README.md`)
* `results/`: CSV results and figures
* `saved_models/`: trained random forest (`classifier.joblib`, created by `src/classifier.py`)

## How to run

```bash
pip install -r requirements.txt

python src/classifier.py          # build features, train the random forest -> saved_models/classifier.joblib
python src/eval_pipeline.py 1000  # evaluate the pipeline on the first 1000 test photos -> results/pipeline_test.csv
python src/plot_pipeline.py       # figures -> results/pipeline_*.png
```

`python src/eval_pipeline.py` without a number evaluates all 5000 test photos and writes `results/pipeline.csv`.
Then open `notebooks/demo.ipynb` for the end-to-end demo.

## Function format

Each degradation has one function in `preprocess/` and one in `features/`, named after the CIFAR-10-C corruption (e.g. `gaussian_noise`):

* `preprocess`: takes and returns images as `(N, 32, 32, 3)` uint8
* `features`: takes images as `(N, 32, 32, 3)` uint8 and returns one score per image, `(N,)` float
