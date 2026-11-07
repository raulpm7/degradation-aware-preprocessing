# Degradation-Aware Preprocessing for Robust CNN Image Classification

CNNs trained on clean images lose accuracy when test images are corrupted by noise, blur, low resolution, or compression. This project investigates whether classical image processing techniques applied before inference can recover that lost accuracy, and whether the best technique for each image can be selected automatically.

## Team
- Raúl Palomo Mazo
- Mark Girgis
- Jordan Cruz

## Data

* Model: ResNet-20 pretrained on CIFAR-10 ([chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models)), used as-is with no retraining
* Evaluation: CIFAR-10-C, five severity levels
  * Core: Gaussian noise, impulse noise, defocus blur, motion blur, JPEG compression, pixelate
  * Optional: brightness, contrast

Datasets are not stored in this repo (see `.gitignore`).

## Repository structure

* `src/data.py`: loading clean CIFAR-10 and CIFAR-10-C
* `src/models.py`: pretrained CNN loading and evaluation
* `src/corruptions.py`: generating corrupted images
* `src/preprocess/`: classical restoration methods, one file per degradation type
  * `noise.py`, `blur.py`, `blocks.py` (JPEG and pixelate), `intensity.py`
* `src/features/`: image-quality features for degradation detection, same files as `preprocess/`
* `notebooks/`: exploration notebooks, one per person to avoid merge conflicts

## Function format

Each degradation has one function in `preprocess/` and one in `features/`, named after the CIFAR-10-C corruption (e.g. `gaussian_noise`):

* `preprocess`: takes and returns images as `(N, 32, 32, 3)` uint8
* `features`: takes images as `(N, 32, 32, 3)` uint8 and returns one score per image, `(N,)` float