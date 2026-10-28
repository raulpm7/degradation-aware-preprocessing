# Degradation-Aware Preprocessing for Robust CNN Image Classification

CNNs trained on clean images lose accuracy when test images are corrupted by noise, blur, low resolution, or compression. This project investigates whether classical image processing techniques applied before inference can recover that lost accuracy, and whether the best technique for each image can be selected automatically.

## Team
- Raúl Palomo Mazo
- Mark Girgis
- Jordan Cruz

## Data
- Training: CIFAR-10
- Evaluation: CIFAR-10-C (Gaussian noise, defocus blur, JPEG compression, pixelation; five severity levels)

Datasets are not stored in this repo (see `.gitignore`).

## Repository structure
- `src/models.py`: CNN architecture and training
- `src/corruptions.py`: generating corrupted images
- `src/preprocessing.py`: classical restoration methods (filtering, Wiener deconvolution, interpolation, sharpening)
- `src/features.py`: image-quality features for degradation detection
- `notebooks/`: Colab notebooks that run the experiments
