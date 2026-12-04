# Notebooks

Run them from this folder; each one moves to the repo root and imports the code in `src/`.

* `demo.ipynb`: end-to-end demo of the pipeline on one image per corruption family plus a clean image (features → random forest → filter → CNN). Runs in a few seconds.
* `classifier.ipynb`: exploration and model selection for the degradation classifier (final model in `src/classifier.py`).
* `noise.ipynb`: development of the noise detection features and filters.

`noise_gaussian.ipynb` and `noise_impulse.ipynb` are local drafts and are ignored by git.
