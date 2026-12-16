# Farmland detection in satellite imagery

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-ff6f00) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-f7931e) ![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-da5b0b) ![License](https://img.shields.io/badge/License-MIT-green)

![Farmland detection](images/banner.svg)

Binary image classification: does a 64×64 satellite tile show **agricultural** or **non-agricultural** land?

The project compares the same CNN in **Keras** and **PyTorch**, then adds a small **Vision Transformer** on top of the CNN features to see whether global attention improves the result.

## What's inside

| Notebook | Content |
|---|---|
| [01_data_exploration](notebooks/01_data_exploration.ipynb) | Class balance, sample tiles, stratified train/validation/test split |
| [02_cnn_keras_vs_pytorch](notebooks/02_cnn_keras_vs_pytorch.ipynb) | One CNN architecture, two frameworks, evaluated on the same test set |
| [03_cnn_vit_hybrid](notebooks/03_cnn_vit_hybrid.ipynb) | Transformer encoder on a frozen CNN backbone |

Shared code lives in [`src/`](src).

## Results

Scores on the held-out test set of 900 tiles (6,000 images in total, 50% agricultural; 70/15/15 split, seed 42).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| CNN (Keras) | 0.9889 | 0.9825 | 0.9956 | 0.9890 | 0.9995 |
| CNN (PyTorch) | 0.9944 | 0.9933 | 0.9956 | 0.9945 | 0.9997 |
| CNN + ViT hybrid (PyTorch) | 0.9944 | 0.9933 | 0.9956 | 0.9945 | 0.9998 |

**The transformer did not improve the classifications.** The hybrid scores the same as the CNN it is built on; only ROC-AUC differs, by 0.0001. The CNN already gets all but a handful of test tiles right, so this dataset leaves little room for global attention to help.

The gap between Keras and PyTorch comes from a few test images and a single run each, so it is not evidence that one framework is better.

**Keras CNN**

![Confusion matrix and ROC curve of the Keras CNN](images/keras_cnn.png)

**PyTorch CNN**

![Confusion matrix and ROC curve of the PyTorch CNN](images/pytorch_cnn.png)

**CNN + ViT hybrid**

![Confusion matrix and ROC curve of the hybrid model](images/cnn_vit_hybrid.png)

## Architecture

![Model architecture](images/architecture.svg)

## Design choices

- **One held-out test set** for every model, never used for training or model selection.
- **Augmentation on training data only** (flips and small rotations).
- **16 tokens for the transformer:** the CNN downsamples four times, giving a 4×4 feature map. Downsampling further would leave a single token and nothing to attend to.
- **Identical preprocessing** in both frameworks: pixels scaled to [0, 1].

## Getting started

Tested with Python 3.13 on a CPU.

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

The dataset is not included. Place it like this, then run the notebooks in order:

```
data/images_dataSAT/
├── class_0_non_agri/
└── class_1_agri/
```

## Background

This project grew out of the capstone of IBM's *AI Capstone Project with Deep Learning* course on Coursera, which also provides the dataset. The code here is a separate, reworked version; course notebooks and solutions are not included.

## License

My code is released under the MIT license, see [LICENSE](LICENSE). The license does not cover the dataset, which comes from the IBM course.
