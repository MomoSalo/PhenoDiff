# PhenoDiff

Phenotype-Conditioned Molecular Generation with Diffusion and Flow Matching.

## Overview

PhenoDiff is a research project investigating deep generative
models for de novo molecular design, with the ultimate objective
of generating drug-like molecules conditioned on transcriptomic
perturbation signatures.

## Implemented Methods

- Molecular preprocessing using RDKit and SELFIES
- GRU-based Variational Autoencoder (VAE)
- Latent space exploration and molecular interpolation
- Gaussian and empirical posterior sampling
- Latent Denoising Diffusion Probabilistic Model (DDPM)
- Residual noise prediction for improved latent diffusion

## Preliminary Results

Models trained on 100,000 molecules from the MOSES dataset.

VAE exact molecular reconstruction accuracy: 84.55%.

| Method | Validity | Novelty | Mean QED |
|---|---:|---:|---:|
| Standard Gaussian | 100% | 100% | 0.6137 |
| Fitted Gaussian | 100% | 100% | 0.6116 |
| Empirical posterior | 100% | 61.36% | 0.7497 |
| DDPM V1 | 100% | 100% | 0.6167 |
| DDPM V2 | 99.95% | 100% | 0.6305 |
| MOSES reference | - | - | 0.8036 |

Novelty is measured relative to the training subset.
Results are preliminary and based on a single evaluation seed.

## Roadmap

- [x] Molecular data acquisition and preprocessing
- [x] Molecular VAE
- [x] Latent space evaluation
- [x] Latent DDPM
- [x] Residual noise prediction
- [ ] Flow matching
- [ ] LINCS L1000 transcriptomic data integration
- [ ] Phenotype-conditioned molecular generation
- [ ] Biological and chemical evaluation

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies.

## Usage

```bash
python -m scripts.download_data
python -m scripts.prepare_data
python -m scripts.train_vae
python -m scripts.evaluate_vae
python -m scripts.extract_latents
python -m scripts.train_diffusion
python -m scripts.evaluate_diffusion
```

## Technologies

Python, PyTorch, RDKit, SELFIES, NumPy, Pandas,
Scikit-learn, SciPy and Matplotlib.

## Status

Ongoing personal research project.
