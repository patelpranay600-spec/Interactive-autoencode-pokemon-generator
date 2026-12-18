# Pokemon VAE & Latent Flow (DiT)

Two-stage latent generative pipeline for Pokémon images built with PyTorch: a Variational Autoencoder (`vae.py`) for image compression/reconstruction and a Diffusion Transformer (`dit.py`) trained with flow matching over cached latents and CLIP tokens.

## Results

### VAE Reconstruction (`samples_vae/epoch_120.png`)
Top row shows input images and bottom row shows reconstructions at epoch 120:

![VAE Reconstruction at Epoch 120](samples_vae/epoch_120.png)

### Generated Samples (`generated_pokemon.png`)

![Generated Pokemon Samples](generated_pokemon.png)

## Project Structure

```text
latent_flow/
├── cache_dataset.py        # Caches dataset latents and CLIP tokens to cache/pokemon_cache.pt
├── train_flow.py           # Stage 2 DiT flow training script
├── sample.py               # Generates sample grids from trained checkpoints
├── generated_pokemon.png   # Sample output grid
├── samples_vae/
│   └── epoch_120.png       # VAE reconstruction preview (epoch_010.png .. epoch_120.png)
└── models/
    ├── vae.py              # VAE model definition
    ├── train_vae.py        # Stage 1 VAE training script
    └── dit.py              # Diffusion Transformer (DiT) model definition
```

> **Note:** Cached tensors (`cache/pokemon_cache.pt`) and model weights (`checkpoints/vae.pt`, `checkpoints/dit_ema.pt`) are excluded via `.gitignore`.

## Pipeline Usage

### 1. Stage 1: Train the VAE
```bash
python models/train_vae.py
```
Saves checkpoints to `checkpoints/vae.pt` and reconstruction previews every 10 epochs in `samples_vae/`.

### 2. Cache Latents and CLIP Tokens
```bash
python cache_dataset.py
```
Encodes the dataset and caches CLIP tokens into `cache/pokemon_cache.pt`.

### 3. Stage 2: Train the DiT Flow Model
```bash
python train_flow.py
```
Trains the Stage 2 DiT flow model (12,000 steps) and saves EMA weights to `checkpoints/dit_ema.pt`.

### 4. Generate Samples
```bash
python sample.py
```
Outputs generated samples to `generated_pokemon.png`.
