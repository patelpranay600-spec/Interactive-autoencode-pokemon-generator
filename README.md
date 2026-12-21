# Pokémon Latent Flow Generator (`v1.0-pokemon`)

A **from-scratch text-to-image generative model** combining a custom **Image VAE** and a modern **Diffusion Transformer (DiT-v2)** trained with **Rectified Flow Matching**—engineered specifically to train and run comfortably inside **8GB VRAM** on an **NVIDIA RTX 5060** using native `bfloat16` precision and offline latent/text caching.

![Streamlit App Demo](assets/streamlit_ui.jpg)

---

## Key Features

- **Two-stage decoupled architecture:** Separates image compression (Stage 1 VAE) from generative modeling (Stage 2 DiT) so the VAE, CLIP text encoder, and DiT never occupy VRAM simultaneously during training.
- **Modern DiT-v2 backbone:** Built with **2D Rotary Positional Embeddings (RoPE)**, **per-head QK-RMSNorm**, **SwiGLU** feed-forward layers, **adaLN-Zero** timestep conditioning, and **cross-attention** to frozen CLIP token embeddings.
- **Rectified Flow Matching + Heun Sampler:** Straight-line noise-to-data velocity regression with logit-normal timestep sampling, 10% Classifier-Free Guidance (CFG) dropout, Exponential Moving Average (EMA) weights, and a 2nd-order Heun ODE integrator.
- **8GB VRAM friendly:** Uses PyTorch `F.scaled_dot_product_attention` (SDPA), `bfloat16` autocast, offline `fp16` caching, and sequential model loading.
- **Interactive Streamlit UI:** Local prompt interface with adjustable variations, Heun steps, CFG scale, seed locking, and PNG downloads—running in under ~1.5 GB VRAM at inference time.

---

## Results

### Stage 2 DiT-v2 vs. Ground-Truth VAE Reconstructions (`v2_vs_gt.png`)

- **Top row:** Ground-truth Pokémon encoded and decoded by the frozen Stage 1 VAE (`128×128×3 → 16×16×4 → 128×128×3`).
- **Bottom row:** Images generated from pure Gaussian noise by DiT-v2 using the exact cached CLIP embeddings (25 Heun steps, `cfg_scale=2.5`, `seed=42`).

![DiT-v2 vs Ground Truth](assets/v2_vs_gt.png)

**Observations:**
- Sharp outlines, eyes, and shading that nearly match the VAE reconstruction ceiling.
- Horizontal-flip multi-modality: several generated samples naturally flip relative to the top row because both orientations share the same caption during training.

---

## Architecture Overview

```text
Stage 1: Image VAE (trained from scratch)
  Image (128×128×3) ─► Encoder (ResNet + Attn) ─► Latent z (16×16×4) ─► Decoder (ResNet + Attn) ─► Recon (128×128×3)
  Loss: L1 + LPIPS (AlexNet) + KL + delayed PatchGAN Hinge Loss

Freeze VAE & CLIP ─► Cache Latents & Text Tokens to Disk (fp16)

Stage 2: Text-to-Latent Flow Model (trained from scratch)
  Cached z ──► Per-channel norm (z - mean)/std ──► Linear interpolation x_t = (1 - t)z + tε
  Caption  ──► 10% CFG dropout ──► Frozen CLIP-ViT-L/14 (77×768) ──► Cross-Attention
  (x_t, t, text_tokens) ──► DiT-v2 (adaLN-Zero, 2D RoPE, QK-Norm, SwiGLU) ──► Predicted Velocity v_θ
  Loss: MSE(v_θ, ε - z)
```

### Component Breakdown

| Stage | Module | Configuration | Precision / Notes |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `ImageVAE` | `base_ch=64`, `z_ch=4`, 3 down/up blocks (`128→64→32→16`), self-attention at `16×16` bottleneck | `bfloat16`, 120 epochs, `batch_size=16`, `lr=1e-4` |
| **Stage 1** | `PatchDiscriminator` | Lightweight 4-layer PatchGAN (`base_ch=64`) | Enabled after step 1,500 (`gan_weight=0.1`) |
| **Stage 1** | Perceptual Loss | `lpips.LPIPS(net="alex")` | Weight `0.5`, KL weight `1e-6` |
| **Cache** | Text Encoder | Frozen `openai/clip-vit-large-patch14` (`77×768`) | Saved in `fp16` with original + horizontal flip augmentation |
| **Stage 2** | `LatentFlowDiT` (v2) | `patch_size=1` (256 tokens), `dim=384`, `depth=8`, `heads=6`, 2D RoPE, QK-RMSNorm, SwiGLU | `bfloat16`, 20,000 steps, `batch_size=64`, warmup + cosine LR (`3e-4 → 1e-5`), EMA `0.995` |
| **Sampler** | Heun ODE | 2nd-order predict-corrector (`t: 1 → 0`) | 25 steps default, CFG scale `2.0–3.0` recommended |

### Flow Matching Objective

Given a per-channel normalized latent $z$ ($t = 0$) and Gaussian noise $\varepsilon \sim \mathcal{N}(0, I)$ ($t = 1$):

$$x_t = (1 - t)z + t\varepsilon, \qquad \mathcal{L} = \mathbb{E}\left[\left\Vert{}v_\theta(x_t, t, c) - (\varepsilon - z)\right\Vert{}_2^2\right]$$

Timesteps $t \in (0, 1)$ are sampled from a **logit-normal** distribution to focus model capacity on intermediate noise levels.

### v1 → v2 Upgrade Summary

Upgrading from the initial baseline DiT to DiT-v2 resolved soft edges and improved stability without retraining the VAE:
- **`patch_size=2` → `patch_size=1`** (64 → 256 latent tokens for finer spatial control)
- **Absolute positional embedding → 2D RoPE**
- **Standard attention → Per-head QK-RMSNorm** (self-attention & cross-attention)
- **Standard GELU MLP → SwiGLU**
- **Global `1/std` scaling → Per-channel `(z - mean) / std` normalization**
- **Constant LR → Linear warmup + cosine annealing**
- **Euler sampler → 2nd-order Heun ODE sampler**

---

## Project Structure

```text
latent_flow/
├── assets/
│   ├── v2_vs_gt.png          # Ground-truth vs DiT-v2 comparison grid
│   └── streamlit_ui.jpg      # Streamlit web UI screenshot
├── checkpoints/              # Download from GitHub Releases (gitignored)
│   ├── vae.pt
│   └── dit_v2_ema.pt
├── models/
│   ├── __init__.py
│   ├── vae.py                # Stage 1: ResNet+Attn VAE & PatchGAN
│   └── dit.py                # Stage 2: DiT-v2 (2D RoPE, QK-Norm, SwiGLU)
├── train_vae.py              # Stage 1 VAE training script
├── cache_dataset.py          # Offline VAE latent + CLIP token caching
├── train_flow.py             # Stage 2 Rectified Flow training loop
├── sample.py                 # Standalone Heun sampler / verification script
├── app.py                    # Streamlit prompt-to-image UI
├── requirements.txt
└── README.md
```

---

## Quickstart (Inference)

### 1. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd latent_flow
pip install -r requirements.txt
```

### 2. Download Pretrained Checkpoints

Download `pokemon_v1_checkpoints.zip` (or `vae.pt` and `dit_v2_ema.pt` individually) from the **`v1.0-pokemon` GitHub Release** and place both files inside `checkpoints/`:

```text
checkpoints/vae.pt
checkpoints/dit_v2_ema.pt
```

### 3. Launch the Streamlit UI

```bash
streamlit run app.py
```

Open the local URL shown in your terminal. Enter a descriptive prompt (or pick a preset), adjust **Variations**, **Heun Steps**, **CFG Scale**, and **Seed** in the sidebar, and click **Generate**.

---

## Reproducing Training from Scratch

1. **Stage 1 — Train the Image VAE** (~10–15 min on RTX 5060):
   ```bash
   python train_vae.py
   ```
   Reconstruction grids are saved every 10 epochs to `samples_vae/` and weights to `checkpoints/vae.pt`. Transparent Pokémon PNGs are automatically composited onto a white background before resizing to `128×128`.

2. **Offline Caching — Encode Latents & CLIP Embeddings**:
   ```bash
   python cache_dataset.py
   ```
   Sequentially runs the frozen VAE and frozen `openai/clip-vit-large-patch14` (doubling the dataset with horizontal flips) and saves everything to `cache/pokemon_cache.pt` (~200 MB).

3. **Stage 2 — Train DiT-v2 Flow Model**:
   ```bash
   python train_flow.py
   ```
   Computes per-channel mean/std on load, trains with cosine LR decay and EMA (`0.995`), and saves `checkpoints/dit_v2_ema.pt`.

4. **Verify Sampling**:
   ```bash
   python sample.py
   ```

---

## Dataset & Known Limitations

- **Dataset:** [`diffusers/pokemon-gpt4-captions`](https://huggingface.co/datasets/diffusers/pokemon-gpt4-captions) (833 unique images with detailed GPT-4 captions, expanded to ~1,666 samples via horizontal flips).
- **Prompt style sensitivity:** Because the training set uses verbose, multi-clause GPT-4 descriptions, short 5–7 word prompts fall out of distribution and produce degraded blobs. Write descriptive prompts (body shape, colors, features, expression) and keep `cfg_scale` around `2.0–3.0` for the cleanest outputs.
- **Scale limit:** ~833 unique Pokémon is ideal for validating a generative architecture end-to-end, but too small for true open-ended compositional generalization.

---

## Roadmap

- [x] `v1.0-pokemon`: From-scratch VAE + DiT-v2 + Rectified Flow + Streamlit UI (frozen milestone)
- [ ] `v2-scale-dataset`: Sharded disk caching + streaming DataLoader for **30k–50k image datasets** on 8GB VRAM
- [ ] Larger text-conditioned model scaling (general-purpose portraits / anime / scenes)

---

## License

Code is provided for educational and research purposes. Pokémon imagery belongs to its respective copyright holders; dataset hosted via Hugging Face (`diffusers/pokemon-gpt4-captions`).
