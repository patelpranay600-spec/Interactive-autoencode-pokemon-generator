import os
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
from datasets import load_dataset
from transformers import CLIPTokenizer, CLIPTextModel
from tqdm import tqdm

from models.vae import ImageVAE
from models.train_vae import to_white_bg_rgb, DATASET_ID

CLIP_ID = "openai/clip-vit-large-patch14"
BATCH_SIZE = 32

@torch.no_grad()
def main():
    device = torch.device("cuda")
    os.makedirs("cache", exist_ok=True)

    hf_ds = load_dataset(DATASET_ID, split="train")
    text_col = "text" if "text" in hf_ds.column_names else [c for c in hf_ds.column_names if c != "image"][0]

    tf = transforms.Compose([
        transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    # Prepare images (original + horizontal flip) and matching captions
    images, captions = [], []
    for row in tqdm(hf_ds, desc="Preparing dataset"):
        img = tf(to_white_bg_rgb(row["image"]))
        cap = str(row[text_col])
        images.append(img)
        captions.append(cap)
        images.append(TF.hflip(img))
        captions.append(cap)

    images_tensor = torch.stack(images)  # (N, 3, 128, 128)

    # --- Pass 1: Encode Latents with Frozen VAE ---
    vae = ImageVAE(base_ch=64, z_ch=4).to(device).eval()
    vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=device, weights_only=True))

    latents = []
    for i in tqdm(range(0, len(images_tensor), BATCH_SIZE), desc="Caching VAE latents"):
        batch = images_tensor[i : i + BATCH_SIZE].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, _ = vae.encode(batch)
        latents.append(mu.half().cpu())

    latents = torch.cat(latents, dim=0)
    latent_std = latents.float().std().item()
    print(f"Cached {latents.shape[0]} latents | std = {latent_std:.4f}")

    del vae
    torch.cuda.empty_cache()

    # --- Pass 2: Encode Captions with Frozen CLIP ---
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    text_enc = CLIPTextModel.from_pretrained(CLIP_ID).to(device).eval()

    text_tokens = []
    for i in tqdm(range(0, len(captions), BATCH_SIZE), desc="Caching CLIP tokens"):
        toks = tokenizer(
            captions[i : i + BATCH_SIZE],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = text_enc(**toks).last_hidden_state
        text_tokens.append(hidden.half().cpu())

    text_tokens = torch.cat(text_tokens, dim=0)

    # Cache unconditional ("") token for Classifier-Free Guidance
    null_toks = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt").to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        null_token = text_enc(**null_toks).last_hidden_state.half().cpu()

    torch.save({
        "latents": latents,
        "text_tokens": text_tokens,
        "null_token": null_token,
        "latent_std": latent_std,
    }, "cache/pokemon_cache.pt")
    print("Saved cache/pokemon_cache.pt")

if __name__ == "__main__":
    main()
