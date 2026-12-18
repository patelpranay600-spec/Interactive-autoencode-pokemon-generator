import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from datasets import load_dataset
import lpips
from PIL import Image
from tqdm import tqdm

from models.vae import ImageVAE, PatchDiscriminator

DATASET_ID = "diffusers/pokemon-gpt4-captions"
EPOCHS = 120
BATCH_SIZE = 16
LR = 1e-4
KL_WEIGHT = 1e-6
GAN_WEIGHT = 0.1
GAN_START_STEP = 1500

def to_white_bg_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, img).convert("RGB")
    return img.convert("RGB")

class PokemonImageDataset(Dataset):
    def __init__(self, hf_ds):
        self.ds = hf_ds
        self.tf = transforms.Compose([
            transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),  # [-1, 1]
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img = to_white_bg_rgb(self.ds[idx]["image"])
        return self.tf(img)

def main():
    device = torch.device("cuda")
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("samples_vae", exist_ok=True)

    hf_ds = load_dataset(DATASET_ID, split="train")
    loader = DataLoader(PokemonImageDataset(hf_ds), batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)

    vae = ImageVAE(base_ch=64, z_ch=4).to(device)
    disc = PatchDiscriminator(in_ch=3, base_ch=64).to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    opt_g = torch.optim.AdamW(vae.parameters(), lr=LR, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=LR, betas=(0.5, 0.9))

    step = 0
    for epoch in range(1, EPOCHS + 1):
        vae.train()
        disc.train()
        pbar = tqdm(loader, desc=f"VAE Epoch {epoch}/{EPOCHS}")
        for x in pbar:
            x = x.to(device)
            use_gan = step >= GAN_START_STEP

            # --- 1. Train Generator (VAE) ---
            for p in disc.parameters():
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                recon, mu, logvar = vae(x)
                l1 = F.l1_loss(recon, x)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                perc = lpips_fn(recon.float(), x.float()).mean()
                g_loss = l1 + 0.5 * perc + KL_WEIGHT * kl
                if use_gan:
                    g_adv = -disc(recon).mean()
                    g_loss = g_loss + GAN_WEIGHT * g_adv

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt_g.step()

            # --- 2. Train Discriminator (PatchGAN) ---
            d_loss_val = 0.0
            if use_gan:
                for p in disc.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_real = F.relu(1.0 - disc(x)).mean()
                    d_fake = F.relu(1.0 + disc(recon.detach())).mean()
                    d_loss = 0.5 * (d_real + d_fake)
                d_loss.backward()
                opt_d.step()
                d_loss_val = d_loss.item()

            step += 1
            pbar.set_postfix(l1=f"{l1.item():.3f}", lpips=f"{perc.item():.3f}", d=f"{d_loss_val:.3f}")

        if epoch % 10 == 0 or epoch == EPOCHS:
            vae.eval()
            with torch.no_grad():
                grid = torch.cat([x[:8], recon[:8].clamp(-1, 1)], dim=0)
                save_image(grid * 0.5 + 0.5, f"samples_vae/epoch_{epoch:03d}.png", nrow=8)
            torch.save(vae.state_dict(), "checkpoints/vae.pt")

if __name__ == "__main__":
    main()