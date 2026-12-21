import torch
from torchvision.utils import save_image

from models.vae import ImageVAE
from models.dit import LatentFlowDiT

@torch.no_grad()
def predict_velocity(dit, x, t_val, cond, uncond, cfg_scale):
    t = torch.full((x.size(0),), t_val, device=x.device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        v_c = dit(x, t, cond)
        v_u = dit(x, t, uncond)
    return (v_u + cfg_scale * (v_c - v_u)).float()

@torch.no_grad()
def main(steps=25, cfg_scale=2.5, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda")

    # 1. Load cached CLIP embeddings directly (no CLIP model needed)
    cache = torch.load("cache/pokemon_cache.pt", map_location=device, weights_only=True)
    idx = [0, 2, 4, 6]  # 4 distinct training Pokémon (even indices skip horizontal flips)
    cond = cache["text_tokens"][idx].float()
    uncond = cache["null_token"].float().expand_as(cond)
    gt_latents = cache["latents"][idx].float()
    del cache

    # 2. 2nd-Order Heun ODE Sampling with DiT-v2
    ckpt = torch.load("checkpoints/dit_v2_ema.pt", map_location=device, weights_only=True)
    latent_mean = ckpt["latent_mean"].to(device)
    latent_std = ckpt["latent_std"].to(device)

    dit = LatentFlowDiT(
        in_ch=4, latent_size=16, patch_size=1, dim=384, depth=8, heads=6, text_dim=768
    ).to(device).eval()
    dit.load_state_dict(ckpt["model"])

    B = len(idx)
    x = torch.randn(B, 4, 16, 16, device=device)
    dt = 1.0 / steps

    for i in range(steps):
        t_cur = 1.0 - i * dt
        t_next = max(0.0, 1.0 - (i + 1) * dt)

        v1 = predict_velocity(dit, x, t_cur, cond, uncond, cfg_scale)
        x_pred = x - dt * v1

        if i < steps - 1:
            v2 = predict_velocity(dit, x_pred, t_next, cond, uncond, cfg_scale)
            x = x - dt * 0.5 * (v1 + v2)
        else:
            x = x_pred

    del dit
    torch.cuda.empty_cache()

    # 3. Decode ground truth (top row) vs. DiT-v2 generations (bottom row)
    vae = ImageVAE(base_ch=64, z_ch=4).to(device).eval()
    vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=device, weights_only=True))

    gt_imgs = vae.decode(gt_latents).clamp(-1, 1)
    gen_imgs = vae.decode(x * latent_std + latent_mean).clamp(-1, 1)
    grid = torch.cat([gt_imgs, gen_imgs], dim=0)

    save_image(grid * 0.5 + 0.5, "v2_vs_gt.png", nrow=4)
    print("Saved v2_vs_gt.png (top = ground truth, bottom = DiT-v2)")

if __name__ == "__main__":
    main()