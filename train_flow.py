import copy
import os
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from models.dit import LatentFlowDiT

BATCH_SIZE = 64
STEPS = 12000
LR = 3e-4
EMA_DECAY = 0.999

@torch.no_grad()
def update_ema(ema_model, model, decay):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

def main():
    device = torch.device("cuda")
    os.makedirs("checkpoints", exist_ok=True)

    cache = torch.load("cache/pokemon_cache.pt", weights_only=True)
    latents = cache["latents"]          # (N, 4, 16, 16) fp16
    text_tokens = cache["text_tokens"]  # (N, 77, 768) fp16
    null_token = cache["null_token"].to(device)
    latent_std = cache["latent_std"]

    loader = DataLoader(TensorDataset(latents, text_tokens), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model = LatentFlowDiT(in_ch=4, latent_size=16, patch_size=2, dim=384, depth=8, heads=6, text_dim=768).to(device)
    ema_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    step = 0
    pbar = tqdm(total=STEPS, desc="Stage 2 DiT Flow")
    while step < STEPS:
        for z_raw, cond_raw in loader:
            if step >= STEPS:
                break

            z = z_raw.to(device, dtype=torch.float32) / latent_std
            cond = cond_raw.to(device, dtype=torch.float32)

            # 10% caption dropout for CFG
            drop_mask = torch.rand(z.size(0), 1, 1, device=device) < 0.10
            cond = torch.where(drop_mask, null_token.float().expand_as(cond), cond)

            # Logit-normal timestep sampling in (0, 1)
            t = torch.sigmoid(torch.randn(z.size(0), device=device))
            t_view = t.view(-1, 1, 1, 1)

            eps = torch.randn_like(z)
            x_t = (1.0 - t_view) * z + t_view * eps
            v_target = eps - z

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(x_t, t, cond)
                loss = F.mse_loss(v_pred, v_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_model, model, EMA_DECAY)

            step += 1
            pbar.update(1)
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            if step % 2000 == 0 or step == STEPS:
                torch.save({
                    "model": ema_model.state_dict(),
                    "latent_std": latent_std,
                }, "checkpoints/dit_ema.pt")

    pbar.close()

if __name__ == "__main__":
    main()