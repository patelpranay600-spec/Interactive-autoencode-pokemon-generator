import torch
from torchvision.utils import save_image
from transformers import CLIPTokenizer, CLIPTextModel

from models.vae import ImageVAE
from models.dit import LatentFlowDiT

CLIP_ID = "openai/clip-vit-large-patch14"
PROMPTS = [
    "A cheerful Bulbasaur ready for its next Pokémon adventure.",
    "A scheming Voltorb awaits its next battle.",
    "A drawing of Exeggutor, a dual-type grass/psychic Pokémon, characterized by its three smiling heads with elongated necks and a body resembling a palm tree.",
    "A Cubone, the lonely Pokémon, sits clutching its signature bone, its face hidden by a skull helmet.",
]

@torch.no_grad()
def main(steps=35, cfg_scale=5.0):
    device = torch.device("cuda")

    # 1. Encode prompts with CLIP
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    text_enc = CLIPTextModel.from_pretrained(CLIP_ID).to(device).eval()

    toks = tokenizer(PROMPTS, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
    null_toks = tokenizer([""] * len(PROMPTS), padding="max_length", max_length=77, return_tensors="pt").to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cond = text_enc(**toks).last_hidden_state
        uncond = text_enc(**null_toks).last_hidden_state

    del text_enc
    torch.cuda.empty_cache()

    # 2. Run Euler ODE sampling with EMA DiT
    ckpt = torch.load("checkpoints/dit_ema.pt", map_location=device, weights_only=True)
    latent_std = ckpt["latent_std"]

    dit = LatentFlowDiT(in_ch=4, latent_size=16, patch_size=2, dim=384, depth=8, heads=6, text_dim=768).to(device).eval()
    dit.load_state_dict(ckpt["model"])

    B = len(PROMPTS)
    x = torch.randn(B, 4, 16, 16, device=device)
    dt = 1.0 / steps

    for i in range(steps):
        t = torch.full((B,), 1.0 - i * dt, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_c = dit(x, t, cond)
            v_u = dit(x, t, uncond)
            v = v_u + cfg_scale * (v_c - v_u)
        x = x - dt * v

    del dit
    torch.cuda.empty_cache()

    # 3. Decode latents with VAE
    vae = ImageVAE(base_ch=64, z_ch=4).to(device).eval()
    vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=device, weights_only=True))

    imgs = vae.decode(x * latent_std).clamp(-1, 1)
    save_image(imgs * 0.5 + 0.5, "generated_pokemon.png", nrow=2)
    print("Saved generated_pokemon.png")

if __name__ == "__main__":
    main()