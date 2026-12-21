import io
import random
import torch
import streamlit as st
from PIL import Image
from transformers import CLIPTokenizer, CLIPTextModel

from models.vae import ImageVAE
from models.dit import LatentFlowDiT

CLIP_ID = "openai/clip-vit-large-patch14"
PRESETS = {
    "Custom": "",
    "Bulbasaur-style (Grass)": (
        "a cartoon drawing of a small green quadrupedal dinosaur-like pokemon "
        "with a large green plant bulb on its back, red eyes, and darker green spots"
    ),
    "Voltorb-style (Electric)": (
        "a round spherical pokemon shaped like a red and white pokeball with "
        "angry narrowed eyes and a glossy highlight on top"
    ),
    "Cubone-style (Ground)": (
        "a small brown dinosaur-like pokemon wearing a white skull helmet over its "
        "head and holding a white bone in its right hand"
    ),
    "Novel Hybrid (Fire/Dragon)": (
        "a cartoon illustration of a small orange and red dragon pokemon with "
        "bright blue wings, a flame on the tip of its tail, and large expressive eyes"
    ),
}

st.set_page_config(page_title="Pokémon Latent Flow", layout="centered")
st.title("Pokémon Latent Flow Generator")
st.caption("From-scratch Image VAE + DiT-v2 (2D RoPE, QK-Norm, SwiGLU) + Rectified Flow")

@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    text_enc = CLIPTextModel.from_pretrained(CLIP_ID).to(device).eval()

    ckpt = torch.load("checkpoints/dit_v2_ema.pt", map_location=device, weights_only=True)
    latent_mean = ckpt["latent_mean"].to(device)
    latent_std = ckpt["latent_std"].to(device)

    dit = LatentFlowDiT(
        in_ch=4, latent_size=16, patch_size=1, dim=384, depth=8, heads=6, text_dim=768
    ).to(device).eval()
    dit.load_state_dict(ckpt["model"])

    vae = ImageVAE(base_ch=64, z_ch=4).to(device).eval()
    vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=device, weights_only=True))

    return device, tokenizer, text_enc, dit, vae, latent_mean, latent_std

@torch.no_grad()
def generate(prompt: str, num_images: int, steps: int, cfg_scale: float, seed: int):
    device, tokenizer, text_enc, dit, vae, latent_mean, latent_std = load_models()
    gen = torch.Generator(device=device).manual_seed(seed)

    toks = tokenizer(
        [prompt] * num_images, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
    ).to(device)
    null_toks = tokenizer(
        [""] * num_images, padding="max_length", max_length=77, return_tensors="pt"
    ).to(device)

    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        cond = text_enc(**toks).last_hidden_state
        uncond = text_enc(**null_toks).last_hidden_state

    x = torch.randn((num_images, 4, 16, 16), generator=gen, device=device)
    dt = 1.0 / steps

    def pred_v(x_in, t_val):
        t = torch.full((num_images,), t_val, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            v_c = dit(x_in, t, cond)
            v_u = dit(x_in, t, uncond)
        return (v_u + cfg_scale * (v_c - v_u)).float()

    # 2nd-order Heun ODE integration (t = 1 -> 0)
    for i in range(steps):
        t_cur = 1.0 - i * dt
        t_next = max(0.0, 1.0 - (i + 1) * dt)
        v1 = pred_v(x, t_cur)
        x_pred = x - dt * v1
        if i < steps - 1:
            v2 = pred_v(x_pred, t_next)
            x = x - dt * 0.5 * (v1 + v2)
        else:
            x = x_pred

    z = x * latent_std + latent_mean
    imgs = (vae.decode(z).clamp(-1, 1) * 0.5 + 0.5).cpu()

    pil_images = []
    for img in imgs:
        arr = (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
        pil_images.append(Image.fromarray(arr))
    return pil_images

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Sampling Settings")
    num_images = st.slider("Variations", 1, 4, 2)
    steps = st.slider("Heun Steps", 10, 50, 25)
    cfg_scale = st.slider("CFG Scale", 1.0, 6.0, 2.5, step=0.25)
    use_random_seed = st.checkbox("Random Seed", value=True)
    seed_input = st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42, disabled=use_random_seed)

preset_name = st.selectbox("Prompt Preset (verbose descriptions work best)", list(PRESETS.keys()))
prompt = st.text_area("Prompt", value=PRESETS[preset_name], height=90, placeholder="Describe a Pokémon in detail...")

if st.button("Generate", type="primary", width="stretch"):
    if not prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        seed = random.randint(0, 2**31 - 1) if use_random_seed else int(seed_input)
        with st.spinner(f"Sampling {num_images} image(s) (seed={seed})..."):
            images = generate(prompt.strip(), num_images, steps, cfg_scale, seed)

        st.caption(f"Seed: `{seed}` | Steps: `{steps}` | CFG: `{cfg_scale}`")
        cols = st.columns(len(images))
        for idx, (col, img) in enumerate(zip(cols, images)):
            with col:
                st.image(img, width="stretch")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                st.download_button(
                    f"Download #{idx + 1}",
                    data=buf.getvalue(),
                    file_name=f"pokemon_{seed}_{idx + 1}.png",
                    mime="image/png",
                    width="stretch",
                )