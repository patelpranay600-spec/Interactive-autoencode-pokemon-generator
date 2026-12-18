import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(t.dtype))

class DiTBlock(nn.Module):
    def __init__(self, dim, heads, text_dim):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj1 = nn.Linear(dim, dim)

        self.norm_x = nn.LayerNorm(dim, eps=1e-6)
        self.q_x = nn.Linear(dim, dim)
        self.kv_x = nn.Linear(text_dim, dim * 2)
        self.proj_x = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(approximate="tanh"), nn.Linear(dim * 4, dim))

        # adaLN-Zero: 6 modulation params (shift/scale/gate for self-attn and MLP)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def _attn(self, q, k, v, mask=None):
        B, N, _ = q.shape
        M = k.shape[1]
        q = q.view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).reshape(B, N, -1)

    def forward(self, x, t_emb, text_tokens, text_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(t_emb).chunk(6, dim=-1)

        # 1. Self-Attention with adaLN
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.proj1(self._attn(q, k, v))

        # 2. Cross-Attention to cached CLIP/T5 tokens
        qx = self.q_x(self.norm_x(x))
        kx, vx = self.kv_x(text_tokens).chunk(2, dim=-1)
        x = x + self.proj_x(self._attn(qx, kx, vx, mask=text_mask))

        # 3. Feed-Forward with adaLN
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x

class LatentFlowDiT(nn.Module):
    def __init__(self, in_ch=4, latent_size=16, patch_size=2, dim=512, depth=12, heads=8, text_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.in_ch = in_ch
        self.grid = latent_size // patch_size
        num_patches = self.grid * self.grid

        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        self.t_embedder = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, text_dim) for _ in range(depth)])

        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        self.final_linear = nn.Linear(dim, patch_size * patch_size * in_ch)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def forward(self, x, t, text_tokens, text_mask=None):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        t_emb = self.t_embedder(t)

        for block in self.blocks:
            x = block(x, t_emb, text_tokens, text_mask)

        shift, scale = self.final_adaLN(t_emb).chunk(2, dim=-1)
        x = self.final_linear(modulate(self.final_norm(x), shift, scale))

        # Unpatchify back to (B, 4, 16, 16)
        p = self.patch_size
        x = x.view(B, self.grid, self.grid, p, p, self.in_ch)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(B, self.in_ch, self.grid * p, self.grid * p)