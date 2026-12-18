import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SelfAttn2d(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv.unbind(1)
        # Transpose to (B, heads, seq_len, head_dim) for Flash Attention (SDPA)
        q, k, v = q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(out)

class ImageVAE(nn.Module):
    def __init__(self, base_ch=64, z_ch=4):
        super().__init__()
        # Encoder: 128 -> 64 -> 32 -> 16
        self.enc_in = nn.Conv2d(3, base_ch, 3, padding=1)
        self.down1 = nn.Sequential(ResBlock(base_ch, base_ch), nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1))
        self.down2 = nn.Sequential(ResBlock(base_ch, base_ch*2), nn.Conv2d(base_ch*2, base_ch*2, 3, stride=2, padding=1))
        self.down3 = nn.Sequential(ResBlock(base_ch*2, base_ch*4), nn.Conv2d(base_ch*4, base_ch*4, 3, stride=2, padding=1))
        self.enc_mid = nn.Sequential(ResBlock(base_ch*4, base_ch*4), SelfAttn2d(base_ch*4), ResBlock(base_ch*4, base_ch*4))
        self.to_moments = nn.Sequential(nn.GroupNorm(32, base_ch*4), nn.SiLU(), nn.Conv2d(base_ch*4, z_ch * 2, 3, padding=1))

        # Decoder: 16 -> 32 -> 64 -> 128
        self.dec_in = nn.Conv2d(z_ch, base_ch*4, 3, padding=1)
        self.dec_mid = nn.Sequential(ResBlock(base_ch*4, base_ch*4), SelfAttn2d(base_ch*4), ResBlock(base_ch*4, base_ch*4))
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base_ch*4, base_ch*4, 3, padding=1), ResBlock(base_ch*4, base_ch*2))
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base_ch*2, base_ch*2, 3, padding=1), ResBlock(base_ch*2, base_ch))
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base_ch, base_ch, 3, padding=1), ResBlock(base_ch, base_ch))
        self.dec_out = nn.Sequential(nn.GroupNorm(32, base_ch), nn.SiLU(), nn.Conv2d(base_ch, 3, 3, padding=1))

    def encode(self, x):
        h = self.enc_mid(self.down3(self.down2(self.down1(self.enc_in(x)))))
        mu, logvar = self.to_moments(h).chunk(2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z):
        h = self.dec_mid(self.dec_in(z))
        return self.dec_out(self.up1(self.up2(self.up3(h))))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

class PatchDiscriminator(nn.Module):
    """Lightweight PatchGAN for crisp VAE reconstructions."""
    def __init__(self, in_ch=3, base_ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base_ch, base_ch*2, 4, stride=2, padding=1), nn.GroupNorm(16, base_ch*2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base_ch*2, base_ch*4, 4, stride=2, padding=1), nn.GroupNorm(32, base_ch*4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base_ch*4, 1, 4, stride=1, padding=1)
        )

    def forward(self, x):
        return self.net(x)