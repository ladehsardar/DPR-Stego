"""A differentiable model of JPEG compression, as done by Pillow (libjpeg) at a given quality.

Used by the receiver to clean up the latent of a JPEG image: the latent is adjusted until
JPEG(decoder(latent)) reproduces the received image, instead of decoder(latent) itself.
(Idea: "Better Inversion of Diffusion Models for Generative Steganography", ACM 2026.)

Steps, as in libjpeg with Pillow's defaults: RGB -> YCbCr (JFIF), 4:2:0 chroma subsampling
(2x2 average), 8x8 DCT, quantisation with the IJG tables scaled by the quality, rounding,
then the inverse steps with "fancy" (bilinear) chroma upsampling.
Rounding uses a straight-through estimator: exact in the forward pass, identity in the gradient.
"""
import torch
import torch.nn.functional as F

_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
         14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
         18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
         49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
           24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


def quant_table(base, quality):
    """IJG scaling of a base table (libjpeg jpeg_set_quality with force_baseline)."""
    q = max(1, min(100, int(quality)))
    scale = 5000 // q if q < 50 else 200 - 2 * q
    t = torch.tensor(base, dtype=torch.float64)
    return torch.clamp(torch.floor((t * scale + 50) / 100), 1, 255).reshape(8, 8)


def _dct_matrix():
    n = torch.arange(8, dtype=torch.float64)
    m = torch.cos((2 * n[None, :] + 1) * n[:, None] * torch.pi / 16) * (2 / 8) ** 0.5
    m[0] = m[0] / 2 ** 0.5
    return m  # orthonormal 8x8 DCT-II; JPEG's forward DCT equals the orthonormal 2D DCT


def _round_ste(x):
    return x + (torch.round(x) - x).detach()


def _blocks(x, d, table):
    b, c, h, w = x.shape
    blk = x.reshape(b, c, h // 8, 8, w // 8, 8).permute(0, 1, 2, 4, 3, 5)
    coef = d @ blk @ d.T
    coef = _round_ste(coef / table) * table
    out = d.T @ coef @ d
    return out.permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)


def jpeg_simulate(rgb, quality):
    """rgb: (B, 3, H, W) float in [0, 255], H and W multiples of 16. Returns the JPEG-decoded image."""
    dtype, device = rgb.dtype, rgb.device
    d = _dct_matrix().to(device=device, dtype=dtype)
    ql = quant_table(_LUMA, quality).to(device=device, dtype=dtype)
    qc = quant_table(_CHROMA, quality).to(device=device, dtype=dtype)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168735892 * r - 0.331264108 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418687589 * g - 0.081312411 * b + 128
    chroma = F.avg_pool2d(torch.cat([cb, cr], 1), 2)
    y = _blocks(y - 128, d, ql) + 128
    chroma = _blocks(chroma - 128, d, qc) + 128
    chroma = F.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False)
    cb, cr = chroma[:, 0:1] - 128, chroma[:, 1:2] - 128
    out = torch.cat([y + 1.402 * cr, y - 0.344136286 * cb - 0.714136286 * cr, y + 1.772 * cb], 1)
    return out.clamp(0, 255)


def jpeg_forward_model(quality):
    """For refine_latent: maps a decoded image in [-1, 1] to its simulated JPEG, also in [-1, 1]."""
    def model(x):
        return jpeg_simulate((x + 1) * 127.5, quality) / 127.5 - 1
    return model
