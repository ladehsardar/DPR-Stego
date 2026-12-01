"""Shared building blocks for every DPR-Stego experiment.

All code that touches Stable Diffusion lives here, so every phase generates
and inverts images in exactly the same way.

Main pieces
    load_sd()          load Stable Diffusion and return an SDParts object
    SDParts            text embeddings, DDIM sampling and inversion, VAE decode/encode
    seeded_noise()     the starting noise of each image, identical on every computer
    jpeg_roundtrip()   JPEG compression of an 8-bit image
    ddim_self_test()   checks that sampling and inversion use matching formulas
    environment_info() library and GPU versions, to report in the paper
"""
import io
import math
import platform

import numpy as np
import torch
from PIL import Image


# ----------------------------------------------------------------------------
# Device and precision
# ----------------------------------------------------------------------------
def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_memory_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3


def full_precision():
    """Use true 32-bit arithmetic. TF32 shortcuts change results slightly between GPU types."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------
# Stable Diffusion parts and the DDIM formulas
# ----------------------------------------------------------------------------
class SDParts:
    """The four parts of Stable Diffusion plus the functions every phase needs.

    unet          predicts the noise at each step
    vae           decoder: latent -> image; encoder: image -> latent
    text_encoder  and tokenizer turn a prompt into numbers
    scheduler     a DDIMScheduler; only its timesteps and alpha values are used
    """

    def __init__(self, unet, vae, text_encoder, tokenizer, scheduler, device):
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError(
                f"This model predicts '{scheduler.config.prediction_type}', not noise. "
                "Use sd2-community/stable-diffusion-2-1-base (not the 768-pixel model).")
        self.unet, self.vae = unet, vae
        self.text_encoder, self.tokenizer = text_encoder, tokenizer
        self.scheduler = scheduler
        self.device = device
        self.scale = vae.config.scaling_factor
        self.vae_factor = 2 ** (len(vae.config.block_out_channels) - 1)  # 8 for Stable Diffusion
        for module in (unet, vae, text_encoder):
            module.eval()
            module.requires_grad_(False)

    def latent_shape(self, height, width):
        return (self.unet.config.in_channels, height // self.vae_factor, width // self.vae_factor)

    # -- prompts --------------------------------------------------------------
    @torch.no_grad()
    def text_embeddings(self, prompts):
        ids = self.tokenizer(prompts, padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids
        return self.text_encoder(ids.to(self.device))[0]

    def eps_fn(self, cond_emb, uncond_emb, guidance):
        """Return eps(x, t): the U-Net noise prediction, with classifier-free guidance if guidance != 1."""
        unet = self.unet

        @torch.no_grad()
        def eps(x, t):
            if guidance == 1.0:
                return unet(x, t, encoder_hidden_states=cond_emb).sample
            out = unet(torch.cat([x, x]), t, encoder_hidden_states=torch.cat([uncond_emb, cond_emb])).sample
            e_uncond, e_cond = out.chunk(2)
            return e_uncond + guidance * (e_cond - e_uncond)

        return eps

    # -- DDIM -----------------------------------------------------------------
    def schedule(self, num_steps):
        """Timesteps from noisy to clean (981, 961, ..., 1 for 50 steps), the level after each one
        (-1 = the final clean level), and the cumulative alpha of every level."""
        self.scheduler.set_timesteps(num_steps)
        ts = [int(t) for t in self.scheduler.timesteps]
        nxt = ts[1:] + [-1]
        alphas = self.scheduler.alphas_cumprod.double().cpu().numpy()
        final = float(self.scheduler.final_alpha_cumprod)

        def alpha(t):
            return float(alphas[t]) if t >= 0 else final

        return ts, nxt, alpha

    @torch.no_grad()
    def ddim_sample(self, z_T, eps_fn, num_steps):
        """Generate: starting noise z_T -> clean latent z_0 (deterministic DDIM, eta = 0)."""
        ts, nxt, alpha = self.schedule(num_steps)
        x = z_T.clone()
        for t, p in zip(ts, nxt):
            e = eps_fn(x, t)
            a_t, a_p = alpha(t), alpha(p)
            x0 = (x - math.sqrt(1 - a_t) * e) / math.sqrt(a_t)
            x = math.sqrt(a_p) * x0 + math.sqrt(1 - a_p) * e
        return x

    @torch.no_grad()
    def ddim_invert(self, z_0, eps_fn, num_steps, fixed_point_iters=0):
        """Run backwards: clean latent z_0 -> estimate of the starting noise z_T.

        Standard (fixed_point_iters = 0): each noise prediction is made at the less noisy latent;
        this is the only approximation.
        Fixed point (fixed_point_iters = K > 0): each step is then redone K times, with the noise
        predicted at the current estimate of the noisier latent. At convergence, generating from
        the result reproduces z_0 exactly, if eps_fn is the sender's (same prompt and guidance)."""
        ts, nxt, alpha = self.schedule(num_steps)
        x = z_0.clone()
        for t, p in zip(reversed(ts), reversed(nxt)):
            a_t, a_p = alpha(t), alpha(p)
            e = eps_fn(x, t)
            x0 = (x - math.sqrt(1 - a_p) * e) / math.sqrt(a_p)
            x_t = math.sqrt(a_t) * x0 + math.sqrt(1 - a_t) * e
            for _ in range(fixed_point_iters):
                e = eps_fn(x_t, t)
                x0 = (x - math.sqrt(1 - a_p) * e) / math.sqrt(a_p)
                x_t = math.sqrt(a_t) * x0 + math.sqrt(1 - a_t) * e
            x = x_t
        return x

    # -- VAE ------------------------------------------------------------------
    @torch.no_grad()
    def decode_to_uint8(self, z_0):
        """Latents -> 8-bit RGB images (batch, height, width, 3). Saving as PNG keeps exactly these values."""
        images = []
        for k in range(z_0.shape[0]):
            x = self.vae.decode(z_0[k:k + 1] / self.scale).sample
            x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            images.append(x[0].permute(1, 2, 0).cpu().numpy())
        return np.stack(images)

    @torch.no_grad()
    def encode_uint8(self, images):
        """8-bit RGB images -> latents, using the mean of the VAE encoder (deterministic)."""
        out = []
        for im in images:
            x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float().to(self.device)
            out.append(self.vae.encode(x / 127.5 - 1.0).latent_dist.mean * self.scale)
        return torch.cat(out)

    def refine_latent(self, z_init, image_uint8, steps, lr, checkpoints=(), z_true=None, tf32=True,
                      forward_model=None, keep=()):
        """Latent refinement: adjust one latent (shape 1 x C x h x w) so that the VAE decoder
        reproduces the received 8-bit image, by Adam steps on the mean squared pixel error.
        The decoder output is clipped to the valid pixel range, as the real image is.

        checkpoints    steps at which to record the loss (and the error to z_true, if given)
        tf32           faster arithmetic inside this optimisation only; it does not affect the
                       DDIM computations that must match the sender
        forward_model  optional differentiable model of the channel, applied to the decoded image
                       before comparing (for example dprstego.jpeg.jpeg_forward_model(70))
        keep           steps at which to keep a copy of the latent (returned in history as "latent")
        Returns (refined latent, list of {"step", "loss", "latent_error"[, "latent"]})."""
        target = torch.from_numpy(np.ascontiguousarray(image_uint8)).permute(2, 0, 1)[None].float()
        target = target.to(self.device) / 127.5 - 1.0
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = bool(tf32)
        history, checkpoints, keep = [], set(checkpoints) | set(keep), set(keep)
        try:
            z = z_init.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr)
            with torch.enable_grad():
                for step in range(steps + 1):
                    x = self.vae.decode(z / self.scale).sample.clamp(-1, 1)
                    if forward_model is not None:
                        x = forward_model(x)
                    loss = ((x - target) ** 2).mean()
                    if step in checkpoints:
                        err = None if z_true is None else ((z.detach() - z_true).norm() / z_true.norm()).item()
                        entry = {"step": step, "loss": loss.item(), "latent_error": err}
                        if step in keep:
                            entry["latent"] = z.detach().clone()
                        history.append(entry)
                    if step == steps:
                        break
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
        return z.detach(), history


def load_sd(model_id, device, attention_slicing=False):
    """Load Stable Diffusion in 32-bit precision. The first call downloads the model (about 5 GB)."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False)
    if attention_slicing:
        pipe.enable_attention_slicing()
    pipe = pipe.to(device)
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return SDParts(pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer, scheduler, device)


# ----------------------------------------------------------------------------
# Noise, channel and checks
# ----------------------------------------------------------------------------
def seeded_noise(seeds, shape, device):
    """One standard-normal tensor per seed, drawn on the CPU so every computer gets the same noise."""
    noise = [torch.randn(shape, generator=torch.Generator("cpu").manual_seed(int(s))) for s in seeds]
    return torch.stack(noise).to(device)


def jpeg_roundtrip(img_uint8, quality):
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def ddim_self_test(parts, latent_shape, num_steps):
    """With a fake model whose prediction ignores the latent, inversion must undo sampling exactly.
    Returns the largest round-trip error; anything above about 1e-3 means a bug."""
    g = torch.Generator("cpu").manual_seed(0)
    pattern = torch.randn(1, *latent_shape, generator=g).to(parts.device)
    z = torch.randn(2, *latent_shape, generator=g).to(parts.device)

    def fake_eps(x, t):
        return pattern * (1.0 + t / 1000.0)

    back = parts.ddim_invert(parts.ddim_sample(z, fake_eps, num_steps), fake_eps, num_steps)
    return (back - z).abs().max().item()


def fixed_point_self_test(parts, latent_shape, num_steps, iters=5):
    """With a fake model whose prediction DOES depend on the latent, standard inversion is not exact,
    but fixed-point inversion should be. Returns (error of standard, error of fixed point)."""
    g = torch.Generator("cpu").manual_seed(1)
    pattern = torch.randn(1, *latent_shape, generator=g).to(parts.device)
    z = torch.randn(2, *latent_shape, generator=g).to(parts.device)

    def fake_eps(x, t):
        return pattern + 0.3 * torch.tanh(x) * (1.0 + t / 1000.0)

    z0 = parts.ddim_sample(z, fake_eps, num_steps)
    plain = (parts.ddim_invert(z0, fake_eps, num_steps) - z).abs().max().item()
    fixed = (parts.ddim_invert(z0, fake_eps, num_steps, fixed_point_iters=iters) - z).abs().max().item()
    return plain, fixed


def environment_info(device):
    import diffusers
    import transformers

    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "gpu_memory_gb": round(gpu_memory_gb(), 1),
        "tf32": False,
        "dtype": "float32",
    }
