"""
cosmos_api.py --> wrappers around the COSMOS modules for homograph thesis.

    from cosmos_api import Cosmos
    cm = Cosmos()                                  # loads both checkpoints
    z0 = cm.encode(["We walked to the bank."])     # (B, 16, 768), normalized space
    cm.decode(z0)                                  # -> ["We walked to the bank."]
    zt = cm.noise(z0, t=0.4)                       # closed-form forward process
    out = cm.denoise(zt, t_start=0.4, steps=80)    # reverse SDE back toward t_min

Why not use their trainers: DiffusionTrainer/EncoderTrainer expect Hydra, DDP,
wandb and datasets. Here we build the same modules (Encoder, Decoder,
ScoreEstimator) from the same YAML configs and load the same weights.

One latent space, one normalization: every z this file returns or accepts is in
the *diffusion* model's normalized space, (z_raw - latent_mean) / latent_std,
using the statistics stored in the DIFFUSION checkpoint (computed on ROCStories
latents of the Wikipedia autoencoder). That is the space the denoiser was
trained in, so probes, noise and denoising all share it.
"""

import math
import os
import sys
from typing import Dict, List, Optional, Union

import torch
from omegaconf import OmegaConf
from torch_ema import ExponentialMovingAverage
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Find the COSMOS repo. Expected layout (this file lives one level below
# your thesis repo root, e.g. homograph-thesis/cosmos_tools/cosmos_api.py):
#
#   homograph-thesis/
#   ├── cosmos_tools/cosmos_api.py   <- this file
#   ├── checkpoints/                 <- downloaded .pth files
#   └── external/cosmos/             <- (or cosmos/) their cloned repo
#
# Order checked: $COSMOS_ROOT, <repo>/external/cosmos, <repo>/cosmos,
# then <repo> itself (old layout: this folder inside their repo).
# A folder counts as COSMOS if it contains architecture/encoder.py.
# ---------------------------------------------------------------------------
THESIS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_cosmos_root():
    candidates = [os.environ.get("COSMOS_ROOT"),
                  os.path.join(THESIS_ROOT, "external", "cosmos"),
                  os.path.join(THESIS_ROOT, "cosmos"),
                  THESIS_ROOT]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "architecture", "encoder.py")):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "Couldn't find the COSMOS repo. Looked in:\n  "
        + "\n  ".join(c for c in candidates if c)
        + "\nClone it to external/cosmos in your thesis repo, or set the "
          "COSMOS_ROOT environment variable to its path.")


COSMOS_ROOT = _find_cosmos_root()
sys.path.insert(0, COSMOS_ROOT)

# Checkpoints default to <thesis repo>/checkpoints, whatever folder you run from.
DEFAULT_CHECKPOINT_DIR = os.path.join(THESIS_ROOT, "checkpoints")

from cosmos.architecture.encoder import Encoder              # noqa: E402
from cosmos.architecture.decoder import Decoder              # noqa: E402
from cosmos.architecture.score_estimator import ScoreEstimator  # noqa: E402

DEFAULT_AE = "autoencoder-num_latents=16-wikipedia-final-128/100000.pth"
DEFAULT_DIFF = "diffusion-rocstories-16-d=5-final/180000.pth"

# ---------------------------------------------------------------------------
# Config: rebuild what Hydra would compose (their conf/config.yaml is gitignored)
# ---------------------------------------------------------------------------

def build_cfg(num_latents: int = 16, d: float = 5, max_len: int = 128):
    conf = os.path.join(COSMOS_ROOT, "conf")
    load = lambda p: OmegaConf.load(os.path.join(conf, p))  # noqa: E731
    cfg = OmegaConf.create({
        "autoencoder": load("autoencoder/default.yaml"),
        "encoder": load("encoder/default.yaml"),
        "decoder": load("decoder/default.yaml"),
        "diffusion": load("diffusion/default.yaml"),
        # Only needed so the diffusion config's ${dataset...} references resolve.
        "dataset": load("dataset/rocstories.yaml"),
        "project": {"path": COSMOS_ROOT},
    })
    # Same overrides as the README's generate.py command.
    cfg.autoencoder.latent.num_latents = num_latents     # encoder/decoder inherit
    cfg.encoder.embedding.max_position_embeddings = max_len
    cfg.decoder.embedding.max_position_embeddings = max_len
    cfg.diffusion.dynamic.d = d
    # Fields the trainers normally fill in from the tokenizer.
    tok_name = cfg.autoencoder.model.text_encoder          # "bert-base-cased"
    for part in ("encoder", "decoder"):
        cfg[part].model.text_encoder = tok_name
        cfg[part].model.text_encoder_freeze_params = True
    OmegaConf.resolve(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Noise schedule (diffusion_utils/schedulers.py, class Tanh)
#   mu(t)  = 1 / sqrt(1 + d^2 tan^2(pi t / 2))   <- multiplies z0
#   std(t) = sqrt(1 - mu^2)                       <- multiplies eps
#   so alpha_t := mu^2 = 1 / (1 + d^2 tan^2(pi t/2)),  SNR(t) = 1 / (d^2 tan^2(pi t/2))
# ---------------------------------------------------------------------------

class TanSchedule:
    def __init__(self, d: float = 5):
        self.d = d

    def alpha(self, t):            # signal variance  (= mu^2)
        t = torch.as_tensor(t, dtype=torch.float64)
        return 1.0 / (1.0 + self.d ** 2 * torch.tan(math.pi * t / 2) ** 2)

    def mu_std(self, t):
        a = self.alpha(t)
        return a.sqrt(), (1 - a).sqrt()

    def log_snr(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)
        return -2 * torch.log(self.d * torch.tan(math.pi * t / 2))

    def t_from_log_snr(self, log_snr):
        # invert log SNR = -2 log(d tan(pi t/2))
        log_snr = torch.as_tensor(log_snr, dtype=torch.float64)
        return (2 / math.pi) * torch.atan(torch.exp(-log_snr / 2) / self.d)

    def beta(self, t):             # SDE coefficient, same formula + 0.95 clip as theirs
        t = torch.clamp(torch.as_tensor(t), 0, 0.95)
        tan = torch.tan(math.pi * t / 2)
        return math.pi * self.d ** 2 * tan * (1 + tan ** 2) / (1 + self.d ** 2 * tan ** 2)


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------

class Cosmos:
    def __init__(self, checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
                 ae_ckpt: str = DEFAULT_AE, diff_ckpt: str = DEFAULT_DIFF,
                 num_latents: int = 16, d: float = 5, device: Optional[str] = None,
                 max_len: int = 128, _skip_weights: bool = False):
        if device is None:
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        # bf16 autocast exactly as in training, but only on CUDA.
        self.amp = self.device.type == "cuda"
        self.cfg = build_cfg(num_latents, d, max_len)
        self.max_len = max_len
        self.schedule = TanSchedule(d)

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.autoencoder.model.text_encoder)
        self.cfg.encoder.tokens.vocab_size = self.tokenizer.vocab_size
        self.cfg.decoder.tokens.vocab_size = self.tokenizer.vocab_size
        self.cfg.decoder.tokens.mask_token_id = self.tokenizer.mask_token_id

        self.encoder = Encoder(self.cfg.encoder)
        self.decoder = Decoder(self.cfg.decoder)
        self.score_net = ScoreEstimator(self.cfg.diffusion)

        if not _skip_weights:
            self._load(os.path.join(checkpoint_dir, ae_ckpt),
                       os.path.join(checkpoint_dir, diff_ckpt))
        for m in (self.encoder, self.decoder, self.score_net):
            m.to(self.device).eval()

    # -- loading ------------------------------------------------------------
    def _load(self, ae_path, diff_path):
        ae = torch.load(ae_path, map_location="cpu", weights_only=False)
        self.encoder.load_state_dict(ae["encoder"])
        self.decoder.load_state_dict(ae["decoder"])
        # BERT-output normalization the encoder was trained with.
        self.encodings_mean = ae["encodings_mean"].float().to(self.device)
        self.encodings_std = ae["encodings_std"].float().to(self.device)
        # Autoencoder's own latent stats (Wikipedia); kept only for reference.
        self.ae_latent_mean = ae["latent_mean"].float().to(self.device)
        self.ae_latent_std = ae["latent_std"].float().to(self.device)

        df = torch.load(diff_path, map_location="cpu", weights_only=False)
        self.score_net.load_state_dict(df["score_estimator"])
        # Their sampler runs with EMA weights; copy them in permanently.
        ema = ExponentialMovingAverage(self.score_net.parameters(), decay=0.9999)
        ema.load_state_dict(df["ema"])
        ema.copy_to(self.score_net.parameters())
        # The space the denoiser lives in: stats saved with the diffusion model.
        self.latent_mean = df["latent_mean"].float().to(self.device)
        self.latent_std = df["latent_std"].float().to(self.device)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    # -- tokenization -------------------------------------------------------
    def tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Same call as their collate_fn: [CLS] ... [SEP], padded, max 128."""
        tok = self.tokenizer(texts, add_special_tokens=True, padding=True,
                             truncation=True, max_length=self.max_len,
                             return_tensors="pt", return_attention_mask=True,
                             return_token_type_ids=False,
                             return_offsets_mapping=True)
        return {k: v.to(self.device) for k, v in tok.items()}

    # -- encode: text -> z0 ---------------------------------------------------
    @torch.no_grad()
    def bert(self, texts: List[str]):
        """Frozen BERT last layer, raw (unnormalized). Returns (hidden, tokens)."""
        tok = self.tokenize(texts)
        with self._autocast():
            h = self.encoder.text_encoder(input_ids=tok["input_ids"],
                                          attention_mask=tok["attention_mask"]).last_hidden_state
        return h.float(), tok

    @torch.no_grad()
    def encode(self, texts: List[str], normalized: bool = True,
               return_bert: bool = False):
        """text -> z0 of shape (B, 16, 768). Mirrors EncoderTrainer.get_latent:
        BERT -> normalize encodings -> Perceiver -> (optionally) latent stats."""
        h, tok = self.bert(texts)
        h_norm = (h - self.encodings_mean) / self.encodings_std
        with self._autocast():
            z = self.encoder(token_ids=tok["input_ids"],
                             mask_tokens=tok["attention_mask"],
                             token_embeddings=h_norm)
        z = z.float()
        if normalized:
            z = (z - self.latent_mean) / self.latent_std
        if return_bert:
            return z, h, tok
        return z

    # -- decode: z -> text ----------------------------------------------------
    @torch.no_grad()
    def decode(self, z: torch.Tensor, normalized: bool = True,
               return_ids: bool = False):
        """z (B, 16, 768) -> list of strings. Mirrors generate_text_batch:
        denormalize -> decoder over all-[MASK] input -> argmax -> cut at [SEP]."""
        z = z.to(self.device).float()
        if normalized:
            z = z * self.latent_std + self.latent_mean
        with self._autocast():
            logits = self.decoder(z)
        ids = logits.argmax(-1).cpu().tolist()
        sep = self.tokenizer.sep_token_id
        cut = [seq[:seq.index(sep)] if sep in seq else seq for seq in ids]
        texts = self.tokenizer.batch_decode(cut, skip_special_tokens=True)
        return (texts, cut) if return_ids else texts

    # -- forward noise --------------------------------------------------------
    def _t_vec(self, t, n):
        t = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        return t.expand(n) if t.dim() == 0 else t

    def noise(self, z0: torch.Tensor, t, generator: Optional[torch.Generator] = None):
        """Closed form q(z_t | z0): z_t = mu(t) z0 + std(t) eps. t scalar or (B,)."""
        tv = self._t_vec(t, z0.shape[0])
        mu, std = self.schedule.mu_std(tv)
        mu = mu.float().to(z0.device)[:, None, None]
        std = std.float().to(z0.device)[:, None, None]
        eps = torch.randn(z0.shape, generator=generator, device=z0.device) \
            if generator is None or generator.device == z0.device \
            else torch.randn(z0.shape, generator=generator).to(z0.device)
        return mu * z0 + std * eps

    # -- one network call -----------------------------------------------------
    @torch.no_grad()
    def predict_x0(self, z_t: torch.Tensor, t, x0_self_cond: Optional[torch.Tensor] = None):
        """Denoiser's estimate of z0 from z_t (the network predicts z0 directly).
        Self-conditioning input defaults to zeros, as on half of training steps."""
        z_t = z_t.to(self.device).float()
        tv = self._t_vec(t, z_t.shape[0])
        sc = torch.zeros_like(z_t) if x0_self_cond is None else x0_self_cond
        with self._autocast():
            x0 = self.score_net(x_t=z_t, time_t=tv, x_0_self_cond=sc)
        return x0.float()

    def score(self, z_t, t, x0):
        """Score implied by an x0 prediction (Tweedie): -(z_t - mu x0) / std^2."""
        tv = self._t_vec(t, z_t.shape[0])
        mu, std = self.schedule.mu_std(tv)
        mu = mu.float()[:, None, None]
        std = std.float()[:, None, None]
        return -(z_t - mu * x0) / std ** 2

    # -- reverse process ------------------------------------------------------
    @torch.no_grad()
    def denoise(self, z_t: torch.Tensor, t_start: float, steps: int,
                t_min: float = 0.05, guidance=None, ode: bool = False,
                self_cond: bool = True, return_trajectory: bool = False,
                generator: Optional[torch.Generator] = None):
        """Run their Euler reverse SDE (or ODE) from t_start down to t_min.

        Matches DiffusionTrainer.pred_embeddings + EulerDiffEqSolver: timesteps
        linspace(t_start, t_min, steps+1), self-conditioning on the previous x0.
        Their full-sampler setting is t_start=1, steps=200, t_min=0.05.

        Returns dict: "x" (final z, use for decoding, like their x_mean),
        "x0" (last x0 prediction), and optionally per-step "traj_x", "traj_x0", "t".
        """
        if guidance is not None:
            raise NotImplementedError("guidance hook reserved for later experiments")
        x = z_t.to(self.device).float()
        n = x.shape[0]
        ts = torch.linspace(t_start, t_min, steps + 1, device=self.device)
        sc = torch.zeros_like(x)
        traj_x, traj_x0 = [], []
        x_mean = x
        for i in range(steps):
            t, t_next = ts[i].expand(n), ts[i + 1].expand(n)
            x0 = self.predict_x0(x, t, sc if self_cond else None)
            score = self.score(x, t, x0)
            beta = self.schedule.beta(t).float()[:, None, None]
            dt = (t_next - t)[:, None, None]
            if ode:
                drift = -0.5 * beta * x - 0.5 * beta * score
                x_mean = x + drift * dt
                x = x_mean
            else:
                drift = -0.5 * beta * x - beta * score
                x_mean = x + drift * dt
                noise = torch.randn(x.shape, generator=generator, device=x.device) \
                    if generator is None or generator.device == x.device \
                    else torch.randn(x.shape, generator=generator).to(x.device)
                x = x_mean + beta.sqrt() * torch.sqrt(-dt) * noise
            sc = x0
            if return_trajectory:
                traj_x.append(x_mean.cpu())
                traj_x0.append(x0.cpu())
        out = {"x": x_mean, "x0": sc}
        if return_trajectory:
            out.update(traj_x=torch.stack(traj_x, 1), traj_x0=torch.stack(traj_x0, 1),
                       t=ts[:-1].cpu())
        return out

    # -- convenience ----------------------------------------------------------
    def token_index(self, tok, row: int, char_span) -> List[int]:
        """BERT token positions covering a character span in sentence `row`
        (e.g. the homograph's char_span from the dataset)."""
        s, e = char_span
        offs = tok["offset_mapping"][row].tolist()
        return [i for i, (a, b) in enumerate(offs) if b > a and a < e and b > s]