"""Unchanged PC-spectrum front end, feature augmentation, and candidate head architectures."""

from __future__ import annotations

import copy
from typing import ClassVar

import torch
from torch import nn


class PCSpectrumFrontEnd(nn.Module):
    """Exact PyTorch PC-spectrum front end matching ``03_training.TorchPCSpectrum``.

    Converts assembled ``signed_difference`` windows ``[B, T, 1964]`` into
    per-receiver log STFT power ``[B, 4, F, 32]`` and frame usability masks
    ``[B, 4, F]``, then pools across usable receivers into ``[B, F, 65]``.
    """

    representation: ClassVar[str] = "signed_difference"
    front_end: ClassVar[dict] = {
        "kind": "pc_spectrum",
        "version": 1,
        "components": 5,
        "window": 64,
        "hop": 8,
        "bins": 32,
        "minimum_tones": 0.9,
        "minimum_valid": 0.6,
        "interior": [[2, 121], [124, 243]],
        "log_floor": 1e-6,
    }
    receivers: ClassVar[int] = 4
    tones: ClassVar[int] = 245
    components: ClassVar[int] = 5
    window: ClassVar[int] = 64
    hop: ClassVar[int] = 8
    bins: ClassVar[int] = 32
    minimum_tones: ClassVar[float] = 0.9
    minimum_valid: ClassVar[float] = 0.6

    def __init__(self, features: int = 1964) -> None:
        """Initialize buffers for the 238 interior tones and 64-point Hann taper."""
        super().__init__()
        self.signal = (features - self.receivers) // 2
        if self.signal != self.receivers * self.tones:
            raise ValueError("expects 4 receivers x 245 tones (1964 features)")
        interior = torch.zeros(self.tones, dtype=torch.bool)
        interior[2:121] = True  # physical -120..-2
        interior[124:243] = True  # physical 2..120
        self.register_buffer("interior", interior)
        taper = torch.hann_window(self.window + 2, periodic=False)[1:-1]
        self.register_buffer("taper", taper)
        position = torch.arange(self.window, dtype=torch.float32)
        self.register_buffer("position", position - (self.window - 1) / 2)
        self.feature_count = 2 * self.bins + 1

    def inputs(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract masked interior values, validity flags, and usable samples ``[B, T, R]``."""
        batch, time, _ = x.shape
        size = self.signal
        shape = (batch, time, self.receivers, self.tones)
        values = x[..., :size].reshape(shape)[..., self.interior]
        valid = x[..., size : 2 * size].reshape(shape)[..., self.interior]
        usable = (valid.mean(-1) >= self.minimum_tones).float()
        return values * valid, valid, usable

    def framed(self, usable: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Unfold usable sample flags into STFT frames and validity masks."""
        present = usable.permute(0, 2, 1).unfold(2, self.window, self.hop)
        ok = present.mean(-1) >= self.minimum_valid  # [B, R, F]
        return present, ok

    @torch.no_grad()
    def spectrum(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-receiver log power ``[B, 4, F, 32]`` and masks ``[B, 4, F]``."""
        values, _, usable = self.inputs(x)
        weight = usable.permute(0, 2, 1).unsqueeze(-1)  # [B, R, T, 1]
        signal = values.permute(0, 2, 1, 3)  # [B, R, T, N]
        count = weight.sum(2, keepdim=True).clamp_min(1)
        centred = (signal - (signal * weight).sum(2, keepdim=True) / count) * weight
        covariance = centred.transpose(-1, -2) @ centred / count
        ridge = 1e-6 * torch.eye(
            covariance.shape[-1], device=x.device, dtype=covariance.dtype
        )
        axes = torch.linalg.eigh(covariance + ridge)[1][..., -self.components :]
        scores = centred @ axes  # [B, R, T, k]
        frames = scores.permute(0, 1, 3, 2).unfold(3, self.window, self.hop)
        frames = frames.permute(0, 1, 3, 2, 4)  # [B, R, F, k, W]
        present, ok = self.framed(usable)
        w = present * self.taper  # [B, R, F, W]
        total = w.sum(-1).clamp_min(1e-6)
        centre = (w * self.position).sum(-1) / total
        offset = self.position - centre.unsqueeze(-1)
        spread = (w * offset.square()).sum(-1).clamp_min(1e-6)
        wk, ok_offset = w.unsqueeze(3), offset.unsqueeze(3)
        mean = (wk * frames).sum(-1) / total.unsqueeze(-1)
        slope = (wk * ok_offset * frames).sum(-1) / spread.unsqueeze(-1)
        tapered = (frames - mean.unsqueeze(-1) - slope.unsqueeze(-1) * ok_offset) * wk
        power = torch.fft.rfft(tapered, dim=-1).abs().square().sum(3)[..., 1:]
        power = power / w.square().sum(-1).clamp_min(1e-6).unsqueeze(-1)
        return torch.log(power + 1e-6), ok

    def pool(
        self,
        logp: torch.Tensor,
        ok: torch.Tensor,
        *,
        training: bool,
        receiver_dropout: float = 0.25,
    ) -> torch.Tensor:
        """Pool per-receiver spectra ``[B, 4, F, 32]`` into ``[B, F, 65]`` features."""
        if training and receiver_dropout > 0.0:
            drop = torch.rand(ok.shape[0], ok.shape[1], 1, device=logp.device)
            ok = ok & (drop >= receiver_dropout)
        okf = ok.float().unsqueeze(-1)  # [B, R, F, 1]
        count = okf.sum(1)  # [B, F, 1]
        mean = (logp * okf).sum(1) / count.clamp_min(1)
        peak = logp.masked_fill(~ok.unsqueeze(-1), -1e4).amax(1)
        peak = torch.where(count > 0, peak, torch.zeros_like(peak))
        coverage = count / self.receivers
        return torch.cat((mean, peak, coverage), -1)

    @torch.no_grad()
    def frame_features(
        self,
        x: torch.Tensor,
        *,
        training: bool = False,
        receiver_dropout: float = 0.25,
    ) -> torch.Tensor:
        """Compute ``[B, F, 65]`` frame features directly from ``[B, T, 1964]``."""
        logp, ok = self.spectrum(x)
        return self.pool(logp, ok, training=training, receiver_dropout=receiver_dropout)


def augment_features(
    features: torch.Tensor,
    *,
    time_shift_max: int = 3,
    freq_mask_max: int = 4,
    time_mask_max: int = 8,
    noise_std: float = 0.05,
    prob: float = 0.5,
) -> torch.Tensor:
    """Apply SpecAugment, mild time shift, and jitter to ``[B, F, 65]`` training features.

    Channels ``0:64`` (32 mean + 32 max log-power bins) are augmented while
    channel ``64`` (receiver coverage) is kept untouched.
    """
    batch, frames, width = features.shape
    if width != 65:
        raise ValueError(f"Expected 65 features per frame, got {width}")
    out = features.clone()
    device = out.device
    spec = out[..., :64]
    cov = out[..., 64:]

    # 1. Random circular/clamped edge time shift (-3..+3 frames)
    if time_shift_max > 0:
        apply_shift = torch.rand(batch, device=device) < prob
        shifts = torch.randint(
            -time_shift_max, time_shift_max + 1, (batch,), device=device
        )
        shifts = torch.where(apply_shift, shifts, torch.zeros_like(shifts))
        if torch.any(shifts != 0):
            base_idx = torch.arange(frames, device=device)[None, :] - shifts[:, None]
            clamped_idx = base_idx.clamp(0, frames - 1)
            out = torch.gather(out, 1, clamped_idx.unsqueeze(-1).expand(-1, -1, width))
            spec = out[..., :64]
            cov = out[..., 64:]

    # Per-window channel mean computed over valid frames (coverage > 0)
    valid_frames = (cov > 0).float()
    denom = valid_frames.sum(dim=1, keepdim=True).clamp_min(1.0)
    chan_mean = (spec * valid_frames).sum(dim=1, keepdim=True) / denom

    # 2. Frequency masking (same band on mean 0:32 and max 32:64)
    if freq_mask_max > 0:
        apply_f = torch.rand(batch, device=device) < prob
        widths = torch.randint(1, freq_mask_max + 1, (batch,), device=device)
        starts = (
            torch.rand(batch, device=device) * (32 - widths).clamp_min(1).float()
        ).long()
        bins = torch.arange(32, device=device)[None, :]
        f_mask = (
            apply_f[:, None]
            & (bins >= starts[:, None])
            & (bins < (starts + widths)[:, None])
        )
        f_mask_64 = torch.cat((f_mask, f_mask), dim=1).unsqueeze(1)  # [B, 1, 64]
        spec = torch.where(f_mask_64, chan_mean, spec)

    # 3. Time masking (1 span of 1..8 frames)
    if time_mask_max > 0:
        apply_t = torch.rand(batch, device=device) < prob
        t_widths = torch.randint(1, time_mask_max + 1, (batch,), device=device)
        t_starts = (
            torch.rand(batch, device=device) * (frames - t_widths).clamp_min(1).float()
        ).long()
        t_idx = torch.arange(frames, device=device)[None, :]
        t_mask = (
            apply_t[:, None]
            & (t_idx >= t_starts[:, None])
            & (t_idx < (t_starts + t_widths)[:, None])
        ).unsqueeze(-1)  # [B, F, 1]
        spec = torch.where(t_mask, chan_mean, spec)

    # 4. Mild additive Gaussian jitter on valid spectral entries
    if noise_std > 0:
        apply_n = (torch.rand(batch, 1, 1, device=device) < prob).float()
        noise = torch.randn_like(spec) * noise_std * apply_n * valid_frames
        spec = spec + noise

    # Keep zero-coverage frames strictly zeroed in channels 0:64
    spec = spec * valid_frames
    return torch.cat((spec, cov), dim=-1)


class GatedAttentionPool(nn.Module):
    """Gated attention pooling returning weighted mean and std over time."""

    def __init__(self, channels: int, attn_dim: int | None = None) -> None:
        """Initialize attention scoring projections."""
        super().__init__()
        inner = attn_dim or max(channels // 2, 16)
        self.proj = nn.Linear(channels, inner)
        self.score = nn.Linear(inner, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``[B, F, C]`` into weighted mean ``[B, C]`` and std ``[B, C]``."""
        weights = torch.softmax(
            self.score(torch.tanh(self.proj(x))), dim=1
        )  # [B, F, 1]
        mean = (weights * x).sum(dim=1)
        var = (weights * (x - mean.unsqueeze(1)).square()).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return mean, std


class PCSpecGRUHead(nn.Module):
    """Baseline single-layer GRU head matching ``03_training.TorchPCSpectrum``."""

    def __init__(self, feature_count: int = 65, hidden: int = 64) -> None:
        """Initialize BatchNorm1d, GRU, and linear classification head."""
        super().__init__()
        self.norm = nn.BatchNorm1d(feature_count)
        self.rnn = nn.GRU(feature_count, hidden, batch_first=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map ``[B, F, 65]`` frame features to ``[B]`` fall logits."""
        normed = self.norm(features.transpose(1, 2)).transpose(1, 2)
        output, _ = self.rnn(normed)
        return self.head(torch.cat((output[:, -1], output.amax(1)), -1)).flatten()

    def export_head(self) -> nn.Module:
        """Fold BatchNorm1d into the GRU input weights for clean ONNX export."""
        return _FoldedPCSpecGRUHead(self).eval()


class _FoldedPCSpecGRUHead(nn.Module):
    """Inference-only GRU head with BatchNorm folded into ``weight_ih_l0``."""

    def __init__(self, model: PCSpecGRUHead) -> None:
        super().__init__()
        norm = model.norm
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        shift = norm.bias - norm.running_mean * scale
        self.rnn = copy.deepcopy(model.rnn)
        with torch.no_grad():
            weight = self.rnn.weight_ih_l0
            self.rnn.bias_ih_l0 += weight @ shift
            weight *= scale
        self.head = copy.deepcopy(model.head)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(features)
        return self.head(torch.cat((output[:, -1], output.amax(1)), -1)).flatten()


class PCSpecBiGRUAttnHead(nn.Module):
    """Bidirectional GRU with gated attention mean/std + final state pooling."""

    def __init__(
        self,
        feature_count: int = 65,
        hidden: int = 48,
        in_dropout: float = 0.15,
        head_dropout: float = 0.25,
    ) -> None:
        """Initialize input norm, BiGRU, gated attention, and regularized head."""
        super().__init__()
        self.norm = nn.BatchNorm1d(feature_count)
        self.in_drop = nn.Dropout(in_dropout)
        self.rnn = nn.GRU(feature_count, hidden, batch_first=True, bidirectional=True)
        width = 2 * hidden
        self.attn = GatedAttentionPool(width, hidden)
        self.out_norm = nn.LayerNorm(3 * width)
        self.out_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(3 * width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map ``[B, F, 65]`` frame features to ``[B]`` fall logits."""
        x = self.norm(features.transpose(1, 2)).transpose(1, 2)
        x = self.in_drop(x)
        seq, _ = self.rnn(x)
        attn_mean, attn_std = self.attn(seq)
        pooled = torch.cat((attn_mean, attn_std, seq[:, -1, :]), dim=-1)
        pooled = self.out_drop(self.out_norm(pooled))
        return self.head(pooled).flatten()

    def export_head(self) -> nn.Module:
        """Return an evaluation copy ready for ONNX export."""
        return copy.deepcopy(self).eval()


class PCSpecCRNNAttnHead(nn.Module):
    """Multi-scale 1D-CNN + BiGRU + gated attention head."""

    def __init__(
        self,
        feature_count: int = 65,
        conv_channels: int = 64,
        hidden: int = 48,
        dropout: float = 0.15,
        head_dropout: float = 0.25,
    ) -> None:
        """Initialize multi-scale temporal front convolutions, BiGRU, and attention head."""
        super().__init__()
        half = conv_channels // 2
        self.in_norm = nn.BatchNorm1d(feature_count)
        self.branch3 = nn.Conv1d(feature_count, half, kernel_size=3, padding=1)
        self.branch5 = nn.Conv1d(feature_count, half, kernel_size=5, padding=2)
        self.conv_norm1 = nn.BatchNorm1d(conv_channels)
        self.conv_drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
        self.conv_norm2 = nn.BatchNorm1d(conv_channels)
        self.act = nn.GELU()
        self.rnn = nn.GRU(conv_channels, hidden, batch_first=True, bidirectional=True)
        width = 2 * hidden
        self.attn = GatedAttentionPool(width, hidden)
        self.out_norm = nn.LayerNorm(3 * width)
        self.out_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(3 * width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map ``[B, F, 65]`` frame features to ``[B]`` fall logits."""
        x = self.in_norm(features.transpose(1, 2))
        h = torch.cat((self.branch3(x), self.branch5(x)), dim=1)
        h = self.conv_drop(self.act(self.conv_norm1(h)))
        h = self.act(self.conv_norm2(self.conv2(h)) + h)
        seq, _ = self.rnn(h.transpose(1, 2))
        attn_mean, attn_std = self.attn(seq)
        pooled = torch.cat((attn_mean, attn_std, seq[:, -1, :]), dim=-1)
        pooled = self.out_drop(self.out_norm(pooled))
        return self.head(pooled).flatten()

    def export_head(self) -> nn.Module:
        """Return an evaluation copy ready for ONNX export."""
        return copy.deepcopy(self).eval()


class _SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D temporal features."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        inner = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, inner)
        self.fc2 = nn.Linear(inner, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.sigmoid(self.fc2(self.act(self.fc1(x.mean(dim=-1)))))
        return x * scale.unsqueeze(-1)


class _DilatedSEResBlock(nn.Module):
    """Dilated residual Conv1D block with BatchNorm, GELU, Dropout, and SE gate."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.norm2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.se = _SEBlock1d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv1(x))))
        h = self.se(self.norm2(self.conv2(h)))
        return self.act(x + h)


class PCSpecMSTCNAttnHead(nn.Module):
    """Multi-scale dilated TCN with Squeeze-and-Excitation and gated attention."""

    def __init__(
        self,
        feature_count: int = 65,
        channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        dropout: float = 0.15,
        head_dropout: float = 0.25,
    ) -> None:
        """Initialize stem, dilated SE-TCN stack, and multi-statistic attention head."""
        super().__init__()
        self.in_norm = nn.BatchNorm1d(feature_count)
        self.stem = nn.Conv1d(feature_count, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_DilatedSEResBlock(channels, d, dropout=dropout) for d in dilations]
        )
        self.attn = GatedAttentionPool(channels, channels // 2)
        self.out_norm = nn.LayerNorm(3 * channels)
        self.out_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(3 * channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map ``[B, F, 65]`` frame features to ``[B]`` fall logits."""
        x = self.stem(self.in_norm(features.transpose(1, 2)))
        for block in self.blocks:
            x = block(x)
        seq = x.transpose(1, 2)  # [B, F, C]
        attn_mean, attn_std = self.attn(seq)
        peak = seq.amax(dim=1)
        pooled = torch.cat((attn_mean, attn_std, peak), dim=-1)
        pooled = self.out_drop(self.out_norm(pooled))
        return self.head(pooled).flatten()

    def export_head(self) -> nn.Module:
        """Return an evaluation copy ready for ONNX export."""
        return copy.deepcopy(self).eval()


CANDIDATE_MODELS: dict[str, dict] = {
    "M0_baseline_gru": {
        "factory": lambda: PCSpecGRUHead(65, 64),
        "recipe": "baseline",
        "description": "Baseline PCSpec GRU(64) + Adam + weighted BCE",
    },
    "M1_pcspec_gru_reg": {
        "factory": lambda: PCSpecGRUHead(65, 64),
        "recipe": "upgraded",
        "description": "Baseline GRU(64) + AdamW/Cosine/SpecAugment/Focal-HN/EMA",
    },
    "M2_bigru_attn": {
        "factory": lambda: PCSpecBiGRUAttnHead(65, 48),
        "recipe": "upgraded",
        "description": "BiGRU(48) + Gated Attn(mean+std+last) + upgraded recipe",
    },
    "M3_crnn_attn": {
        "factory": lambda: PCSpecCRNNAttnHead(65, 64, 48),
        "recipe": "upgraded",
        "description": "Multi-scale Conv1D(k=3,5) + BiGRU(48) + Gated Attn + upgraded recipe",
    },
    "M4_mstcn_attn": {
        "factory": lambda: PCSpecMSTCNAttnHead(65, 64),
        "recipe": "upgraded",
        "description": "Dilated SE-TCN(d=1..16) + Gated Attn + upgraded recipe",
    },
}


def build_head(name: str) -> nn.Module:
    """Instantiate one candidate head architecture by registered key."""
    if name not in CANDIDATE_MODELS:
        raise KeyError(f"Unknown candidate model {name!r}")
    return CANDIDATE_MODELS[name]["factory"]()


def count_parameters(module: nn.Module) -> int:
    """Return total trainable parameter count for a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
