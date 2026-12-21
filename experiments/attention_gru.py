"""Verbatim Lightweight Attention-GRU (Kang, Kim & Toh, 2025, Sensors 25(5):1547).

Implements the single-layer GRU (128 units) + Self-Attention (dim 32) + Linear
classifier with magnitude weight pruning (s=0.9, k=0.7) and data augmentation
(Gaussian noise variance 1e-4, temporal shifting +-10, MixUp alpha=1.0) directly
following the official repository (``harikang/prunedAttentionGRU``) without
architectural modification, plugged downstream of the unchanged FallDeFi-adapted
``pc_spectrum`` front end (``[B, 83, 65]``).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import Parameter


class MaskedLinear(nn.Module):
    """Linear layer with a non-trainable binary pruning mask (Kang et al., 2025)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_check = bias
        self.weight = Parameter(torch.empty(out_features, in_features))
        self.register_buffer("mask", torch.ones(out_features, in_features))
        if bias:
            self.bias = Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_check and self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        self.mask.fill_(1.0)

    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)

    def prune(self, threshold: float, k: float) -> bool:
        """Zero weights with |w| < threshold if at least ratio ``k`` stay nonzero."""
        tensor = self.weight.detach().cpu().numpy()
        mask = self.mask.detach().cpu().numpy()
        new_mask = np.where(np.abs(tensor) < threshold, 0.0, mask).astype(np.float32)
        nz_count = int(np.count_nonzero(new_mask))
        total = self.in_features * self.out_features
        if k <= nz_count / total:
            self.weight.data.copy_(
                torch.from_numpy((tensor * new_mask).astype(np.float32)).to(
                    self.weight.device
                )
            )
            self.mask.copy_(torch.from_numpy(new_mask).to(self.mask.device))
            return True
        return False


def _custom_gru_recurrence(
    x_z: torch.Tensor,
    x_r: torch.Tensor,
    x_n: torch.Tensor,
    wh_zr: torch.Tensor,
    wh_n: torch.Tensor,
    hx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact recurrence for ``CustomGRU`` (linear_before_reset=0)."""
    seq_len = x_z.size(0)
    outputs = []
    for t in range(seq_len):
        h_zr = F.linear(hx, wh_zr)
        hz, hr = h_zr.chunk(2, dim=-1)
        z_t = torch.sigmoid(x_z[t] + hz)
        r_t = torch.sigmoid(x_r[t] + hr)
        n_t = torch.tanh(x_n[t] + F.linear(r_t * hx, wh_n))
        hx = (1.0 - z_t) * n_t + z_t * hx
        outputs.append(hx)
    return torch.stack(outputs, dim=0), hx


class CustomGRU(nn.Module):
    """Single-layer prunable GRU matching ``prunedGRU.CustomGRU`` verbatim."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        bias: bool = True,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first

        self.update_gate = MaskedLinear(
            input_size + hidden_size, hidden_size, bias=bias
        )
        self.reset_gate = MaskedLinear(
            input_size + hidden_size, hidden_size, bias=bias
        )
        self.new_memory = MaskedLinear(
            input_size + hidden_size, hidden_size, bias=bias
        )

    def forward(
        self, x: torch.Tensor, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch_first:
            x = x.transpose(0, 1)  # [T, B, F]

        _seq_len, batch_size, _ = x.size()
        if hx is None:
            hx = torch.zeros(
                batch_size, self.hidden_size, device=x.device, dtype=x.dtype
            )

        # Pre-project input terms across all timesteps in one fused GEMM
        # (100% mathematically identical to per-step update/reset/new_memory)
        D = self.input_size
        wz = self.update_gate.effective_weight()
        wr = self.reset_gate.effective_weight()
        wn = self.new_memory.effective_weight()

        w_x = torch.cat((wz[:, :D], wr[:, :D], wn[:, :D]), dim=0)
        b_all = (
            torch.cat(
                (self.update_gate.bias, self.reset_gate.bias, self.new_memory.bias),
                dim=0,
            )
            if self.update_gate.bias is not None
            else None
        )
        x_proj = F.linear(x, w_x, b_all)  # [T, B, 3H]
        x_z, x_r, x_n = x_proj.chunk(3, dim=-1)

        wh_zr = torch.cat((wz[:, D:], wr[:, D:]), dim=0)  # [2H, H]
        wh_n = wn[:, D:]  # [H, H]

        output, hx = _custom_gru_recurrence(x_z, x_r, x_n, wh_zr, wh_n, hx)
        if self.batch_first:
            output = output.transpose(0, 1)
        return output, hx.unsqueeze(0)


class MaskedAttention(nn.Module):
    """Temporal self-attention module matching ``MaskedAttention.py`` verbatim."""

    def __init__(self, hidden_dim: int = 128, attention_dim: int = 32) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        self.query = MaskedLinear(hidden_dim, attention_dim, bias=True)
        self.key = MaskedLinear(hidden_dim, attention_dim, bias=True)
        self.value = MaskedLinear(hidden_dim, attention_dim, bias=True)
        self.context_vector = MaskedLinear(attention_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)
        attn_scores = self.context_vector(torch.tanh(q + k)).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = (v * attn_weights.unsqueeze(-1)).sum(dim=1)
        return context


class LightweightAttentionGRU(nn.Module):
    """Lightweight Attention-GRU classifier (Kang, Kim & Toh, 2025) as-is.

    Includes non-trainable training-fold channel standardization buffers
    (``StandardScaler`` per Kang et al., Section 4.4.1) folded directly into
    the model so raw ``[B, 83, 65]`` features from the Rust ``PcSpectrumFrontEnd``
    can be scored identically in PyTorch and ONNX Runtime.
    """

    def __init__(
        self,
        input_dim: int = 65,
        hidden_dim: int = 128,
        attention_dim: int = 32,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        self.output_dim = output_dim

        self.register_buffer("scaler_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("scaler_std", torch.ones(input_dim, dtype=torch.float32))

        self.gru = CustomGRU(input_dim, hidden_dim, bias=True, batch_first=True)
        self.attention = MaskedAttention(hidden_dim, attention_dim)
        self.fc = MaskedLinear(attention_dim, output_dim, bias=True)

    def set_scaler(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Set non-trainable channel standardization statistics from training split."""
        self.scaler_mean.copy_(mean.to(self.scaler_mean.device, dtype=torch.float32))
        self.scaler_std.copy_(
            std.clamp_min(1e-6).to(self.scaler_std.device, dtype=torch.float32)
        )

    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.scaler_mean) / self.scaler_std

    def forward_standardized(self, x_std: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x_std)
        context = self.attention(gru_out)
        out = self.fc(context)
        return out.squeeze(-1) if self.output_dim == 1 else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_standardized(self.standardize(x))

    def prune_by_std(self, s: float = 0.9, k: float = 0.7) -> dict[str, Any]:
        """Apply Kang et al. (2025) Table 9 std-based magnitude weight pruning."""
        layer_stats: dict[str, dict[str, float | int]] = {}
        for name, module in self.named_modules():
            if isinstance(module, MaskedLinear):
                w = module.weight.detach().abs().cpu().numpy()
                threshold = float(np.std(w) * s)
                iters = 0
                if threshold > 0.0:
                    while not module.prune(threshold, k) and iters < 2000:
                        threshold *= 0.99
                        iters += 1
                nz = int(torch.count_nonzero(module.mask).item())
                tot = int(module.mask.numel())
                layer_stats[name] = {
                    "threshold": threshold,
                    "nonzero": nz,
                    "total": tot,
                    "sparsity": 1.0 - (nz / tot),
                }
        return layer_stats

    def enforce_masks(self) -> None:
        """Zero out pruned weight entries in-place after an optimizer step."""
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, MaskedLinear):
                    module.weight.mul_(module.mask)

    def parameter_stats(self) -> dict[str, int | float]:
        """Count total learnable parameters vs active nonzero parameters."""
        total = 0
        nonzero = 0
        for module in self.modules():
            if isinstance(module, MaskedLinear):
                eff = module.effective_weight().detach()
                total += eff.numel()
                nonzero += int(torch.count_nonzero(eff).item())
                if module.bias is not None:
                    total += module.bias.numel()
                    nonzero += int(torch.count_nonzero(module.bias.detach()).item())
        return {
            "total_params": total,
            "nonzero_params": nonzero,
            "pruned_params": total - nonzero,
            "sparsity": 1.0 - (nonzero / total) if total > 0 else 0.0,
        }

    def estimate_flops(self, seq_len: int = 83) -> dict[str, float]:
        """Estimate forward MACs and FLOPs (2 * MACs) for batch=1."""
        # 1. GRU: 3 gates * seq_len * (input_dim + hidden_dim) * hidden_dim
        gru_macs = 3 * seq_len * (self.input_dim + self.hidden_dim) * self.hidden_dim
        # 2. Attention: Q, K, V projections + context_vector + weighted sum
        attn_proj_macs = 3 * seq_len * self.hidden_dim * self.attention_dim
        attn_score_macs = seq_len * self.attention_dim * 1
        attn_pool_macs = seq_len * self.attention_dim
        # 3. Linear head
        fc_macs = self.attention_dim * self.output_dim
        total_macs = (
            gru_macs + attn_proj_macs + attn_score_macs + attn_pool_macs + fc_macs
        )
        total_flops = 2 * total_macs
        return {
            "macs": float(total_macs),
            "flops": float(total_flops),
            "gflops": float(total_flops / 1e9),
            "mflops": float(total_flops / 1e6),
        }


def fit_channel_scaler(
    features: torch.Tensor,
    *,
    spectral_channels: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-channel mean/std strictly on training ``[N, T, 65]`` features.

    Standardizes spectral channels ``0:64`` over valid frames (coverage > 0)
    while leaving channel ``64`` (receiver coverage in ``[0, 1]``) unchanged
    (mean=0, std=1) so missing-frame boundaries remain exact.
    """
    width = features.shape[-1]
    mean = torch.zeros(width, dtype=torch.float32, device=features.device)
    std = torch.ones(width, dtype=torch.float32, device=features.device)

    spec = features[..., :spectral_channels]
    cov = features[..., spectral_channels:]
    valid = (cov > 0).float()  # [N, T, 1]
    denom = valid.sum(dim=(0, 1)).clamp_min(1.0)
    ch_mean = (spec * valid).sum(dim=(0, 1)) / denom
    ch_var = ((spec - ch_mean).square() * valid).sum(dim=(0, 1)) / denom
    ch_std = torch.sqrt(ch_var.clamp_min(1e-6))

    mean[:spectral_channels] = ch_mean
    std[:spectral_channels] = ch_std
    return mean, std


def augment_kang2025(
    x_std: torch.Tensor,
    *,
    noise_var: float = 0.0001,
    shift_max: int = 10,
    spectral_channels: int = 64,
) -> torch.Tensor:
    """Apply Kang et al. (2025) temporal shifting (+-10) and Gaussian noise (var=1e-4).

    Operates on already standardized ``[B, T, 65]`` batches during training.
    Spectral channels ``0:64`` receive multiplicative Gaussian noise
    ``x + x * N(0, sigma^2)`` (Section 4.4.1, Table 10) on valid frames while
    temporal circular shifting (Section 4.4.2, Table 12) shifts full frames.
    """
    batch, frames, width = x_std.shape
    device = x_std.device
    out = x_std.clone()

    # 1. Temporal circular shifting in [-shift_max, +shift_max] (Table 12: n=10)
    if shift_max > 0:
        shifts = torch.randint(-shift_max, shift_max + 1, (batch,), device=device)
        base_idx = (torch.arange(frames, device=device)[None, :] - shifts[:, None]) % frames
        out = torch.gather(out, 1, base_idx.unsqueeze(-1).expand(-1, -1, width))

    # 2. Multiplicative Gaussian noise: x_tilde = x + x * N(0, 1e-4) (Section 4.4.1)
    if noise_var > 0.0:
        sigma = math.sqrt(noise_var)
        spec = out[..., :spectral_channels]
        cov = out[..., spectral_channels:]
        valid = (cov > 0).float()
        noise = torch.randn_like(spec) * sigma
        spec = spec + spec * noise * valid
        out = torch.cat((spec, cov), dim=-1)

    return out


def export_attention_gru_to_onnx(
    model: LightweightAttentionGRU,
    onnx_path: Path,
    *,
    seq_len: int = 83,
    opset: int = 18,
) -> Path:
    """Export ``LightweightAttentionGRU`` to a compact native-GRU ONNX opset-18 graph.

    Packs the pruned ``CustomGRU`` effective weights directly into a single ONNX
    ``GRU`` operator (``linear_before_reset=0``, gate order ``[z, r, h]``), which
    is mathematically identical to ``CustomGRU`` while avoiding 83-step loop
    unrolling and staying compatible with both CPU and WebGPU ORT backends.
    """
    m = copy.deepcopy(model).cpu().eval()
    D = m.input_dim
    H = m.hidden_dim
    assert m.output_dim == 1, "Binary fall_logit export expects output_dim == 1"

    def _eff(lin: MaskedLinear) -> tuple[np.ndarray, np.ndarray]:
        w = lin.effective_weight().detach().cpu().numpy().astype(np.float32)
        b = (
            lin.bias.detach().cpu().numpy().astype(np.float32)
            if lin.bias is not None
            else np.zeros(lin.out_features, dtype=np.float32)
        )
        return w, b

    wz, bz = _eff(m.gru.update_gate)  # [H, D+H]
    wr, br = _eff(m.gru.reset_gate)
    wn, bn = _eff(m.gru.new_memory)

    # Split [H, D+H] into input weights W [H, D] and recurrent weights R [H, H]
    W_all = np.concatenate([wz[:, :D], wr[:, :D], wn[:, :D]], axis=0)[None, :, :]  # [1, 3H, D]
    R_all = np.concatenate([wz[:, D:], wr[:, D:], wn[:, D:]], axis=0)[None, :, :]  # [1, 3H, H]
    B_all = np.concatenate(
        [bz, br, bn, np.zeros(3 * H, dtype=np.float32)], axis=0
    )[None, :]  # [1, 6H]

    wq, bq = _eff(m.attention.query)
    wk, bk = _eff(m.attention.key)
    wv, bv = _eff(m.attention.value)
    wc, _ = _eff(m.attention.context_vector)  # [1, A]
    wfc, bfc = _eff(m.fc)  # [1, A], [1]

    scaler_mean = m.scaler_mean.detach().cpu().numpy().astype(np.float32)
    scaler_std = m.scaler_std.detach().cpu().numpy().astype(np.float32)

    initializers = [
        numpy_helper.from_array(scaler_mean, "scaler_mean"),
        numpy_helper.from_array(scaler_std, "scaler_std"),
        numpy_helper.from_array(W_all, "gru_W"),
        numpy_helper.from_array(R_all, "gru_R"),
        numpy_helper.from_array(B_all, "gru_B"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis_1"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "axis_neg1"),
        numpy_helper.from_array(wq.T.copy(), "attn_wq_t"),
        numpy_helper.from_array(bq, "attn_bq"),
        numpy_helper.from_array(wk.T.copy(), "attn_wk_t"),
        numpy_helper.from_array(bk, "attn_bk"),
        numpy_helper.from_array(wv.T.copy(), "attn_wv_t"),
        numpy_helper.from_array(bv, "attn_bv"),
        numpy_helper.from_array(wc.T.copy(), "attn_wc_t"),  # [A, 1]
        numpy_helper.from_array(wfc.T.copy(), "fc_w_t"),  # [A, 1]
        numpy_helper.from_array(bfc, "fc_b"),  # [1]
    ]

    nodes = [
        # Input standardization: (input - mean) / std
        helper.make_node("Sub", ["input", "scaler_mean"], ["x_centered"]),
        helper.make_node("Div", ["x_centered", "scaler_std"], ["x_std"]),
        # [B, T, D] -> [T, B, D] for ONNX GRU
        helper.make_node("Transpose", ["x_std"], ["x_tbd"], perm=[1, 0, 2]),
        helper.make_node(
            "GRU",
            ["x_tbd", "gru_W", "gru_R", "gru_B"],
            ["gru_y", "gru_yh"],
            hidden_size=H,
            linear_before_reset=0,
        ),
        # gru_y: [T, 1, B, H] -> [T, B, H] -> [B, T, H]
        helper.make_node("Squeeze", ["gru_y", "axis_1"], ["gru_tbh"]),
        helper.make_node("Transpose", ["gru_tbh"], ["gru_bth"], perm=[1, 0, 2]),
        # Self-Attention (Kang et al., MaskedAttention.py)
        helper.make_node("MatMul", ["gru_bth", "attn_wq_t"], ["q_mm"]),
        helper.make_node("Add", ["q_mm", "attn_bq"], ["q"]),
        helper.make_node("MatMul", ["gru_bth", "attn_wk_t"], ["k_mm"]),
        helper.make_node("Add", ["k_mm", "attn_bk"], ["k"]),
        helper.make_node("MatMul", ["gru_bth", "attn_wv_t"], ["v_mm"]),
        helper.make_node("Add", ["v_mm", "attn_bv"], ["v"]),
        helper.make_node("Add", ["q", "k"], ["qk_sum"]),
        helper.make_node("Tanh", ["qk_sum"], ["qk_tanh"]),
        helper.make_node("MatMul", ["qk_tanh", "attn_wc_t"], ["scores_3d"]),
        helper.make_node("Squeeze", ["scores_3d", "axis_neg1"], ["scores_2d"]),
        helper.make_node("Softmax", ["scores_2d"], ["weights_2d"], axis=-1),
        helper.make_node("Unsqueeze", ["weights_2d", "axis_neg1"], ["weights_3d"]),
        helper.make_node("Mul", ["v", "weights_3d"], ["weighted_v"]),
        helper.make_node(
            "ReduceSum", ["weighted_v", "axis_1"], ["context"], keepdims=0
        ),
        # Classification linear head: [B, A] -> [B, 1] -> [B]
        helper.make_node("MatMul", ["context", "fc_w_t"], ["logit_2d_mm"]),
        helper.make_node("Add", ["logit_2d_mm", "fc_b"], ["logit_2d"]),
        helper.make_node("Squeeze", ["logit_2d", "axis_neg1"], ["fall_logit"]),
    ]

    graph = helper.make_graph(
        nodes,
        "LightweightAttentionGRU_Kang2025",
        inputs=[
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT, ["batch", seq_len, D]
            )
        ],
        outputs=[
            helper.make_tensor_value_info("fall_logit", TensorProto.FLOAT, ["batch"])
        ],
        initializer=initializers,
    )
    onnx_model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)]
    )
    onnx_model.ir_version = 10
    onnx.checker.check_model(onnx_model)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(onnx_path))
    return onnx_path
