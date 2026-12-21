"""
Native PyTorch LoRA injection & exact algebraic weight merging for Diffusion-Planner's DiT Decoder.

Key design choices:
  1. Strictly freezes `Encoder` AND `RouteEncoder` (hoisted into `encoder.onnx` in P1),
     so `encoder.onnx` is 100% bit-reused and only `dit_denoiser.onnx` is re-exported.
  2. Supports both `nn.Linear` (`LoRALinear`) and PyTorch's fused `nn.MultiheadAttention`
     (`LoRAMultiheadAttention` with separate Q/K/V low-rank adapters on `in_proj_weight`
     slices `[0:D]`, `[D:2D]`, `[2D:3D]` + `out_proj`).
  3. Zero-initializes all `B` matrices so step-0 predictions match pretrained `model.pth`
     bit-for-bit.
  4. `merge_and_unload_dit_lora(model)` folds all adapters algebraically back into the
     original `nn.Linear` / `nn.MultiheadAttention` layers:
         W_merged = W_0 + (alpha / r) * (B @ A)
     producing a standard Diffusion_Planner architecture with 0 extra ONNX ops and
     +0.00 ms runtime latency overhead.
"""

from dataclasses import asdict, dataclass
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_attn: bool = True
    target_cross_attn: bool = True
    target_mlp: bool = False
    target_final_layer: bool = True
    target_adaln: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "LoRAConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        assert isinstance(base_linear, nn.Linear)
        self.base_linear = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Freeze base weights
        for p in self.base_linear.parameters():
            p.requires_grad = False

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_to_base(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base_linear.weight.add_(delta.to(dtype=self.base_linear.weight.dtype))
        return self.base_linear


class LoRAMultiheadAttention(nn.Module):
    """
    Drop-in LoRA wrapper around a frozen PyTorch nn.MultiheadAttention (same embed_dim for Q/K/V).
    Injects independent low-rank adapters into Q, K, V slices of `in_proj_weight` and into `out_proj`.
    """

    def __init__(self, base_mha: nn.MultiheadAttention, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        assert isinstance(base_mha, nn.MultiheadAttention)
        assert base_mha._qkv_same_embed_dim, "LoRAMultiheadAttention requires _qkv_same_embed_dim=True"
        assert base_mha.in_proj_weight is not None

        self.base_mha = base_mha
        self.embed_dim = base_mha.embed_dim
        self.num_heads = base_mha.num_heads
        self.batch_first = base_mha.batch_first
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_dropout_p = float(dropout)

        for p in self.base_mha.parameters():
            p.requires_grad = False

        D = self.embed_dim
        device = base_mha.in_proj_weight.device
        dtype = base_mha.in_proj_weight.dtype

        # Independent Q, K, V, Out adapters (B zero-initialized -> exact identity at step 0)
        self.lora_A_q = nn.Parameter(torch.empty((self.r, D), device=device, dtype=dtype))
        self.lora_B_q = nn.Parameter(torch.zeros((D, self.r), device=device, dtype=dtype))
        self.lora_A_k = nn.Parameter(torch.empty((self.r, D), device=device, dtype=dtype))
        self.lora_B_k = nn.Parameter(torch.zeros((D, self.r), device=device, dtype=dtype))
        self.lora_A_v = nn.Parameter(torch.empty((self.r, D), device=device, dtype=dtype))
        self.lora_B_v = nn.Parameter(torch.zeros((D, self.r), device=device, dtype=dtype))
        self.lora_A_o = nn.Parameter(torch.empty((self.r, D), device=device, dtype=dtype))
        self.lora_B_o = nn.Parameter(torch.zeros((D, self.r), device=device, dtype=dtype))

        for a in (self.lora_A_q, self.lora_A_k, self.lora_A_v, self.lora_A_o):
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def _effective_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.lora_dropout_p > 0.0:
            aq = F.dropout(self.lora_A_q, p=self.lora_dropout_p, training=True)
            ak = F.dropout(self.lora_A_k, p=self.lora_dropout_p, training=True)
            av = F.dropout(self.lora_A_v, p=self.lora_dropout_p, training=True)
            ao = F.dropout(self.lora_A_o, p=self.lora_dropout_p, training=True)
        else:
            aq, ak, av, ao = self.lora_A_q, self.lora_A_k, self.lora_A_v, self.lora_A_o

        dq = (self.lora_B_q @ aq) * self.scaling
        dk = (self.lora_B_k @ ak) * self.scaling
        dv = (self.lora_B_v @ av) * self.scaling
        do = (self.lora_B_o @ ao) * self.scaling

        eff_in_proj = self.base_mha.in_proj_weight + torch.cat([dq, dk, dv], dim=0)
        eff_out_proj = self.base_mha.out_proj.weight + do
        return eff_in_proj, eff_out_proj

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            query = query.transpose(1, 0)
            key = key.transpose(1, 0)
            value = value.transpose(1, 0)

        eff_in_proj, eff_out_proj = self._effective_weights()

        attn_output, attn_output_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            self.embed_dim,
            self.num_heads,
            eff_in_proj,
            self.base_mha.in_proj_bias,
            self.base_mha.bias_k,
            self.base_mha.bias_v,
            self.base_mha.add_zero_attn,
            self.base_mha.dropout,
            eff_out_proj,
            self.base_mha.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

        if self.batch_first and is_batched:
            return attn_output.transpose(1, 0), attn_output_weights
        return attn_output, attn_output_weights

    @torch.no_grad()
    def merge_to_base(self) -> nn.MultiheadAttention:
        D = self.embed_dim
        dq = (self.lora_B_q @ self.lora_A_q) * self.scaling
        dk = (self.lora_B_k @ self.lora_A_k) * self.scaling
        dv = (self.lora_B_v @ self.lora_A_v) * self.scaling
        do = (self.lora_B_o @ self.lora_A_o) * self.scaling

        self.base_mha.in_proj_weight[0:D].add_(dq.to(dtype=self.base_mha.in_proj_weight.dtype))
        self.base_mha.in_proj_weight[D : 2 * D].add_(dk.to(dtype=self.base_mha.in_proj_weight.dtype))
        self.base_mha.in_proj_weight[2 * D : 3 * D].add_(dv.to(dtype=self.base_mha.in_proj_weight.dtype))
        self.base_mha.out_proj.weight.add_(do.to(dtype=self.base_mha.out_proj.weight.dtype))
        return self.base_mha


def inject_dit_lora(model: nn.Module, cfg: LoRAConfig) -> nn.Module:
    """
    Freeze the entire Diffusion_Planner (Encoder, RouteEncoder, TimestepEmbedder, DiT base)
    and inject trainable LoRA modules into DiT Decoder layers specified by `cfg`.
    """
    was_training = model.training
    for p in model.parameters():
        p.requires_grad = False

    dit = model.decoder.decoder.dit

    for block in dit.blocks:
        if cfg.target_attn and isinstance(block.attn, nn.MultiheadAttention):
            block.attn = LoRAMultiheadAttention(block.attn, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
        if cfg.target_cross_attn and isinstance(block.cross_attn, nn.MultiheadAttention):
            block.cross_attn = LoRAMultiheadAttention(block.cross_attn, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
        if cfg.target_mlp:
            if isinstance(block.mlp1.fc1, nn.Linear):
                block.mlp1.fc1 = LoRALinear(block.mlp1.fc1, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
            if isinstance(block.mlp1.fc2, nn.Linear):
                block.mlp1.fc2 = LoRALinear(block.mlp1.fc2, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
            if isinstance(block.mlp2.fc1, nn.Linear):
                block.mlp2.fc1 = LoRALinear(block.mlp2.fc1, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
            if isinstance(block.mlp2.fc2, nn.Linear):
                block.mlp2.fc2 = LoRALinear(block.mlp2.fc2, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
        if cfg.target_adaln and isinstance(block.adaLN_modulation[1], nn.Linear):
            block.adaLN_modulation[1] = LoRALinear(
                block.adaLN_modulation[1], r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout
            )

    if cfg.target_final_layer:
        fl = dit.final_layer
        if isinstance(fl.proj[1], nn.Linear):
            fl.proj[1] = LoRALinear(fl.proj[1], r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
        if isinstance(fl.proj[4], nn.Linear):
            fl.proj[4] = LoRALinear(fl.proj[4], r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
        if cfg.target_adaln and isinstance(fl.adaLN_modulation[1], nn.Linear):
            fl.adaLN_modulation[1] = LoRALinear(
                fl.adaLN_modulation[1], r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout
            )

    model.train(was_training)
    return model


@torch.no_grad()
def merge_and_unload_dit_lora(model: nn.Module) -> nn.Module:
    """
    Algebraically fold every LoRALinear / LoRAMultiheadAttention back into its original
    base PyTorch layer and remove all LoRA wrappers. The resulting model has the exact
    original Diffusion_Planner module hierarchy and state_dict keys.
    """
    dit = model.decoder.decoder.dit

    for block in dit.blocks:
        if isinstance(block.attn, LoRAMultiheadAttention):
            block.attn = block.attn.merge_to_base()
        if isinstance(block.cross_attn, LoRAMultiheadAttention):
            block.cross_attn = block.cross_attn.merge_to_base()
        if isinstance(block.mlp1.fc1, LoRALinear):
            block.mlp1.fc1 = block.mlp1.fc1.merge_to_base()
        if isinstance(block.mlp1.fc2, LoRALinear):
            block.mlp1.fc2 = block.mlp1.fc2.merge_to_base()
        if isinstance(block.mlp2.fc1, LoRALinear):
            block.mlp2.fc1 = block.mlp2.fc1.merge_to_base()
        if isinstance(block.mlp2.fc2, LoRALinear):
            block.mlp2.fc2 = block.mlp2.fc2.merge_to_base()
        if isinstance(block.adaLN_modulation[1], LoRALinear):
            block.adaLN_modulation[1] = block.adaLN_modulation[1].merge_to_base()

    fl = dit.final_layer
    if isinstance(fl.proj[1], LoRALinear):
        fl.proj[1] = fl.proj[1].merge_to_base()
    if isinstance(fl.proj[4], LoRALinear):
        fl.proj[4] = fl.proj[4].merge_to_base()
    if isinstance(fl.adaLN_modulation[1], LoRALinear):
        fl.adaLN_modulation[1] = fl.adaLN_modulation[1].merge_to_base()

    return model


def count_lora_parameters(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_only = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "lora_params": int(lora_only),
        "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
    }


def save_lora_adapter(model: nn.Module, cfg: LoRAConfig, path: str, extra: Dict = None) -> None:
    lora_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    payload = {
        "lora_config": cfg.to_dict(),
        "lora_state_dict": lora_state,
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_lora_adapter(model: nn.Module, path: str, map_location: str = "cpu") -> Tuple[nn.Module, LoRAConfig, Dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfg = LoRAConfig.from_dict(payload["lora_config"])
    inject_dit_lora(model, cfg)
    missing, unexpected = model.load_state_dict(payload["lora_state_dict"], strict=False)
    assert len(unexpected) == 0, f"Unexpected keys when loading LoRA adapter: {unexpected}"
    lora_missing = [k for k in missing if "lora_" in k]
    assert len(lora_missing) == 0, f"Missing LoRA keys: {lora_missing}"
    return model, cfg, payload.get("extra", {})
