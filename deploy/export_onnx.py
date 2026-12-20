"""
Step 2: Dual-graph static ONNX export for Diffusion-Planner.

Exports two clean, static-control-flow ONNX graphs without modifying model weights:
  1. encoder.onnx      (runs 1x per planning frame)
       Inputs:  neighbor_agents_past, static_objects, lanes,
                lanes_speed_limit, lanes_has_speed_limit, route_lanes
       Outputs: encoding [B, 107, 192], route_encoding [B, 192]
  2. dit_denoiser.onnx (runs NFE=11x per planning frame inside DPM-Solver++)
       Inputs:  x [B, 11, 324], t [B], cross_c [B, 107, 192],
                route_encoding [B, 192], neighbor_current_mask [B, 10]
       Outputs: x_out [B, 11, 324]

Key deployment optimizations baked into the export wrappers:
  - Hoist RouteEncoder from DiT into encoder.onnx (eliminates 10/11 redundant calls).
  - Replace all dynamic boolean indexing (`x[valid_indices]`, `if mask.sum() > 0`)
    with mathematically equivalent static full-tensor ops + `torch.where` masking,
    eliminating NonZero / ScatterND / If ops and GPU-CPU syncs.
  - Replace `atan2` + `cos`/`sin` in LaneFusionEncoder with exact normalized vector
    `(dx, dy) / sqrt(dx^2 + dy^2)` guarded by `torch.where` for TensorRT compatibility.
  - Replace in-place slice assignments (`pos[..., -3:] = 0`, `mask[:, 0] = False`)
    with pure `torch.cat`.

Usage (Single-GPU CUDA environment):
    python deploy/export_onnx.py \
        --args checkpoints/args.json \
        --ckpt checkpoints/model.pth \
        --out-dir deploy/artifacts \
        --opset 17
"""

import argparse
import os
import sys
from collections import Counter
from typing import Dict, Tuple

import onnx
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from deploy.profile_pytorch import build_dummy_inputs, load_model
from diffusion_planner.model.diffusion_planner import Diffusion_Planner


class StaticEncoderWrapper(nn.Module):
    """
    Mathematically equivalent static-graph wrapper around:
      - Diffusion_Planner.encoder (Agent + Static + Lane + PosEmb + Fusion)
      - Diffusion_Planner.decoder.decoder.dit.route_encoder (hoisted from DiT)
    """

    def __init__(self, model: Diffusion_Planner):
        super().__init__()
        self.enc = model.encoder.encoder
        self.route_encoder = model.decoder.decoder.dit.route_encoder
        self.token_num = self.enc.token_num
        self.hidden_dim = self.enc.hidden_dim
        self.lane_mid_idx = int(self.enc.lane_encoder._lane_len / 2)

    def _run_agent_encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ae = self.enc.neighbor_encoder
        neighbor_type = x[:, :, -1, 8:]  # [B, P, 3]
        x8 = x[..., :8]                  # [B, P, V, 8]
        B, P, V, _ = x8.shape

        # pos: [x, y, cos, sin, 1, 0, 0] (pure concat, avoids ScatterND)
        ones1 = torch.ones((B, P, 1), dtype=x8.dtype, device=x8.device)
        zeros2 = torch.zeros((B, P, 2), dtype=x8.dtype, device=x8.device)
        pos = torch.cat([x8[:, :, -1, :4], ones1, zeros2], dim=-1)

        mask_v = torch.sum(torch.ne(x8, 0), dim=-1) == 0   # [B, P, V]
        mask_p = torch.sum(~mask_v, dim=-1) == 0           # [B, P] (True = padding)

        x_in = torch.cat([x8, (~mask_v).to(x8.dtype).unsqueeze(-1)], dim=-1)
        x_in = x_in.reshape(B * P, V, -1)

        h = ae.channel_pre_project(x_in)
        h = h.permute(0, 2, 1)
        h = ae.token_pre_project(h)
        h = h.permute(0, 2, 1)
        for block in ae.blocks:
            h = block(h)

        h = torch.mean(h, dim=1)
        type_emb = ae.type_emb(neighbor_type.reshape(B * P, -1))
        h = h + type_emb
        h = ae.emb_project(ae.norm(h))

        valid_mask = (~mask_p).reshape(B * P, 1)
        h = torch.where(valid_mask, h, torch.zeros_like(h))
        return h.reshape(B, P, -1), mask_p.reshape(B, P), pos

    def _run_static_encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        se = self.enc.static_encoder
        B, P, _ = x.shape

        # pos: [x, y, cos, sin, 0, 1, 0]
        zeros1 = torch.zeros((B, P, 1), dtype=x.dtype, device=x.device)
        ones1 = torch.ones((B, P, 1), dtype=x.dtype, device=x.device)
        pos = torch.cat([x[:, :, :4], zeros1, ones1, zeros1], dim=-1)

        mask_p = torch.sum(torch.ne(x[..., :10], 0), dim=-1) == 0  # [B, P]

        # Static full-batch projection + mask (no `if valid.sum() > 0` control flow)
        h = se.projection(x.reshape(B * P, -1))
        valid_mask = (~mask_p).reshape(B * P, 1)
        h = torch.where(valid_mask, h, torch.zeros_like(h))
        return h.reshape(B, P, -1), mask_p.reshape(B, P), pos

    def _run_lane_encoder(
        self,
        x: torch.Tensor,
        speed_limit: torch.Tensor,
        has_speed_limit: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        le = self.enc.lane_encoder
        traffic = x[:, :, 0, 8:]  # [B, P, 4]
        x8 = x[..., :8]           # [B, P, V, 8]
        B, P, V, _ = x8.shape

        # Exact algebraic equivalent of cos/sin(atan2(dy, dx)) without Atan2 op
        mid = x8[:, :, self.lane_mid_idx, :4]  # [B, P, 4] -> x, y, dx, dy
        dx = mid[..., 2]
        dy = mid[..., 3]
        norm = torch.sqrt(dx * dx + dy * dy)
        nonzero = norm > 0
        safe_norm = torch.where(nonzero, norm, torch.ones_like(norm))
        cos_h = torch.where(nonzero, dx / safe_norm, torch.ones_like(dx))
        sin_h = torch.where(nonzero, dy / safe_norm, torch.zeros_like(dy))
        zeros2 = torch.zeros((B, P, 2), dtype=x8.dtype, device=x8.device)
        ones1 = torch.ones((B, P, 1), dtype=x8.dtype, device=x8.device)
        pos = torch.cat([mid[..., :2], cos_h.unsqueeze(-1), sin_h.unsqueeze(-1), zeros2, ones1], dim=-1)

        mask_v = torch.sum(torch.ne(x8, 0), dim=-1) == 0  # [B, P, V]
        mask_p = torch.sum(~mask_v, dim=-1) == 0          # [B, P]

        h = x8.reshape(B * P, V, -1)
        h = le.channel_pre_project(h)
        h = h.permute(0, 2, 1)
        h = le.token_pre_project(h)
        h = h.permute(0, 2, 1)
        for block in le.blocks:
            h = block(h)
        h = torch.mean(h, dim=1)

        # Static speed-limit embedding (replaces two data-dependent `if` branches)
        sl_with = le.speed_limit_emb(speed_limit.reshape(B * P, 1))
        sl_no = le.unknown_speed_emb.weight.expand(B * P, -1)
        has_sl_flat = has_speed_limit.reshape(B * P, 1)
        speed_limit_emb = torch.where(has_sl_flat, sl_with, sl_no)

        traffic_emb = le.traffic_emb(traffic.reshape(B * P, -1))
        h = h + speed_limit_emb + traffic_emb
        h = le.emb_project(le.norm(h))

        valid_mask = (~mask_p).reshape(B * P, 1)
        h = torch.where(valid_mask, h, torch.zeros_like(h))
        return h.reshape(B, P, -1), mask_p.reshape(B, P), pos

    def _run_route_encoder(self, route_lanes: torch.Tensor) -> torch.Tensor:
        re = self.route_encoder
        x4 = route_lanes[..., :4]
        B, P, V, _ = x4.shape

        mask_v = torch.sum(torch.ne(x4, 0), dim=-1) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        mask_b = torch.sum(~mask_p, dim=-1) == 0  # [B]

        h = x4.reshape(B, P * V, -1)
        h = re.channel_pre_project(h)
        h = h.permute(0, 2, 1)
        h = re.token_pre_project(h)
        h = h.permute(0, 2, 1)
        h = re.Mixer(h)
        h = torch.mean(h, dim=1)
        h = re.emb_project(re.norm(h))

        valid_b = (~mask_b).reshape(B, 1)
        return torch.where(valid_b, h, torch.zeros_like(h))

    def forward(
        self,
        neighbor_agents_past: torch.Tensor,
        static_objects: torch.Tensor,
        lanes: torch.Tensor,
        lanes_speed_limit: torch.Tensor,
        lanes_has_speed_limit: torch.Tensor,
        route_lanes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = neighbor_agents_past.shape[0]

        enc_n, mask_n, pos_n = self._run_agent_encoder(neighbor_agents_past)
        enc_s, mask_s, pos_s = self._run_static_encoder(static_objects)
        enc_l, mask_l, pos_l = self._run_lane_encoder(lanes, lanes_speed_limit, lanes_has_speed_limit)

        encoding_input = torch.cat([enc_n, enc_s, enc_l], dim=1)
        encoding_pos = torch.cat([pos_n, pos_s, pos_l], dim=1).reshape(B * self.token_num, -1)
        encoding_mask = torch.cat([mask_n, mask_s, mask_l], dim=1).reshape(B * self.token_num)

        pos_emb_all = self.enc.pos_emb(encoding_pos)
        pos_emb_masked = torch.where(
            (~encoding_mask).unsqueeze(-1),
            pos_emb_all,
            torch.zeros_like(pos_emb_all),
        )
        encoding_input = encoding_input + pos_emb_masked.reshape(B, self.token_num, -1)

        # FusionEncoder: ensure token 0 is never masked out (pure concat)
        fusion_mask = encoding_mask.reshape(B, self.token_num)
        first_false = torch.zeros((B, 1), dtype=torch.bool, device=fusion_mask.device)
        fusion_mask = torch.cat([first_false, fusion_mask[:, 1:]], dim=1)

        x = encoding_input
        for block in self.enc.fusion.blocks:
            x = block(x, fusion_mask)
        encoding = self.enc.fusion.norm(x)

        route_encoding = self._run_route_encoder(route_lanes)
        return encoding, route_encoding


class StaticDiTWrapper(nn.Module):
    """
    Static-graph wrapper around Diffusion_Planner.decoder.decoder.dit with
    precomputed `route_encoding` injected directly (no redundant RouteEncoder).
    """

    def __init__(self, model: Diffusion_Planner):
        super().__init__()
        dit = model.decoder.decoder.dit
        assert dit.model_type == "x_start", f"Expected x_start model_type, got {dit.model_type}"
        # Bind only denoising submodules so route_encoder weights stay exclusively in encoder.onnx
        self.preproj = dit.preproj
        self.agent_embedding = dit.agent_embedding
        self.t_embedder = dit.t_embedder
        self.blocks = dit.blocks
        self.final_layer = dit.final_layer

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cross_c: torch.Tensor,
        route_encoding: torch.Tensor,
        neighbor_current_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, P, _ = x.shape

        h = self.preproj(x)
        x_emb = torch.cat(
            [
                self.agent_embedding.weight[0:1, :],
                self.agent_embedding.weight[1:2, :].expand(P - 1, -1),
            ],
            dim=0,
        )
        h = h + x_emb.unsqueeze(0).expand(B, -1, -1)

        y = route_encoding + self.t_embedder(t)

        ego_mask = torch.zeros((B, 1), dtype=torch.bool, device=x.device)
        attn_mask = torch.cat([ego_mask, neighbor_current_mask], dim=1)

        for block in self.blocks:
            h = block(h, cross_c, y, attn_mask)

        return self.final_layer(h, y)


def verify_wrapper_equivalence(
    orig_model: Diffusion_Planner,
    enc_wrapper: StaticEncoderWrapper,
    dit_wrapper: StaticDiTWrapper,
    inputs: Dict[str, torch.Tensor],
) -> None:
    """Verify static wrappers match original PyTorch modules to FP32 machine precision."""
    with torch.no_grad():
        orig_enc = orig_model.encoder(inputs)["encoding"]
        orig_route = orig_model.decoder.decoder.dit.route_encoder(inputs["route_lanes"])
        wrap_enc, wrap_route = enc_wrapper(
            inputs["neighbor_agents_past"],
            inputs["static_objects"],
            inputs["lanes"],
            inputs["lanes_speed_limit"],
            inputs["lanes_has_speed_limit"],
            inputs["route_lanes"],
        )

        enc_max_diff = (orig_enc - wrap_enc).abs().max().item()
        route_max_diff = (orig_route - wrap_route).abs().max().item()

        B = inputs["ego_current_state"].shape[0]
        P = 1 + orig_model.decoder.decoder._predicted_neighbor_num
        out_dim = (orig_model.decoder.decoder._future_len + 1) * 4
        dummy_x = torch.randn(B, P, out_dim, device=orig_enc.device)
        dummy_t = torch.tensor([0.42] * B, device=orig_enc.device)
        neighbors_cur = inputs["neighbor_agents_past"][:, : orig_model.decoder.decoder._predicted_neighbor_num, -1, :4]
        nb_mask = torch.sum(torch.ne(neighbors_cur, 0), dim=-1) == 0

        orig_dit = orig_model.decoder.decoder.dit(dummy_x, dummy_t, orig_enc, inputs["route_lanes"], nb_mask)
        wrap_dit = dit_wrapper(dummy_x, dummy_t, wrap_enc, wrap_route, nb_mask)
        dit_max_diff = (orig_dit - wrap_dit).abs().max().item()

    print("\n[PyTorch Static Wrapper Equivalence Check (FP32)]")
    print(f"  - Encoder encoding max abs diff:   {enc_max_diff:.3e}")
    print(f"  - RouteEncoder max abs diff:       {route_max_diff:.3e}")
    print(f"  - Single-step DiT max abs diff:    {dit_max_diff:.3e}")
    assert enc_max_diff < 1e-5, f"Encoder wrapper mismatch: {enc_max_diff}"
    assert route_max_diff < 1e-5, f"RouteEncoder wrapper mismatch: {route_max_diff}"
    assert dit_max_diff < 1e-5, f"DiT wrapper mismatch: {dit_max_diff}"
    print("  -> PASSED (exact FP32 equivalence!)")


def inspect_onnx_graph(onnx_path: str) -> None:
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    ops = Counter(node.op_type for node in model.graph.node)
    bad_ops = {k: ops[k] for k in ["NonZero", "If", "Loop", "ScatterND", "Atan2"] if ops[k] > 0}
    size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
    print(f"\n[ONNX Graph Audit: {os.path.basename(onnx_path)}]")
    print(f"  - File size:     {size_mb:.2f} MB")
    print(f"  - Opset version: {[o.version for o in model.opset_import]}")
    print(f"  - Total nodes:   {len(model.graph.node)} | Unique op types: {len(ops)}")
    print(f"  - Top 8 ops:     {ops.most_common(8)}")
    print(f"  - Inputs:        {[(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]}")
    print(f"  - Outputs:       {[(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]}")
    if bad_ops:
        print(f"  - WARNING: Found dynamic/TRT-unfriendly ops: {bad_ops}")
    else:
        print("  - Static Graph Check: CLEAN (0 NonZero, 0 If, 0 Loop, 0 ScatterND, 0 Atan2!)")


def convert_onnx_to_fp16(fp32_path: str, fp16_path: str) -> None:
    """
    Convert an FP32 ONNX graph to mixed-precision FP16 while keeping graph I/O
    and numerically sensitive normalization/reduction ops in FP32.
    """
    from onnxruntime.transformers import float16 as ort_fp16

    model = onnx.load(fp32_path)
    # Keep I/O in FP32 for seamless DPM-Solver++ integration; block sensitive ops
    # from FP16 truncation to avoid LayerNorm/Softmax/Sqrt underflow or NaN.
    op_block_list = list(ort_fp16.DEFAULT_OP_BLOCK_LIST)
    for extra_op in ("LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt"):
        if extra_op not in op_block_list:
            op_block_list.append(extra_op)

    model_fp16 = ort_fp16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=op_block_list,
        disable_shape_infer=False,
    )
    onnx.save(model_fp16, fp16_path)
    size_mb = os.path.getsize(fp16_path) / (1024 ** 2)
    print(f"  -> Saved mixed-precision FP16 model: {fp16_path} ({size_mb:.2f} MB)")


def export_dual_onnx(
    args_path: str,
    ckpt_path: str,
    out_dir: str,
    opset: int = 17,
    dynamic_batch: bool = False,
    export_fp16: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args_path, ckpt_path, device=device)

    enc_wrapper = StaticEncoderWrapper(model).eval().to(device)
    dit_wrapper = StaticDiTWrapper(model).eval().to(device)

    # Test equivalence on BOTH realistic sparse and edge-case (all-zero static objects) inputs
    inputs = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=42)
    verify_wrapper_equivalence(model, enc_wrapper, dit_wrapper, inputs)

    edge_inputs = build_dummy_inputs(config, batch_size=1, device=device, density="realistic", seed=7)
    edge_inputs["static_objects"].zero_()
    edge_inputs["lanes_has_speed_limit"].zero_()
    print("[Edge Case: 0 static objects & 0 speed limits]")
    verify_wrapper_equivalence(model, enc_wrapper, dit_wrapper, edge_inputs)

    # Export Graph 1: encoder.onnx
    enc_path = os.path.join(out_dir, "encoder.onnx")
    enc_args = (
        inputs["neighbor_agents_past"],
        inputs["static_objects"],
        inputs["lanes"],
        inputs["lanes_speed_limit"],
        inputs["lanes_has_speed_limit"],
        inputs["route_lanes"],
    )
    enc_input_names = [
        "neighbor_agents_past",
        "static_objects",
        "lanes",
        "lanes_speed_limit",
        "lanes_has_speed_limit",
        "route_lanes",
    ]
    enc_output_names = ["encoding", "route_encoding"]
    enc_dyn = (
        {name: {0: "batch"} for name in enc_input_names + enc_output_names}
        if dynamic_batch
        else None
    )

    print(f"\nExporting Graph 1 -> {enc_path} (opset={opset}, dynamic_batch={dynamic_batch}) ...")
    with torch.no_grad():
        torch.onnx.export(
            enc_wrapper,
            enc_args,
            enc_path,
            input_names=enc_input_names,
            output_names=enc_output_names,
            dynamic_axes=enc_dyn,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    inspect_onnx_graph(enc_path)

    # Export Graph 2: dit_denoiser.onnx
    dit_path = os.path.join(out_dir, "dit_denoiser.onnx")
    with torch.no_grad():
        enc_out, route_out = enc_wrapper(*enc_args)
    B = 1
    P = 1 + config.predicted_neighbor_num
    out_dim = (config.future_len + 1) * 4
    dummy_x = torch.randn(B, P, out_dim, device=device)
    dummy_t = torch.tensor([0.5], device=device, dtype=torch.float32)
    neighbors_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
    nb_mask = torch.sum(torch.ne(neighbors_cur, 0), dim=-1) == 0

    dit_args = (dummy_x, dummy_t, enc_out, route_out, nb_mask)
    dit_input_names = ["x", "t", "cross_c", "route_encoding", "neighbor_current_mask"]
    dit_output_names = ["x_out"]
    dit_dyn = (
        {name: {0: "batch"} for name in dit_input_names + dit_output_names}
        if dynamic_batch
        else None
    )

    print(f"\nExporting Graph 2 -> {dit_path} (opset={opset}, dynamic_batch={dynamic_batch}) ...")
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                dit_wrapper,
                dit_args,
                dit_path,
                input_names=dit_input_names,
                output_names=dit_output_names,
                dynamic_axes=dit_dyn,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)
    inspect_onnx_graph(dit_path)

    if export_fp16:
        print("\nConverting dual graphs to mixed-precision FP16 ...")
        convert_onnx_to_fp16(enc_path, os.path.join(out_dir, "encoder_fp16.onnx"))
        convert_onnx_to_fp16(dit_path, os.path.join(out_dir, "dit_denoiser_fp16.onnx"))


def main():
    parser = argparse.ArgumentParser(description="Export Diffusion-Planner to dual static ONNX graphs.")
    parser.add_argument("--args", type=str, default="checkpoints/args.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/model.pth")
    parser.add_argument("--out-dir", type=str, default="deploy/artifacts")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic-batch", action="store_true", help="Enable dynamic batch axis (default: static B=1)")
    parser.add_argument("--no-fp16", action="store_true", help="Skip FP16 ONNX conversion")
    args = parser.parse_args()

    export_dual_onnx(
        args_path=args.args,
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        opset=args.opset,
        dynamic_batch=args.dynamic_batch,
        export_fp16=not args.no_fp16,
    )


if __name__ == "__main__":
    main()
