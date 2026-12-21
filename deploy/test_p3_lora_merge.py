"""
Unit test verifying P3 DiT LoRA injection, step-0 exact identity, post-update
algebraic weight merge equivalence, and bit-exact compatibility with P1's
StaticEncoderWrapper & StaticDiTWrapper ONNX exporters.
"""

import copy
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from deploy.export_onnx import StaticDiTWrapper, StaticEncoderWrapper, verify_wrapper_equivalence
from deploy.profile_pytorch import build_dummy_inputs, load_model
from diffusion_planner.lora import (
    LoRAConfig,
    count_lora_parameters,
    inject_dit_lora,
    merge_and_unload_dit_lora,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(0)
    base_model, config = load_model("checkpoints/args.json", "checkpoints/model.pth", device=device)
    base_model.eval()

    inputs = build_dummy_inputs(config, batch_size=2, device=device, density="realistic", seed=42)
    B = 2
    P = 1 + config.predicted_neighbor_num
    out_dim = (config.future_len + 1) * 4
    dummy_x = torch.randn(B, P, out_dim, device=device)
    dummy_t = torch.tensor([0.15, 0.72], device=device)
    neighbors_cur = inputs["neighbor_agents_past"][:, : config.predicted_neighbor_num, -1, :4]
    nb_mask = torch.sum(torch.ne(neighbors_cur, 0), dim=-1) == 0

    with torch.no_grad():
        base_enc = base_model.encoder(inputs)["encoding"]
        base_dit_out = base_model.decoder.decoder.dit(dummy_x, dummy_t, base_enc, inputs["route_lanes"], nb_mask)

    for name, cfg in [
        ("Lite (Attn+CrossAttn+Final, r=8)", LoRAConfig(r=8, alpha=16.0, target_mlp=False)),
        ("Standard (Attn+CrossAttn+MLP+Final, r=8)", LoRAConfig(r=8, alpha=16.0, target_mlp=True)),
    ]:
        print(f"\n=== Testing {name} ===")
        model = copy.deepcopy(base_model).eval()
        inject_dit_lora(model, cfg)
        stats = count_lora_parameters(model)
        print(f"  Params: {stats}")

        # Verify Encoder & RouteEncoder are 100% frozen
        enc_train = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
        route_train = sum(p.numel() for p in model.decoder.decoder.dit.route_encoder.parameters() if p.requires_grad)
        assert enc_train == 0 and route_train == 0, f"Encoder/RouteEncoder not frozen! {enc_train}, {route_train}"

        # 1. Step-0 exact identity check (B=0)
        with torch.no_grad():
            lora_enc = model.encoder(inputs)["encoding"]
            lora_dit_0 = model.decoder.decoder.dit(dummy_x, dummy_t, lora_enc, inputs["route_lanes"], nb_mask)
        diff_step0 = (lora_dit_0 - base_dit_out).abs().max().item()
        print(f"  Step-0 identity max abs diff: {diff_step0:.3e}")
        assert diff_step0 < 1e-5, f"Step-0 identity failed: {diff_step0}"

        # 2. Simulate trained non-zero B weights & verify gradient flow
        model.train()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.02)
        out_train = model.decoder.decoder.dit(dummy_x, dummy_t, lora_enc.detach(), inputs["route_lanes"], nb_mask)
        out_train.pow(2).mean().backward()
        grad_ok = all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters() if p.requires_grad)
        assert grad_ok, "Not all trainable LoRA params received gradients!"
        model.zero_grad()

        # 3. Compare unmerged eval vs algebraically merged eval
        model.eval()
        with torch.no_grad():
            unmerged_out = model.decoder.decoder.dit(dummy_x, dummy_t, lora_enc, inputs["route_lanes"], nb_mask)

        delta_from_base = (unmerged_out - base_dit_out).abs().max().item()
        merge_and_unload_dit_lora(model)

        # Verify zero lora_ keys remain and state_dict keys match base_model identically
        assert set(model.state_dict().keys()) == set(base_model.state_dict().keys()), "Merged state_dict keys mismatch!"

        with torch.no_grad():
            merged_out = model.decoder.decoder.dit(dummy_x, dummy_t, lora_enc, inputs["route_lanes"], nb_mask)

        diff_merge = (unmerged_out - merged_out).abs().max().item()
        print(f"  Perturbation magnitude vs base: {delta_from_base:.3e}")
        print(f"  Unmerged vs Merged max abs diff: {diff_merge:.3e}")
        assert delta_from_base > 1e-3, "LoRA perturbation too tiny to test merge!"
        assert diff_merge < 1e-5, f"Merge equivalence failed: {diff_merge}"

        # 4. Verify P1 StaticEncoderWrapper + StaticDiTWrapper equivalence on merged model
        enc_wrap = StaticEncoderWrapper(model).eval().to(device)
        dit_wrap = StaticDiTWrapper(model).eval().to(device)
        verify_wrapper_equivalence(model, enc_wrap, dit_wrap, inputs)

    print("\nALL P3 LoRA + ALGEBRAIC MERGE + P1 STATIC WRAPPER TESTS PASSED!")


if __name__ == "__main__":
    main()
