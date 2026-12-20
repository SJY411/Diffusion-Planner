"""
Reusable dual-graph ONNX Runtime GPU inference engine for Diffusion-Planner.

Runs:
  1. encoder.onnx      (1x per frame) -> (encoding, route_encoding)
  2. dit_denoiser.onnx (NFE times per frame inside DPM-Solver++)

Optimizations implemented:
  - Zero-copy CUDA IOBinding directly on pre-allocated static PyTorch GPU buffers
    (zero PCIe host-device transfers & compatible with ORT CUDA Graph replay).
  - Precomputed DPM-Solver++ (order=2, multistep, logSNR, denoise_to_zero) scalar
    schedule cache, eliminating ~150+ tiny per-step scalar GPU kernels per frame.
  - Direct x_start prediction inside DPM-Solver++ (removing the redundant
    x_start -> noise -> x_start round-trip in the generic wrapper).
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch

import diffusion_planner.model.diffusion_utils.dpm_solver_pytorch as dpm
from diffusion_planner.model.diffusion_utils.sampling import dpm_sampler
from diffusion_planner.utils.config import Config


_TORCH_TO_NP_DTYPE = {
    torch.float32: np.float32,
    torch.float16: np.float16,
    torch.bool: np.bool_,
    torch.int64: np.int64,
    torch.int32: np.int32,
}


class _OnnxDiTAdapter:
    """Thin callable adapter matching the interface expected by `dpm_sampler`."""

    model_type = "x_start"

    def __init__(self, engine: "OnnxDiffusionPlannerEngine"):
        self._engine = engine

    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cross_c: torch.Tensor,
        route_encoding: torch.Tensor,
        neighbor_current_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self._engine.run_dit(x, t, cross_c, route_encoding, neighbor_current_mask, clone_output=True)


class OnnxDiffusionPlannerEngine:
    """Dual-graph ORT-CUDA inference engine with zero-copy GPU IOBinding & Fast DPM-Solver++."""

    def __init__(
        self,
        encoder_onnx_path: str,
        dit_onnx_path: str,
        config: Config,
        device: str = "cuda",
        enable_cuda_graph: bool = False,
        use_tf32: bool = True,
        fast_solver: bool = True,
    ):
        if not os.path.isfile(encoder_onnx_path):
            raise FileNotFoundError(f"Encoder ONNX not found: {encoder_onnx_path}")
        if not os.path.isfile(dit_onnx_path):
            raise FileNotFoundError(f"DiT ONNX not found: {dit_onnx_path}")

        self.config = config
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.device_id = self.device.index or 0
        self.enable_cuda_graph = enable_cuda_graph and self.use_cuda
        self.fast_solver = fast_solver

        self.predicted_neighbor_num = config.predicted_neighbor_num
        self.future_len = config.future_len
        self.state_normalizer = config.state_normalizer
        self.token_num = config.agent_num + config.static_objects_num + config.lane_num
        self.hidden_dim = config.hidden_dim
        self.P = 1 + self.predicted_neighbor_num
        self.out_dim = (self.future_len + 1) * 4

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.use_cuda:
            # Allocate a dedicated non-null CUDA stream!
            # Pitfall avoided: PyTorch's default stream has cuda_stream == 0 (nullptr),
            # which ORT ignores and falls back to its own async stream, causing silent
            # GPU memory races with in-place PyTorch buffer updates.
            self._stream = torch.cuda.Stream(self.device)
            cuda_opts = {
                "device_id": self.device_id,
                "cudnn_conv_algo_search": "HEURISTIC",
                "use_tf32": 1 if use_tf32 else 0,
            }
            if self.enable_cuda_graph:
                # ORT CUDA Graph manages its own capture stream; sync cleanly around calls
                cuda_opts["enable_cuda_graph"] = "1"
            else:
                cuda_opts["user_compute_stream"] = str(self._stream.cuda_stream)
            providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        else:
            self._stream = None
            providers = ["CPUExecutionProvider"]

        self.enc_session = ort.InferenceSession(encoder_onnx_path, sess_options=sess_opts, providers=providers)
        self.dit_session = ort.InferenceSession(dit_onnx_path, sess_options=sess_opts, providers=providers)

        self.enc_providers = self.enc_session.get_providers()
        self.dit_providers = self.dit_session.get_providers()

        # Pre-allocate fixed B=1 GPU I/O buffers & persistent IOBindings
        self._buf_B = 0
        self._enc_in_bufs: Dict[str, torch.Tensor] = {}
        self._enc_out_buf: Optional[torch.Tensor] = None
        self._route_out_buf: Optional[torch.Tensor] = None
        self._enc_iobinding: Optional[ort.IOBinding] = None

        self._dit_x_buf: Optional[torch.Tensor] = None
        self._dit_t_buf: Optional[torch.Tensor] = None
        self._dit_mask_buf: Optional[torch.Tensor] = None
        self._dit_out_buf: Optional[torch.Tensor] = None
        self._dit_iobinding: Optional[ort.IOBinding] = None

        self._m_prev_0: Optional[torch.Tensor] = None
        self._m_prev_1: Optional[torch.Tensor] = None

        self._init_static_buffers(batch_size=1)

        # Cache precomputed DPM-Solver++ scalar tables by (steps, batch_size)
        self._schedule_cache: Dict[Tuple[int, int], Dict] = {}
        self._dit_adapter = _OnnxDiTAdapter(self)

    def _bind_in(self, io_binding: ort.IOBinding, name: str, tensor: torch.Tensor) -> None:
        io_binding.bind_input(
            name=name,
            device_type="cuda" if self.use_cuda else "cpu",
            device_id=self.device_id if self.use_cuda else 0,
            element_type=_TORCH_TO_NP_DTYPE[tensor.dtype],
            shape=tuple(tensor.shape),
            buffer_ptr=tensor.data_ptr(),
        )

    def _bind_out(self, io_binding: ort.IOBinding, name: str, tensor: torch.Tensor) -> None:
        io_binding.bind_output(
            name=name,
            device_type="cuda" if self.use_cuda else "cpu",
            device_id=self.device_id if self.use_cuda else 0,
            element_type=_TORCH_TO_NP_DTYPE[tensor.dtype],
            shape=tuple(tensor.shape),
            buffer_ptr=tensor.data_ptr(),
        )

    def _init_static_buffers(self, batch_size: int) -> None:
        if self._buf_B == batch_size:
            return
        B = batch_size
        cfg = self.config
        dev = self.device

        self._enc_in_bufs = {
            "neighbor_agents_past": torch.empty((B, cfg.agent_num, cfg.time_len, cfg.agent_state_dim), dtype=torch.float32, device=dev),
            "static_objects": torch.empty((B, cfg.static_objects_num, cfg.static_objects_state_dim), dtype=torch.float32, device=dev),
            "lanes": torch.empty((B, cfg.lane_num, cfg.lane_len, cfg.lane_state_dim), dtype=torch.float32, device=dev),
            "lanes_speed_limit": torch.empty((B, cfg.lane_num, 1), dtype=torch.float32, device=dev),
            "lanes_has_speed_limit": torch.empty((B, cfg.lane_num, 1), dtype=torch.bool, device=dev),
            "route_lanes": torch.empty((B, cfg.route_num, cfg.route_len, cfg.route_state_dim), dtype=torch.float32, device=dev),
        }
        self._enc_out_buf = torch.empty((B, self.token_num, self.hidden_dim), dtype=torch.float32, device=dev)
        self._route_out_buf = torch.empty((B, self.hidden_dim), dtype=torch.float32, device=dev)

        enc_io = self.enc_session.io_binding()
        for k, buf in self._enc_in_bufs.items():
            self._bind_in(enc_io, k, buf)
        self._bind_out(enc_io, "encoding", self._enc_out_buf)
        self._bind_out(enc_io, "route_encoding", self._route_out_buf)
        self._enc_iobinding = enc_io

        self._dit_x_buf = torch.empty((B, self.P, self.out_dim), dtype=torch.float32, device=dev)
        self._dit_t_buf = torch.empty((B,), dtype=torch.float32, device=dev)
        self._dit_mask_buf = torch.empty((B, self.predicted_neighbor_num), dtype=torch.bool, device=dev)
        self._dit_out_buf = torch.empty((B, self.P, self.out_dim), dtype=torch.float32, device=dev)

        # Two-slot ring buffers for DPM-Solver++ order-2 multistep history
        self._m_prev_0 = torch.empty((B, self.P, self.out_dim), dtype=torch.float32, device=dev)
        self._m_prev_1 = torch.empty((B, self.P, self.out_dim), dtype=torch.float32, device=dev)

        dit_io = self.dit_session.io_binding()
        self._bind_in(dit_io, "x", self._dit_x_buf)
        self._bind_in(dit_io, "t", self._dit_t_buf)
        self._bind_in(dit_io, "cross_c", self._enc_out_buf)
        self._bind_in(dit_io, "route_encoding", self._route_out_buf)
        self._bind_in(dit_io, "neighbor_current_mask", self._dit_mask_buf)
        self._bind_out(dit_io, "x_out", self._dit_out_buf)
        self._dit_iobinding = dit_io

        self._buf_B = B

    def _get_dpm_schedule(self, steps: int, batch_size: int) -> Dict:
        """
        Precompute exact DPM-Solver++ (order=2, multistep, logSNR, lower_order_final=True,
        denoise_to_zero=True) timesteps & linear update coefficients once per (steps, B).
        """
        key = (steps, batch_size)
        if key in self._schedule_cache:
            return self._schedule_cache[key]

        assert steps >= 2, f"DPM-Solver++ order=2 requires steps >= 2, got {steps}"
        ns = dpm.NoiseScheduleVP(schedule="linear")
        t_T = float(ns.T)
        t_0 = 1.0 / float(ns.total_N)  # 1e-3

        lambda_T = ns.marginal_lambda(torch.tensor(t_T, dtype=torch.float32))
        lambda_0 = ns.marginal_lambda(torch.tensor(t_0, dtype=torch.float32))
        logSNR_steps = torch.linspace(lambda_T.item(), lambda_0.item(), steps + 1, dtype=torch.float32)
        timesteps = ns.inverse_lambda(logSNR_steps)  # [steps + 1] float32 (exact match to dpm_solver_pytorch)

        t_gpu: List[torch.Tensor] = [
            torch.full((batch_size,), float(timesteps[i].item()), dtype=torch.float32, device=self.device)
            for i in range(steps + 1)
        ]
        t_zero_gpu = torch.full((batch_size,), t_0, dtype=torch.float32, device=self.device)

        # Precompute scalar update tuples for step = 1 .. steps
        # Format: (step_order, c_x, c_m0, c_m1)
        updates: List[Tuple[int, float, float, float]] = []
        for step in range(1, steps + 1):
            t_cur = timesteps[step]
            t_p0 = timesteps[step - 1]
            lam_t = ns.marginal_lambda(t_cur)
            lam_p0 = ns.marginal_lambda(t_p0)
            h = lam_t - lam_p0
            sig_p0 = ns.marginal_std(t_p0)
            sig_t = ns.marginal_std(t_cur)
            alpha_t = torch.exp(ns.marginal_log_mean_coeff(t_cur))
            phi_1 = torch.expm1(-h)

            if step == 1:
                step_order = 1
            elif steps < 10:
                step_order = min(2, steps + 1 - step)
            else:
                step_order = 2

            c_x = float((sig_t / sig_p0).item())
            if step_order == 1:
                c_m0 = float((-alpha_t * phi_1).item())
                c_m1 = 0.0
            else:
                t_p1 = timesteps[step - 2]
                lam_p1 = ns.marginal_lambda(t_p1)
                h_0 = lam_p0 - lam_p1
                r0 = h_0 / h
                ap = float((alpha_t * phi_1).item())
                half_inv_r0 = 0.5 / float(r0.item())
                # x_t = c_x * x - ap * m0 - 0.5 * ap / r0 * (m0 - m1)
                #     = c_x * x - ap * (1 + 0.5/r0) * m0 + (0.5*ap/r0) * m1
                c_m0 = -ap * (1.0 + half_inv_r0)
                c_m1 = ap * half_inv_r0

            updates.append((step_order, c_x, c_m0, c_m1))

        sched = {"t_gpu": t_gpu, "t_zero_gpu": t_zero_gpu, "updates": updates}
        self._schedule_cache[key] = sched
        return sched

    def run_encoder(self, inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = inputs["neighbor_agents_past"].shape[0]
        self._init_static_buffers(B)

        if self.use_cuda and not self.enable_cuda_graph:
            caller_stream = torch.cuda.current_stream(self.device)
            self._stream.wait_stream(caller_stream)
            with torch.cuda.stream(self._stream):
                self._enc_in_bufs["neighbor_agents_past"].copy_(inputs["neighbor_agents_past"])
                self._enc_in_bufs["static_objects"].copy_(inputs["static_objects"])
                self._enc_in_bufs["lanes"].copy_(inputs["lanes"])
                self._enc_in_bufs["lanes_speed_limit"].copy_(inputs["lanes_speed_limit"])
                self._enc_in_bufs["lanes_has_speed_limit"].copy_(inputs["lanes_has_speed_limit"])
                self._enc_in_bufs["route_lanes"].copy_(inputs["route_lanes"])
                self.enc_session.run_with_iobinding(self._enc_iobinding)
            caller_stream.wait_stream(self._stream)
        else:
            self._enc_in_bufs["neighbor_agents_past"].copy_(inputs["neighbor_agents_past"])
            self._enc_in_bufs["static_objects"].copy_(inputs["static_objects"])
            self._enc_in_bufs["lanes"].copy_(inputs["lanes"])
            self._enc_in_bufs["lanes_speed_limit"].copy_(inputs["lanes_speed_limit"])
            self._enc_in_bufs["lanes_has_speed_limit"].copy_(inputs["lanes_has_speed_limit"])
            self._enc_in_bufs["route_lanes"].copy_(inputs["route_lanes"])
            if self.use_cuda:
                torch.cuda.current_stream(self.device).synchronize()
            self.enc_session.run_with_iobinding(self._enc_iobinding)
            if self.use_cuda:
                self._enc_iobinding.synchronize_outputs()

        return self._enc_out_buf, self._route_out_buf

    def run_dit(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cross_c: torch.Tensor,
        route_encoding: torch.Tensor,
        neighbor_current_mask: torch.Tensor,
        clone_output: bool = True,
    ) -> torch.Tensor:
        B = x.shape[0]
        self._init_static_buffers(B)

        if self.use_cuda and not self.enable_cuda_graph:
            caller_stream = torch.cuda.current_stream(self.device)
            self._stream.wait_stream(caller_stream)
            with torch.cuda.stream(self._stream):
                self._dit_x_buf.copy_(x)
                self._dit_t_buf.copy_(t)
                if cross_c.data_ptr() != self._enc_out_buf.data_ptr():
                    self._enc_out_buf.copy_(cross_c)
                if route_encoding.data_ptr() != self._route_out_buf.data_ptr():
                    self._route_out_buf.copy_(route_encoding)
                self._dit_mask_buf.copy_(neighbor_current_mask)
                self.dit_session.run_with_iobinding(self._dit_iobinding)
                out = self._dit_out_buf.clone() if clone_output else self._dit_out_buf
            caller_stream.wait_stream(self._stream)
            return out

        self._dit_x_buf.copy_(x)
        self._dit_t_buf.copy_(t)
        if cross_c.data_ptr() != self._enc_out_buf.data_ptr():
            self._enc_out_buf.copy_(cross_c)
        if route_encoding.data_ptr() != self._route_out_buf.data_ptr():
            self._route_out_buf.copy_(route_encoding)
        self._dit_mask_buf.copy_(neighbor_current_mask)

        if self.use_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        self.dit_session.run_with_iobinding(self._dit_iobinding)
        if self.use_cuda:
            self._dit_iobinding.synchronize_outputs()

        return self._dit_out_buf.clone() if clone_output else self._dit_out_buf

    def _run_dit_fast_step(self, t_tensor: torch.Tensor) -> torch.Tensor:
        """Internal ultra-fast DiT call assuming `_dit_x_buf`, `_enc_out_buf`, `_route_out_buf`, `_dit_mask_buf` are in place."""
        self._dit_t_buf.copy_(t_tensor)
        if self.enable_cuda_graph:
            torch.cuda.current_stream(self.device).synchronize()
        self.dit_session.run_with_iobinding(self._dit_iobinding)
        if self.enable_cuda_graph:
            self._dit_iobinding.synchronize_outputs()
        return self._dit_out_buf

    def predict(
        self,
        inputs: Dict[str, torch.Tensor],
        diffusion_steps: int = 10,
        samp_seed: Optional[int] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Full single-frame inference matching `Diffusion_Planner.forward(inputs)`.
        Returns `(encoder_outputs, decoder_outputs)` with `decoder_outputs['prediction']`
        of shape `[B, P, future_len, 4]` in physical ego coordinates.
        """
        encoding, route_encoding = self.run_encoder(inputs)

        ego_current = inputs["ego_current_state"][:, None, :4].to(self.device)
        neighbors_current = inputs["neighbor_agents_past"][:, : self.predicted_neighbor_num, -1, :4].to(self.device)
        neighbor_current_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0
        current_states = torch.cat([ego_current, neighbors_current], dim=1)  # [B, P, 4]
        B, P, _ = current_states.shape

        if samp_seed is None:
            env_seed = os.environ.get("PLAN_SAMP_SEED", "")
            if env_seed != "":
                samp_seed = int(env_seed)

        if samp_seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(samp_seed)
            noise = torch.randn(B, P, self.future_len, 4, generator=gen, device=self.device) * 0.5
        else:
            noise = torch.randn(B, P, self.future_len, 4, device=self.device) * 0.5

        xT = torch.cat([current_states[:, :, None], noise], dim=2).reshape(B, P, -1)

        if not self.fast_solver:
            def initial_state_constraint(xt, t, step):
                xt = xt.reshape(B, P, -1, 4)
                xt[:, :, 0, :] = current_states
                return xt.reshape(B, P, -1)

            x0 = dpm_sampler(
                self._dit_adapter,
                xT,
                other_model_params={
                    "cross_c": encoding,
                    "route_encoding": route_encoding,
                    "neighbor_current_mask": neighbor_current_mask,
                },
                diffusion_steps=diffusion_steps,
                dpm_solver_params={
                    "correcting_xt_fn": initial_state_constraint,
                },
                model_wrapper_params={
                    "guidance_type": "uncond",
                },
            )
        else:
            # Zero-allocation, precomputed-schedule DPM-Solver++ (order=2, multistep, logSNR, denoise_to_zero)
            sched = self._get_dpm_schedule(diffusion_steps, B)
            t_gpu = sched["t_gpu"]
            updates = sched["updates"]

            def _run_fast_loop():
                self._dit_mask_buf.copy_(neighbor_current_mask)
                self._dit_x_buf.copy_(xT)

                # Step 0 evaluation at t_T
                m_out = self._run_dit_fast_step(t_gpu[0])
                self._m_prev_0.copy_(m_out)
                self._dit_x_buf.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)

                # Multistep updates: step = 1 .. diffusion_steps
                for idx, (step_order, c_x, c_m0, c_m1) in enumerate(updates):
                    step = idx + 1
                    if step_order == 1:
                        self._dit_x_buf.mul_(c_x).add_(self._m_prev_0, alpha=c_m0)
                    else:
                        self._dit_x_buf.mul_(c_x).add_(self._m_prev_0, alpha=c_m0).add_(self._m_prev_1, alpha=c_m1)

                    # Enforce initial state constraint at every ODE step
                    self._dit_x_buf.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)

                    if step < diffusion_steps:
                        # Shift ring buffer: m_prev_1 <- m_prev_0, m_prev_0 <- new DiT output
                        self._m_prev_1, self._m_prev_0 = self._m_prev_0, self._m_prev_1
                        m_out = self._run_dit_fast_step(t_gpu[step])
                        self._m_prev_0.copy_(m_out)

                # Final denoise_to_zero at t_0 = 1e-3 (adds the +1 NFE)
                out_x0 = self._run_dit_fast_step(sched["t_zero_gpu"]).clone()
                out_x0.view(B, P, -1, 4)[:, :, 0, :].copy_(current_states)
                return out_x0

            if self.use_cuda and not self.enable_cuda_graph:
                caller_stream = torch.cuda.current_stream(self.device)
                self._stream.wait_stream(caller_stream)
                with torch.cuda.stream(self._stream):
                    x0 = _run_fast_loop()
                caller_stream.wait_stream(self._stream)
            else:
                x0 = _run_fast_loop()

        x0 = self.state_normalizer.inverse(x0.reshape(B, P, -1, 4))[:, :, 1:]
        return {"encoding": encoding, "route_encoding": route_encoding}, {"prediction": x0}
