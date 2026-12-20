import os
import warnings
from collections import deque
from typing import Deque, Dict, List, Tuple, Type

import numpy as np
import torch

warnings.filterwarnings("ignore")

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.utils.interpolatable_state import InterpolatableState
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.observation.observation_type import Observation, DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput
)

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.data_process.data_processor import DataProcessor
from diffusion_planner.utils.config import Config


def identity(ego_state, predictions):
    return predictions


# Process-level cache for unpicklable ONNX Runtime sessions / CUDA Graphs
# (allows Ray workers to reuse warmed sessions across scenarios and lets
# nuPlan's SimulationLog pickle DiffusionPlanner cleanly after each scenario).
_ONNX_ENGINE_CACHE: Dict[Tuple, object] = {}


def _ego_to_world_poses(ego_poses: np.ndarray, ego0_x: float, ego0_y: float, ego0_h: float) -> np.ndarray:
    """Convert [T, 3] (x, y, heading) in ego frame to world frame."""
    c, s = np.cos(ego0_h), np.sin(ego0_h)
    wx = ego0_x + c * ego_poses[:, 0] - s * ego_poses[:, 1]
    wy = ego0_y + s * ego_poses[:, 0] + c * ego_poses[:, 1]
    wh = np.arctan2(np.sin(ego_poses[:, 2] + ego0_h), np.cos(ego_poses[:, 2] + ego0_h))
    return np.stack([wx, wy, wh], axis=-1)


def _world_to_ego_poses(world_poses: np.ndarray, ego0_x: float, ego0_y: float, ego0_h: float) -> np.ndarray:
    """Convert [T, 3] (x, y, heading) in world frame to ego frame."""
    dx = world_poses[:, 0] - ego0_x
    dy = world_poses[:, 1] - ego0_y
    c, s = np.cos(ego0_h), np.sin(ego0_h)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    eh = np.arctan2(np.sin(world_poses[:, 2] - ego0_h), np.cos(world_poses[:, 2] - ego0_h))
    return np.stack([ex, ey, eh], axis=-1)


class DiffusionPlanner(AbstractPlanner):
    def __init__(
            self,
            config: Config,
            ckpt_path: str,

            past_trajectory_sampling: TrajectorySampling,
            future_trajectory_sampling: TrajectorySampling,

            enable_ema: bool = True,
            device: str = "cpu",
        ):

        assert device in ["cpu", "cuda"], f"device {device} not supported"
        if device == "cuda":
            assert torch.cuda.is_available(), "cuda is not available"

        self._future_horizon = future_trajectory_sampling.time_horizon  # [s]
        self._step_interval = future_trajectory_sampling.time_horizon / future_trajectory_sampling.num_poses  # [s]

        self._config = config
        self._ckpt_path = ckpt_path

        self._past_trajectory_sampling = past_trajectory_sampling
        self._future_trajectory_sampling = future_trajectory_sampling

        self._ema_enabled = enable_ema
        self._device = device

        self._planner = Diffusion_Planner(config)

        self.data_processor = DataProcessor(config)

        self.observation_normalizer = config.observation_normalizer

        # Env-gated diagnostic & de-jittering controls (all off by default)
        self._plan_dump_dir = os.environ.get("PLAN_DUMP_DIR", "")
        self._plan_dump_idx = 0

        self._replan_every = max(1, int(os.environ.get("PLAN_REPLAN_EVERY", "1")))
        self._replan_counter = 0
        self._cached_traj = None

        te_flag = os.environ.get("PLAN_TEMPORAL_ENSEMBLE", "0").strip().lower()
        self._temporal_ensemble = te_flag in ("1", "true", "yes", "on")
        self._te_decay = float(os.environ.get("PLAN_TE_DECAY", "0.3"))
        self._te_history_len = max(1, int(os.environ.get("PLAN_TE_HISTORY", "8")))
        self._te_gate_thresh = float(os.environ.get("PLAN_TE_GATE_THRESH", "0.0"))
        self._te_soft_gate_k = float(os.environ.get("PLAN_TE_SOFT_GATE_K", "0.0"))
        self._te_gate_horizon = max(1, int(os.environ.get("PLAN_TE_GATE_HORIZON", "20")))
        # Frenet-Decoupled Lon/Lat Adaptive Soft Gating (P2):
        # Projects history residuals onto the fresh plan's local tangent (lon) & normal (lat)
        # frame so longitudinal comfort smoothing and lateral lane-change agility are decoupled.
        te_frenet_flag = os.environ.get("PLAN_TE_FRENET_DECOUPLED", "0").strip().lower()
        self._te_frenet_decoupled = te_frenet_flag in ("1", "true", "yes", "on")
        self._te_lat_decay = float(os.environ.get("PLAN_TE_LAT_DECAY", "0.8"))
        self._te_lat_k = float(os.environ.get("PLAN_TE_LAT_K", "20.0"))
        self._te_alpha_lat = float(os.environ.get("PLAN_TE_ALPHA_LAT", "8.0"))
        self._te_alpha_launch = float(os.environ.get("PLAN_TE_ALPHA_LAUNCH", "2.0"))
        self._te_buffer: Deque[Tuple[int, np.ndarray]] = deque(maxlen=self._te_history_len)
        self._te_step_idx = 0
        self._te_gate_triggers = 0

        # Env-gated Dual-Graph ONNX Runtime deployment backend (off by default)
        self._onnx_dir = os.environ.get("PLAN_ONNX_DIR", "").strip()
        self._onnx_precision = os.environ.get("PLAN_ONNX_PRECISION", "fp32").strip().lower()
        self._onnx_cuda_graph = os.environ.get("PLAN_ONNX_CUDA_GRAPH", "1").strip().lower() in ("1", "true", "yes", "on")
        self._onnx_tf32 = os.environ.get("PLAN_ONNX_TF32", "0").strip().lower() in ("1", "true", "yes", "on")
        self._onnx_diffusion_steps = int(os.environ.get("PLAN_DIFFUSION_STEPS", str(getattr(config, "diffusion_steps", 10))))
        self._onnx_engine = None

    def __getstate__(self):
        state = self.__dict__.copy()
        # Never pickle unpicklable ORT InferenceSession / CUDA Stream handles
        state["_onnx_engine"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._onnx_engine = None

    def name(self) -> str:
        """
        Inherited.
        """
        return "diffusion_planner"

    def observation_type(self) -> Type[Observation]:
        """
        Inherited.
        """
        return DetectionsTracks

    def _load_checkpoint_state_dict(self, ckpt_path: str) -> Dict[str, torch.Tensor]:
        raw = torch.load(ckpt_path, map_location=self._device)
        if isinstance(raw, torch.nn.Module):
            state_dict = raw.state_dict()
        elif isinstance(raw, dict):
            if self._ema_enabled and "ema_state_dict" in raw:
                state_dict = raw["ema_state_dict"]
            elif "model" in raw:
                state_dict = raw["model"]
            elif "state_dict" in raw:
                state_dict = raw["state_dict"]
            else:
                state_dict = raw
        else:
            raise TypeError(f"Unsupported checkpoint object type: {type(raw)}")

        # Strip optional DDP 'module.' prefix while supporting flat keys too
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {
                (k[len("module."):] if k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }
        return state_dict

    def initialize(self, initialization: PlannerInitialization) -> None:
        """
        Inherited.
        """
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids

        # Reset per-scenario runtime state
        self._plan_dump_idx = 0
        self._replan_counter = 0
        self._cached_traj = None
        self._te_buffer.clear()
        self._te_step_idx = 0
        self._te_gate_triggers = 0

        if self._onnx_dir:
            # Reuse process-level cached ORT session / CUDA Graph inside each worker
            cache_key = (
                self._onnx_dir,
                self._onnx_precision,
                self._onnx_cuda_graph,
                self._onnx_tf32,
                self._device,
            )
            engine = _ONNX_ENGINE_CACHE.get(cache_key)
            if engine is None:
                from deploy.onnx_engine import OnnxDiffusionPlannerEngine

                suffix = "_fp16.onnx" if self._onnx_precision == "fp16" else ".onnx"
                enc_path = os.path.join(self._onnx_dir, f"encoder{suffix}")
                dit_path = os.path.join(self._onnx_dir, f"dit_denoiser{suffix}")
                engine = OnnxDiffusionPlannerEngine(
                    encoder_onnx_path=enc_path,
                    dit_onnx_path=dit_path,
                    config=self._config,
                    device=self._device,
                    enable_cuda_graph=self._onnx_cuda_graph,
                    use_tf32=self._onnx_tf32,
                    fast_solver=True,
                )
                _ONNX_ENGINE_CACHE[cache_key] = engine
            self._onnx_engine = engine
        else:
            if self._ckpt_path is not None:
                model_state_dict = self._load_checkpoint_state_dict(self._ckpt_path)
                self._planner.load_state_dict(model_state_dict)
            else:
                print("load random model")

            self._planner.eval()
            self._planner = self._planner.to(self._device)
        self._initialization = initialization

    def planner_input_to_model_inputs(self, planner_input: PlannerInput) -> Dict[str, torch.Tensor]:
        history = planner_input.history
        traffic_light_data = list(planner_input.traffic_light_data)
        model_inputs = self.data_processor.observation_adapter(
            history, traffic_light_data, self._map_api, self._route_roadblock_ids, self._device
        )

        return model_inputs

    def _apply_temporal_ensemble(self, predictions: np.ndarray, ego0: EgoState) -> np.ndarray:
        """
        Weighted temporal ensembling in world frame across overlapping receding-horizon plans.
        predictions: [T, 3] (x, y, heading) in current ego frame.
        """
        ego0_x = float(ego0.rear_axle.x)
        ego0_y = float(ego0.rear_axle.y)
        ego0_h = float(ego0.rear_axle.heading)

        cur_step = self._te_step_idx
        cur_world = _ego_to_world_poses(predictions, ego0_x, ego0_y, ego0_h)

        # Mode-consistency gating: clear stale buffer if fresh plan diverges sharply
        if self._te_gate_thresh > 0.0 and len(self._te_buffer) > 0:
            prev_step, prev_world = self._te_buffer[-1]
            dt_steps = cur_step - prev_step
            overlap = min(self._te_gate_horizon, cur_world.shape[0], prev_world.shape[0] - dt_steps)
            if dt_steps >= 0 and overlap > 0:
                diff_xy = cur_world[:overlap, :2] - prev_world[dt_steps : dt_steps + overlap, :2]
                max_div = float(np.linalg.norm(diff_xy, axis=-1).max())
                if max_div > self._te_gate_thresh:
                    self._te_buffer.clear()
                    self._te_gate_triggers += 1

        self._te_buffer.append((cur_step, cur_world))
        self._te_step_idx += 1

        if not self._te_frenet_decoupled:
            # Precompute per-entry soft adaptive decay penalties based on near-term divergence
            entry_weights = []
            for past_step, past_world in self._te_buffer:
                age = cur_step - past_step
                soft_penalty = 0.0
                if self._te_soft_gate_k > 0.0 and age > 0:
                    overlap = min(self._te_gate_horizon, cur_world.shape[0], past_world.shape[0] - age)
                    if overlap > 0:
                        diff_xy = cur_world[:overlap, :2] - past_world[age : age + overlap, :2]
                        max_div = float(np.linalg.norm(diff_xy, axis=-1).max())
                        soft_penalty = self._te_soft_gate_k * (max_div ** 2)
                w = float(np.exp(-(self._te_decay * age + soft_penalty)))
                entry_weights.append((past_step, past_world, w))

            T = predictions.shape[0]
            fused_world = np.zeros_like(cur_world)

            for k in range(T):
                target_global_step = cur_step + k + 1
                w_sum = 0.0
                x_acc = 0.0
                y_acc = 0.0
                cos_acc = 0.0
                sin_acc = 0.0

                for past_step, past_world, w in entry_weights:
                    past_k = target_global_step - past_step - 1
                    if 0 <= past_k < past_world.shape[0]:
                        px, py, ph = past_world[past_k]
                        x_acc += w * px
                        y_acc += w * py
                        cos_acc += w * np.cos(ph)
                        sin_acc += w * np.sin(ph)
                        w_sum += w

                fused_world[k, 0] = x_acc / w_sum
                fused_world[k, 1] = y_acc / w_sum
                fused_world[k, 2] = np.arctan2(sin_acc, cos_acc)

            return _world_to_ego_poses(fused_world, ego0_x, ego0_y, ego0_h)

        # ------------------------------------------------------------------
        # P2: Frenet-Decoupled Longitudinal / Lateral Adaptive Soft Gating
        # ------------------------------------------------------------------
        yaw_rate = abs(float(ego0.dynamic_car_state.angular_velocity))
        ego_v = float(ego0.dynamic_car_state.speed)
        ego_lon_acc = float(ego0.dynamic_car_state.rear_axle_acceleration_2d.x)

        lat_h = min(self._te_gate_horizon, predictions.shape[0])
        plan_lat_exc = float(np.max(np.abs(predictions[:lat_h, 1]))) if lat_h > 0 else 0.0
        # Deadzone tuned above straight-road noise (|yr|<=0.04 rad/s, 2s lat<=0.45m)
        # so straight cruising stays identical to IsoTE while lane changes release lag early.
        m_lat = max(0.0, yaw_rate - 0.04) + 0.5 * max(0.0, plan_lat_exc - 0.45)

        # Only boost lon decay during non-braking low-speed launch (protects stopping behind lead)
        m_launch = max(0.0, 1.8 - ego_v) if ego_lon_acc >= -0.2 else 0.0

        eff_lon_decay = self._te_decay + self._te_alpha_launch * m_launch
        eff_lat_decay = self._te_lat_decay + self._te_alpha_lat * m_lat

        # Local tangent/normal unit vectors along the current fresh plan in world frame
        T = predictions.shape[0]
        tang_x = np.cos(cur_world[:, 2])
        tang_y = np.sin(cur_world[:, 2])
        norm_x = -tang_y
        norm_y = tang_x

        decoupled_entries = []
        for past_step, past_world in self._te_buffer:
            age = cur_step - past_step
            pen_lon = 0.0
            pen_lat = 0.0
            if age > 0:
                overlap = min(self._te_gate_horizon, T, past_world.shape[0] - age)
                if overlap > 0:
                    dx = past_world[age : age + overlap, 0] - cur_world[:overlap, 0]
                    dy = past_world[age : age + overlap, 1] - cur_world[:overlap, 1]
                    ds = dx * tang_x[:overlap] + dy * tang_y[:overlap]
                    dn = dx * norm_x[:overlap] + dy * norm_y[:overlap]
                    if self._te_soft_gate_k > 0.0:
                        pen_lon = self._te_soft_gate_k * float(np.max(ds ** 2))
                    if self._te_lat_k > 0.0:
                        pen_lat = self._te_lat_k * float(np.max(dn ** 2))
            w_lon = float(np.exp(-(eff_lon_decay * age + pen_lon)))
            w_lat = float(np.exp(-(eff_lat_decay * age + pen_lat)))
            decoupled_entries.append((past_step, past_world, w_lon, w_lat))

        fused_world = np.zeros_like(cur_world)
        for k in range(T):
            target_global_step = cur_step + k + 1
            cx, cy = cur_world[k, 0], cur_world[k, 1]
            tx, ty = tang_x[k], tang_y[k]
            nx, ny = norm_x[k], norm_y[k]

            w_lon_sum = 0.0
            w_lat_sum = 0.0
            ds_acc = 0.0
            dn_acc = 0.0
            cos_acc = 0.0
            sin_acc = 0.0

            for past_step, past_world, w_lon, w_lat in decoupled_entries:
                past_k = target_global_step - past_step - 1
                if 0 <= past_k < past_world.shape[0]:
                    px, py, ph = past_world[past_k]
                    dx = px - cx
                    dy = py - cy
                    ds_acc += w_lon * (dx * tx + dy * ty)
                    dn_acc += w_lat * (dx * nx + dy * ny)
                    w_lon_sum += w_lon
                    w_lat_sum += w_lat
                    cos_acc += w_lat * np.cos(ph)
                    sin_acc += w_lat * np.sin(ph)

            ds_bar = ds_acc / w_lon_sum
            dn_bar = dn_acc / w_lat_sum
            fused_world[k, 0] = cx + ds_bar * tx + dn_bar * nx
            fused_world[k, 1] = cy + ds_bar * ty + dn_bar * ny
            fused_world[k, 2] = np.arctan2(sin_acc, cos_acc)

        return _world_to_ego_poses(fused_world, ego0_x, ego0_y, ego0_h)

    def _dump_plan(self, predictions: np.ndarray, states: List[InterpolatableState], ego0: EgoState) -> None:
        if not self._plan_dump_dir:
            return
        os.makedirs(self._plan_dump_dir, exist_ok=True)
        lon_acc = np.array([s.dynamic_car_state.rear_axle_acceleration_2d.x for s in states], dtype=np.float64)
        lat_acc = np.array([s.dynamic_car_state.rear_axle_acceleration_2d.y for s in states], dtype=np.float64)
        ego0_pose = np.array(
            [ego0.rear_axle.x, ego0.rear_axle.y, ego0.rear_axle.heading], dtype=np.float64
        )
        out_path = os.path.join(self._plan_dump_dir, f"plan_{self._plan_dump_idx:05d}.npz")
        np.savez(
            out_path,
            pred_xy=predictions[:, :2],
            pred_heading=predictions[:, 2],
            ego0=ego0_pose,
            lon_acc=lon_acc,
            lat_acc=lat_acc,
        )
        self._plan_dump_idx += 1

    def outputs_to_trajectory(self, outputs: Dict[str, torch.Tensor], ego_state_history: Deque[EgoState]) -> List[InterpolatableState]:

        predictions = outputs['prediction'][0, 0].detach().cpu().numpy().astype(np.float64)  # T, 4
        heading = np.arctan2(predictions[:, 3], predictions[:, 2])[..., None]
        predictions = np.concatenate([predictions[..., :2], heading], axis=-1)

        ego0 = ego_state_history[-1]
        if self._temporal_ensemble:
            predictions = self._apply_temporal_ensemble(predictions, ego0)

        states = transform_predictions_to_states(predictions, ego_state_history, self._future_horizon, self._step_interval)
        self._dump_plan(predictions, states, ego0)

        return states

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Inherited.
        """
        if self._replan_every > 1 and self._cached_traj is not None and (self._replan_counter % self._replan_every != 0):
            self._replan_counter += 1
            return self._cached_traj

        inputs = self.planner_input_to_model_inputs(current_input)

        inputs = self.observation_normalizer(inputs)
        if self._onnx_engine is not None:
            _, outputs = self._onnx_engine.predict(inputs, diffusion_steps=self._onnx_diffusion_steps)
        else:
            _, outputs = self._planner(inputs)

        trajectory = InterpolatedTrajectory(
            trajectory=self.outputs_to_trajectory(outputs, current_input.history.ego_states)
        )

        self._cached_traj = trajectory
        self._replan_counter += 1
        return trajectory
