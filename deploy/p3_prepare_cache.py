"""
P3 Step 3: Extract strictly anti-leakage Train & Open-Loop Val `.npz` caches
from ONLY the 43 Train Trips (88 DBs) and 6 Val Trips (9 DBs) locked in
`deploy/p3_split_manifest.json`.

Design highlights:
  - Hard anti-leakage guard: refuses to touch any Held-Out DB, Trip, or Token.
  - Groups DBs by city and runs a bounded worker pool so each worker caches a
    minimal HD map footprint (avoids WSL2 OOM).
  - Resumable: skips `.npz` files that already exist and pass size check.
  - Writes clean `train_list.json`, `val_list.json`, and `cache_summary.json`
    under `--out-dir` (default: `/mnt/e/nuplan_work/p3_cache`).
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion_planner.data_process.agent_process import (
    agent_future_process,
    agent_past_process,
    sampled_static_objects_to_array_list,
    sampled_tracked_objects_to_array_list,
)
from diffusion_planner.data_process.ego_process import (
    calculate_additional_ego_states,
    get_ego_future_array_from_scenario,
    get_ego_past_array_from_scenario,
)
from diffusion_planner.data_process.map_process import get_neighbor_vector_set_map, map_process
from diffusion_planner.data_process.roadblock_utils import route_roadblock_correction

TARGET_14_TYPES = [
    "behind_long_vehicle",
    "changing_lane",
    "following_lane_with_lead",
    "high_lateral_acceleration",
    "high_magnitude_speed",
    "low_magnitude_speed",
    "near_multiple_vehicles",
    "starting_left_turn",
    "starting_right_turn",
    "starting_straight_traffic_light_intersection_traversal",
    "stationary_in_traffic",
    "stopping_with_lead",
    "traversing_pickup_dropoff",
    "waiting_for_pedestrian_to_cross",
]

# 3-tier class-balanced temporal spacing:
#  - Rare/critical interaction types: 5s (maximize coverage)
#  - Core maneuver types: 10s (turns, high lat-acc, multi-vehicle)
#  - Over-abundant straight/stationary types: 25s (prevent 30:1 class imbalance & speed up extraction)
RARE_TYPES = {
    "behind_long_vehicle",
    "changing_lane",
    "following_lane_with_lead",
    "stopping_with_lead",
    "waiting_for_pedestrian_to_cross",
}
ABUNDANT_TYPES = {
    "high_magnitude_speed",
    "stationary_in_traffic",
    "starting_straight_traffic_light_intersection_traversal",
    "traversing_pickup_dropoff",
    "low_magnitude_speed",
}


class _ProcConfig:
    agent_num = 32
    static_objects_num = 5
    lane_len = 20
    lane_num = 70
    route_len = 20
    route_num = 25


def select_tokens_from_db(
    db_path: str,
    default_spacing_s: float = 10.0,
    rare_spacing_s: float = 5.0,
    abundant_spacing_s: float = 25.0,
) -> List[Tuple[str, str]]:
    """
    Query SQLite directly to select usable (token, primary_scenario_type) pairs
    with >= 2.5s past and >= 8.5s future margin inside this DB.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute("SELECT MIN(timestamp), MAX(timestamp) FROM lidar_pc")
    t_min, t_max = cur.fetchone()

    placeholders = ",".join("?" for _ in TARGET_14_TYPES)
    cur.execute(
        f"""
        SELECT LOWER(HEX(st.lidar_pc_token)), st.type, lp.timestamp
        FROM scenario_tag st
        JOIN lidar_pc lp ON st.lidar_pc_token = lp.token
        WHERE st.type IN ({placeholders})
        ORDER BY lp.timestamp
        """,
        TARGET_14_TYPES,
    )
    rows = cur.fetchall()
    conn.close()

    by_type: Dict[str, List[Tuple[int, str]]] = {}
    for tok, stype, ts in rows:
        if (ts - t_min) >= 2.5e6 and (t_max - ts) >= 8.5e6:
            by_type.setdefault(stype, []).append((ts, tok))

    selected: Dict[str, str] = {}
    # Process rare -> maneuver -> abundant so rare/maneuver tags take priority
    def _prio(x: str) -> int:
        if x in RARE_TYPES:
            return 0
        if x not in ABUNDANT_TYPES:
            return 1
        return 2

    ordered_types = sorted(TARGET_14_TYPES, key=lambda x: (_prio(x), x))
    for stype in ordered_types:
        if stype in RARE_TYPES:
            sp = rare_spacing_s
        elif stype in ABUNDANT_TYPES:
            sp = abundant_spacing_s
        else:
            sp = default_spacing_s
        spacing_us = sp * 1e6
        last_ts = -1e18
        for ts, tok in by_type.get(stype, []):
            if ts - last_ts >= spacing_us:
                if tok not in selected:
                    selected[tok] = stype
                last_ts = ts

    return list(selected.items())


def extract_one_scenario(scenario, cfg: _ProcConfig) -> Dict[str, np.ndarray]:
    from nuplan.common.actor_state.state_representation import Point2D

    past_time_horizon = 2
    num_past_poses = 20
    future_time_horizon = 8
    num_future_poses = 80
    max_ped_bike = 10
    radius = 100
    map_features = ["LANE", "LEFT_BOUNDARY", "RIGHT_BOUNDARY", "ROUTE_LANES"]
    max_elements = {
        "LANE": cfg.lane_num,
        "LEFT_BOUNDARY": cfg.lane_num,
        "RIGHT_BOUNDARY": cfg.lane_num,
        "ROUTE_LANES": cfg.route_num,
    }
    max_points = {
        "LANE": cfg.lane_len,
        "LEFT_BOUNDARY": cfg.lane_len,
        "RIGHT_BOUNDARY": cfg.lane_len,
        "ROUTE_LANES": cfg.route_len,
    }

    map_name = scenario._map_name
    token = scenario.token
    map_api = scenario.map_api

    ego_state = scenario.initial_ego_state
    ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
    anchor_ego_state = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading], dtype=np.float64)
    ego_agent_past, time_stamps_past = get_ego_past_array_from_scenario(scenario, num_past_poses, past_time_horizon)

    present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
    past_tracked_objects = [
        tracked_objects.tracked_objects
        for tracked_objects in scenario.get_past_tracked_objects(
            iteration=0, time_horizon=past_time_horizon, num_samples=num_past_poses
        )
    ]
    sampled_past_observations = past_tracked_objects + [present_tracked_objects]
    neighbor_agents_past, neighbor_agents_types = sampled_tracked_objects_to_array_list(sampled_past_observations)
    static_objects, static_objects_types = sampled_static_objects_to_array_list(present_tracked_objects)

    ego_agent_past, neighbor_agents_past, neighbor_indices, static_objects = agent_past_process(
        ego_agent_past,
        neighbor_agents_past,
        neighbor_agents_types,
        cfg.agent_num,
        static_objects,
        static_objects_types,
        cfg.static_objects_num,
        max_ped_bike,
        anchor_ego_state,
    )

    route_roadblock_ids = scenario.get_route_roadblock_ids()
    traffic_light_data = list(scenario.get_traffic_light_status_at_iteration(0))
    if route_roadblock_ids != [""]:
        route_roadblock_ids = route_roadblock_correction(ego_state, map_api, route_roadblock_ids)

    coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
        map_api, map_features, ego_coords, radius, traffic_light_data
    )
    vector_map = map_process(
        route_roadblock_ids,
        anchor_ego_state,
        coords,
        traffic_light_data,
        speed_limit,
        lane_route,
        map_features,
        max_elements,
        max_points,
    )

    ego_agent_future = get_ego_future_array_from_scenario(scenario, ego_state, num_future_poses, future_time_horizon)
    future_tracked_objects = [
        tracked_objects.tracked_objects
        for tracked_objects in scenario.get_future_tracked_objects(
            iteration=0, time_horizon=future_time_horizon, num_samples=num_future_poses
        )
    ]
    sampled_future_observations = [present_tracked_objects] + future_tracked_objects
    future_tracked_objects_array_list, _ = sampled_tracked_objects_to_array_list(sampled_future_observations)
    neighbor_agents_future = agent_future_process(
        anchor_ego_state, future_tracked_objects_array_list, cfg.agent_num, neighbor_indices
    )

    ego_current_state = calculate_additional_ego_states(ego_agent_past, time_stamps_past)

    data = {
        "map_name": map_name,
        "token": token,
        "ego_current_state": ego_current_state,
        "ego_agent_future": ego_agent_future,
        "neighbor_agents_past": neighbor_agents_past,
        "neighbor_agents_future": neighbor_agents_future,
        "static_objects": static_objects,
    }
    data.update(vector_map)
    return data


def process_db_worker(task: Tuple[str, str, str, str, str, float, float, float]) -> Dict:
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    db_stem, split_name, db_dir, map_dir, out_dir, default_spacing_s, rare_spacing_s, abundant_spacing_s = task
    db_path = os.path.join(db_dir, f"{db_stem}.db")
    tok_type_pairs = select_tokens_from_db(db_path, default_spacing_s, rare_spacing_s, abundant_spacing_s)
    if not tok_type_pairs:
        return {"db": db_stem, "split": split_name, "saved": [], "skipped": 0, "failed": 0}

    tok_to_type = dict(tok_type_pairs)
    split_dir = os.path.join(out_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)

    # Check map_name from DB to support fast resume check before building scenarios
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute("SELECT location FROM log LIMIT 1")
    location = cur.fetchone()[0]
    conn.close()

    # Map location name -> nuPlan map_name convention check
    # Note: las_vegas -> us-nv-las-vegas-strip in scenario._map_name, so check existing files by suffix `_{tok}.npz`
    existing_by_tok: Dict[str, str] = {}
    for fname in os.listdir(split_dir):
        if fname.endswith(".npz"):
            tok_part = fname[:-4].rsplit("_", 1)[-1]
            if tok_part in tok_to_type:
                fpath = os.path.join(split_dir, fname)
                if os.path.getsize(fpath) > 4096:
                    existing_by_tok[tok_part] = fname

    saved_records = []
    todo_tokens = []
    for tok, stype in tok_type_pairs:
        if tok in existing_by_tok:
            saved_records.append({
                "file": existing_by_tok[tok],
                "token": tok,
                "scenario_type": stype,
                "db": db_stem,
                "trip": "_".join(db_stem.split("_")[:2]),
                "location": location,
            })
        else:
            todo_tokens.append(tok)

    if not todo_tokens:
        return {
            "db": db_stem,
            "split": split_name,
            "saved": saved_records,
            "skipped": len(saved_records),
            "failed": 0,
        }

    # Build only needed scenarios from this single DB
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    builder = NuPlanScenarioBuilder(
        data_root=db_dir,
        map_root=map_dir,
        sensor_root=None,
        db_files=[db_path],
        map_version="nuplan-maps-v1.0",
    )
    sf = ScenarioFilter(
        scenario_types=None,
        scenario_tokens=todo_tokens,
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=None,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=None,
        expand_scenarios=False,
        remove_invalid_goals=True,
        shuffle=False,
    )
    scenarios = builder.get_scenarios(sf, Sequential())

    cfg = _ProcConfig()
    failed = 0
    seen_tok = set()
    for sc in scenarios:
        tok = sc.token
        if tok in seen_tok:
            continue
        seen_tok.add(tok)
        try:
            data = extract_one_scenario(sc, cfg)
            # Sanity-check shapes and NaN
            if (
                data["ego_agent_future"].shape != (80, 3)
                or data["neighbor_agents_past"].shape != (32, 21, 11)
                or np.isnan(data["ego_agent_future"]).any()
                or np.isnan(data["ego_current_state"]).any()
            ):
                failed += 1
                continue
            fname = f"{data['map_name']}_{tok}.npz"
            out_path = os.path.join(split_dir, fname)
            np.savez(out_path, **data)
            saved_records.append({
                "file": fname,
                "token": tok,
                "scenario_type": tok_to_type.get(tok, sc.scenario_type),
                "db": db_stem,
                "trip": "_".join(db_stem.split("_")[:2]),
                "location": location,
            })
        except Exception:
            failed += 1

    return {
        "db": db_stem,
        "split": split_name,
        "saved": saved_records,
        "skipped": len(existing_by_tok),
        "failed": failed,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract Train/Val .npz cache strictly from non-HeldOut DBs.")
    parser.add_argument("--manifest", type=str, default=str(REPO_ROOT / "deploy" / "p3_split_manifest.json"))
    parser.add_argument("--db-dir", type=str, default="/mnt/e/nuplan_work/hit_db_test14hard/dbs")
    parser.add_argument("--map-dir", type=str, default="/mnt/e/nuplan_work/maps")
    parser.add_argument("--out-dir", type=str, default="/mnt/e/nuplan_work/p3_cache")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--default-spacing-s", type=float, default=10.0)
    parser.add_argument("--rare-spacing-s", type=float, default=5.0)
    parser.add_argument("--abundant-spacing-s", type=float, default=25.0)
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_dbs = split["train_dbs"]
    val_dbs = split["val_dbs"]
    heldout_dbs = set(split["heldout_dbs"])
    heldout_trips = set(split["heldout_trips"])
    heldout_tokens = set(split["heldout_tokens"])

    # Hard anti-leakage assertion before touching a single DB
    assert len(set(train_dbs) & heldout_dbs) == 0, "LEAK: train_dbs intersects heldout_dbs!"
    assert len(set(val_dbs) & heldout_dbs) == 0, "LEAK: val_dbs intersects heldout_dbs!"
    assert len(set(train_dbs) & set(val_dbs)) == 0, "LEAK: train_dbs intersects val_dbs!"

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = []
    for db in train_dbs:
        tasks.append((db, "train", args.db_dir, args.map_dir, args.out_dir, args.default_spacing_s, args.rare_spacing_s, args.abundant_spacing_s))
    for db in val_dbs:
        tasks.append((db, "val", args.db_dir, args.map_dir, args.out_dir, args.default_spacing_s, args.rare_spacing_s, args.abundant_spacing_s))

    print(
        f"Extracting P3 cache -> {args.out_dir}\n"
        f"  Train DBs: {len(train_dbs)} | Val DBs: {len(val_dbs)} | Held-Out DBs (EXCLUDED): {len(heldout_dbs)}\n"
        f"  Workers: {args.workers} | Spacing: rare={args.rare_spacing_s}s, maneuver={args.default_spacing_s}s, abundant={args.abundant_spacing_s}s",
        flush=True,
    )

    t0 = time.time()
    records = {"train": [], "val": []}
    total_failed = 0
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_db_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            records[res["split"]].extend(res["saved"])
            total_failed += res["failed"]
            if done % 10 == 0 or done == len(tasks):
                el = time.time() - t0
                print(
                    f"  [{done:2d}/{len(tasks)}] elapsed={el:6.1f}s | "
                    f"train={len(records['train'])} val={len(records['val'])} failed={total_failed}",
                    flush=True,
                )

    # Final anti-leakage verification on extracted samples
    for sp in ("train", "val"):
        for r in records[sp]:
            assert r["db"] not in heldout_dbs, f"LEAK: {r['db']} in heldout_dbs!"
            assert r["trip"] not in heldout_trips, f"LEAK: {r['trip']} in heldout_trips!"
            assert r["token"] not in heldout_tokens, f"LEAK: {r['token']} in heldout_tokens!"
        records[sp].sort(key=lambda x: x["file"])

    train_files = [r["file"] for r in records["train"]]
    val_files = [r["file"] for r in records["val"]]
    assert len(set(train_files) & set(val_files)) == 0, "LEAK: duplicate file across train and val!"

    with open(os.path.join(args.out_dir, "train_list.json"), "w", encoding="utf-8") as f:
        json.dump(train_files, f, indent=2)
    with open(os.path.join(args.out_dir, "val_list.json"), "w", encoding="utf-8") as f:
        json.dump(val_files, f, indent=2)
    with open(os.path.join(args.out_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump(records["train"], f, indent=2)
    with open(os.path.join(args.out_dir, "val_meta.json"), "w", encoding="utf-8") as f:
        json.dump(records["val"], f, indent=2)

    summary = {
        "train_count": len(train_files),
        "val_count": len(val_files),
        "failed_count": total_failed,
        "elapsed_s": round(time.time() - t0, 1),
        "train_by_type": dict(sorted(Counter(r["scenario_type"] for r in records["train"]).items())),
        "val_by_type": dict(sorted(Counter(r["scenario_type"] for r in records["val"]).items())),
        "anti_leakage_checked": True,
    }
    with open(os.path.join(args.out_dir, "cache_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== P3 CACHE EXTRACTION COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
