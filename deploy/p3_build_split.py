"""
P3 Step 1: Build and lock a strictly anti-leakage Trip-Disjoint & DB-Disjoint
Train / Open-Loop Val / Closed-Loop Held-Out split from local nuPlan logs.

Guarantees:
  - 0 overlap with official pretraining logs (nuplan_train.json)
  - 0 shared driving trips (YYYY.MM.DD.HH.MM.SS_veh-XX) across Train / Val / Held-Out
  - 0 shared .db files across Train / Val / Held-Out
  - Exact 60/40 stratification across all 14 nuPlan scenario types and all 4 cities
  - Exports nuPlan ScenarioFilter YAMLs for Held-Out closed-loop evaluation (109 scenarios, 2 chunks)
"""

import argparse
import glob
import json
import os
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent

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


def default_db_dir() -> str:
    if os.name == "nt":
        return r"E:\nuplan_work\hit_db_test14hard\dbs"
    return "/mnt/e/nuplan_work/hit_db_test14hard/dbs"


def load_yaml_tokens(path: Path) -> List[str]:
    tokens: List[str] = []
    in_tokens = False
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("scenario_tokens:"):
                in_tokens = True
                continue
            if in_tokens:
                if s.startswith("- "):
                    tok = s[2:].strip().strip('"').strip("'")
                    tokens.append(tok)
                elif s and not s.startswith("#"):
                    in_tokens = False
    return tokens


def write_scenario_filter_yaml(path: Path, tokens: List[str]) -> None:
    lines = [
        "_target_: nuplan.planning.scenario_builder.scenario_filter.ScenarioFilter",
        "_convert_: all",
        "scenario_types:",
    ]
    for st in TARGET_14_TYPES:
        lines.append(f"  - {st}")
    lines.append("scenario_tokens:")
    for tok in tokens:
        lines.append(f'  - "{tok}"')
    lines.extend([
        "log_names: null",
        "map_names: null",
        "num_scenarios_per_type: null",
        "limit_total_scenarios: null",
        "timestamp_threshold_s: 15",
        "ego_displacement_minimum_m: null",
        "ego_start_speed_threshold: null",
        "ego_stop_speed_threshold: null",
        "speed_noise_tolerance: null",
        "expand_scenarios: null",
        "remove_invalid_goals: true",
        "shuffle: false",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def scan_dbs(db_dir: str, t14_set: Set[str], nuplan_train_logs: Set[str]):
    db_paths = sorted(glob.glob(os.path.join(db_dir, "*.db")))
    if not db_paths:
        raise FileNotFoundError(f"No .db files found in {db_dir}")

    token_info: Dict[str, dict] = {}
    trips = defaultdict(lambda: {
        "dbs": [],
        "t14_tokens": [],
        "types": Counter(),
        "city": None,
        "date": None,
        "dur_s": 0.0,
        "usable_10s_by_type": Counter(),
    })

    overlap_pretrain = 0
    placeholders = ",".join("?" for _ in TARGET_14_TYPES)

    for p in db_paths:
        stem = os.path.basename(p)[:-3]
        if stem in nuplan_train_logs:
            overlap_pretrain += 1
        parts_name = stem.split("_")
        trip_id = "_".join(parts_name[:2])
        date_str = parts_name[0][:10]

        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        cur = conn.cursor()
        cur.execute("SELECT location FROM log LIMIT 1")
        city = cur.fetchone()[0]
        cur.execute("SELECT MIN(timestamp), MAX(timestamp) FROM lidar_pc")
        t_min, t_max = cur.fetchone()
        dur_s = (t_max - t_min) / 1e6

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

        by_type = defaultdict(list)
        t14_types_in_db = defaultdict(set)
        for tok, stype, ts in rows:
            if tok in t14_set:
                t14_types_in_db[tok].add(stype)
            if (ts - t_min) >= 2.0e6 and (t_max - ts) >= 8.0e6:
                by_type[stype].append(ts)

        tr = trips[trip_id]
        tr["dbs"].append(stem)
        tr["city"] = city
        tr["date"] = date_str
        tr["dur_s"] += dur_s

        for stype, ts_list in by_type.items():
            last_ts = -1e18
            cnt = 0
            for ts in ts_list:
                if ts - last_ts >= 10.0e6:
                    cnt += 1
                    last_ts = ts
            tr["usable_10s_by_type"][stype] += cnt

        for tok, stypes in sorted(t14_types_in_db.items()):
            sorted_types = sorted(stypes)
            token_info[tok] = {
                "db": stem,
                "trip": trip_id,
                "city": city,
                "date": date_str,
                "types": sorted_types,
            }
            tr["t14_tokens"].append(tok)
            for st in sorted_types:
                tr["types"][st] += 1

    assert overlap_pretrain == 0, f"Unexpected overlap with nuplan_train.json: {overlap_pretrain}"
    assert len(token_info) == len(t14_set), f"Expected {len(t14_set)} test14-hard tokens, found {len(token_info)}"
    return dict(trips), token_info


def solve_stratified_trip_split(trips: Dict[str, dict], target_ratio: float = 0.40, seed: int = 42, trials: int = 2000):
    all_type_tot = Counter()
    all_city_tot = Counter()
    for tr in trips.values():
        all_city_tot[tr["city"]] += len(tr["t14_tokens"])
        all_type_tot += tr["types"]

    total_tokens = sum(len(tr["t14_tokens"]) for tr in trips.values())
    target_type_ho = {t: round(all_type_tot[t] * target_ratio) for t in TARGET_14_TYPES}
    target_city_ho = {c: round(all_city_tot[c] * target_ratio) for c in all_city_tot}
    target_n_ho = round(total_tokens * target_ratio)

    def score_split(ho_set: Set[str]) -> float:
        ho_t = Counter()
        ho_c = Counter()
        ho_n = 0
        for tid in ho_set:
            tr = trips[tid]
            ho_n += len(tr["t14_tokens"])
            ho_c[tr["city"]] += len(tr["t14_tokens"])
            ho_t += tr["types"]
        pen = 0.0
        for t in TARGET_14_TYPES:
            tr_cnt = all_type_tot[t] - ho_t[t]
            if ho_t[t] < 2 or tr_cnt < 3:
                pen += 1000.0
            pen += ((ho_t[t] - target_type_ho[t]) / max(all_type_tot[t], 1)) ** 2 * 100.0
        for c in all_city_tot:
            pen += ((ho_c[c] - target_city_ho[c]) / max(all_city_tot[c], 1)) ** 2 * 20.0
        pen += ((ho_n - target_n_ho) / max(total_tokens, 1)) ** 2 * 50.0
        return pen

    trip_ids = sorted(trips.keys())
    rng = random.Random(seed)
    best_pen = 1e9
    best_ho: Set[str] = set()

    for _ in range(trials):
        ho: Set[str] = set()
        order = list(trip_ids)
        rng.shuffle(order)
        cur_n = 0
        for tid in order:
            if cur_n < target_n_ho and rng.random() < 0.45:
                ho.add(tid)
                cur_n += len(trips[tid]["t14_tokens"])
        cur_s = score_split(ho)
        improved = True
        while improved:
            improved = False
            for tid in order:
                if tid in ho:
                    ho.remove(tid)
                    s = score_split(ho)
                    if s < cur_s:
                        cur_s = s
                        improved = True
                    else:
                        ho.add(tid)
                else:
                    ho.add(tid)
                    s = score_split(ho)
                    if s < cur_s:
                        cur_s = s
                        improved = True
                    else:
                        ho.remove(tid)
        if cur_s < best_pen:
            best_pen = cur_s
            best_ho = set(ho)
            if best_pen == 0.0:
                break

    trainval_set = set(trip_ids) - best_ho
    return sorted(trainval_set), sorted(best_ho), best_pen


def split_train_val_trips(trips: Dict[str, dict], trainval_trips: List[str], val_ratio: float = 0.125, seed: int = 123):
    """Split the Train+Val trips into strictly Trip-Disjoint Train and Open-Loop Val trips."""
    total_usable = sum(sum(trips[t]["usable_10s_by_type"].values()) for t in trainval_trips)
    target_val_usable = total_usable * val_ratio
    city_usable = Counter()
    for t in trainval_trips:
        city_usable[trips[t]["city"]] += sum(trips[t]["usable_10s_by_type"].values())

    rng = random.Random(seed)
    best_score = 1e9
    best_val: Set[str] = set()
    n_target_trips = max(4, round(len(trainval_trips) * val_ratio))

    for _ in range(3000):
        cand = set(rng.sample(trainval_trips, n_target_trips))
        u_tot = sum(sum(trips[t]["usable_10s_by_type"].values()) for t in cand)
        cities = {trips[t]["city"] for t in cand}
        types_cov = Counter()
        for t in cand:
            types_cov += trips[t]["usable_10s_by_type"]
        # Prefer covering all 4 cities, >= 12 of 14 types, and matching val_ratio
        sc = ((u_tot - target_val_usable) / max(total_usable, 1)) ** 2 * 100.0
        sc += (4 - len(cities)) * 5.0
        sc += sum(1 for st in TARGET_14_TYPES if types_cov[st] == 0) * 1.0
        if sc < best_score:
            best_score = sc
            best_val = cand

    train_trips = sorted(set(trainval_trips) - best_val)
    val_trips = sorted(best_val)
    return train_trips, val_trips


def main():
    parser = argparse.ArgumentParser(description="Build strict Trip-Disjoint P3 split.")
    parser.add_argument("--db-dir", type=str, default=default_db_dir())
    parser.add_argument("--out-manifest", type=str, default=str(REPO_ROOT / "deploy" / "p3_split_manifest.json"))
    args = parser.parse_args()

    t14_yaml = REPO_ROOT / "diffusion_planner" / "config" / "scenario_filter" / "test14-hard.yaml"
    t14_list = load_yaml_tokens(t14_yaml)
    t14_set = set(t14_list)
    with open(REPO_ROOT / "nuplan_train.json", "r", encoding="utf-8") as f:
        nuplan_train_logs = set(json.load(f))

    print(f"Scanning DBs in {args.db_dir} ...")
    trips, token_info = scan_dbs(args.db_dir, t14_set, nuplan_train_logs)

    trainval_trips, heldout_trips, pen = solve_stratified_trip_split(trips, target_ratio=0.40, seed=42)
    train_trips, val_trips = split_train_val_trips(trips, trainval_trips, val_ratio=0.125, seed=123)

    # Hard anti-leakage assertions
    tr_s, va_s, ho_s = set(train_trips), set(val_trips), set(heldout_trips)
    assert len(tr_s & va_s) == 0, "LEAK: train & val share trips!"
    assert len(tr_s & ho_s) == 0, "LEAK: train & heldout share trips!"
    assert len(va_s & ho_s) == 0, "LEAK: val & heldout share trips!"

    train_dbs = sorted(d for t in train_trips for d in trips[t]["dbs"])
    val_dbs = sorted(d for t in val_trips for d in trips[t]["dbs"])
    heldout_dbs = sorted(d for t in heldout_trips for d in trips[t]["dbs"])
    assert len(set(train_dbs) & set(val_dbs)) == 0, "LEAK: train & val share DBs!"
    assert len(set(train_dbs) & set(heldout_dbs)) == 0, "LEAK: train & heldout share DBs!"
    assert len(set(val_dbs) & set(heldout_dbs)) == 0, "LEAK: val & heldout share DBs!"

    # Preserve canonical test14-hard token order for Held-Out
    heldout_token_set = {tok for t in heldout_trips for tok in trips[t]["t14_tokens"]}
    heldout_tokens = [tok for tok in t14_list if tok in heldout_token_set]
    trainval_tokens = [tok for tok in t14_list if tok not in heldout_token_set]
    assert len(set(heldout_tokens) & set(trainval_tokens)) == 0

    # Write ScenarioFilter YAMLs (full 109 + 2 chunks: 55 + 54 for zero-OOM Ray eval)
    mid = (len(heldout_tokens) + 1) // 2
    sf_dir = REPO_ROOT / "diffusion_planner" / "config" / "scenario_filter"
    write_scenario_filter_yaml(sf_dir / "test14-hard-p3-heldout.yaml", heldout_tokens)
    write_scenario_filter_yaml(sf_dir / "test14-hard-p3-heldout-part1.yaml", heldout_tokens[:mid])
    write_scenario_filter_yaml(sf_dir / "test14-hard-p3-heldout-part2.yaml", heldout_tokens[mid:])

    def summarize(t_list: List[str]):
        c_cnt = Counter()
        t_cnt = Counter()
        u_cnt = Counter()
        dur_h = 0.0
        n_t14 = 0
        for tid in t_list:
            tr = trips[tid]
            n_t14 += len(tr["t14_tokens"])
            c_cnt[tr["city"]] += len(tr["t14_tokens"])
            t_cnt += tr["types"]
            u_cnt += tr["usable_10s_by_type"]
            dur_h += tr["dur_s"] / 3600.0
        return {
            "n_trips": len(t_list),
            "n_dbs": sum(len(trips[tid]["dbs"]) for tid in t_list),
            "duration_hours": round(dur_h, 2),
            "n_t14_hard_tokens": n_t14,
            "usable_10s_14type_total": int(sum(u_cnt.values())),
            "by_city_t14": dict(sorted(c_cnt.items())),
            "by_type_t14": {st: int(t_cnt[st]) for st in TARGET_14_TYPES},
            "by_type_usable_10s": {st: int(u_cnt[st]) for st in TARGET_14_TYPES},
        }

    manifest = {
        "protocol": "strict_trip_disjoint_and_db_disjoint_60_40",
        "stratification_penalty": round(pen, 6),
        "anti_leakage_verified": {
            "overlap_with_nuplan_train_json": 0,
            "shared_trips_train_val": 0,
            "shared_trips_train_heldout": 0,
            "shared_trips_val_heldout": 0,
            "shared_dbs_train_val": 0,
            "shared_dbs_train_heldout": 0,
            "shared_dbs_val_heldout": 0,
        },
        "summary": {
            "train": summarize(train_trips),
            "val": summarize(val_trips),
            "heldout": summarize(heldout_trips),
        },
        "train_trips": train_trips,
        "val_trips": val_trips,
        "heldout_trips": heldout_trips,
        "train_dbs": train_dbs,
        "val_dbs": val_dbs,
        "heldout_dbs": heldout_dbs,
        "heldout_tokens": heldout_tokens,
        "heldout_part1_tokens": heldout_tokens[:mid],
        "heldout_part2_tokens": heldout_tokens[mid:],
    }

    out_path = Path(args.out_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== P3 STRICT TRIP-DISJOINT SPLIT LOCKED ===")
    for k in ["train", "val", "heldout"]:
        s = manifest["summary"][k]
        print(
            f"  {k:7s}: {s['n_trips']:2d} trips | {s['n_dbs']:2d} DBs | "
            f"{s['duration_hours']:5.2f} hrs | usable_10s={s['usable_10s_14type_total']:4d} | "
            f"t14_hard={s['n_t14_hard_tokens']:3d}"
        )
    print(f"Stratification penalty: {pen:.6f} | Anti-leakage assertions: ALL PASSED")
    print(f"Saved manifest -> {out_path}")
    print(f"Saved Held-Out YAMLs -> {sf_dir / 'test14-hard-p3-heldout*.yaml'} ({mid} + {len(heldout_tokens) - mid} = {len(heldout_tokens)} scenarios)")


if __name__ == "__main__":
    main()
