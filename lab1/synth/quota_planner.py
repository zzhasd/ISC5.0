"""Stage 1 deterministic stratified quota planner for ChineseOnebyOne."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


SYNTH_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SYNTH_DIR / "config"


def _expand_counts(counts: dict[str, int]) -> list[str]:
    out: list[str] = []
    for k, v in counts.items():
        out.extend([k] * int(v))
    return out


def _length_bucket(rounds: int, buckets: dict[str, Any]) -> str:
    for bname, cfg in buckets.items():
        if cfg["min_rounds"] <= rounds <= cfg["max_rounds"]:
            return bname
    raise ValueError(f"Rounds {rounds} out of configured range.")


def _sample_rounds_for_track(
    track: str,
    buckets: dict[str, Any],
    rng: random.Random,
) -> list[int]:
    rounds_list: list[int] = []
    for _, cfg in buckets.items():
        cnt = int(cfg[track])
        lo, hi = int(cfg["min_rounds"]), int(cfg["max_rounds"])
        span = list(range(lo, hi + 1))
        # Uniform coverage across every integer round inside the bucket.
        for i in range(cnt):
            rounds_list.append(span[i % len(span)])
    rng.shuffle(rounds_list)
    return rounds_list


def build_specs(mode: str, seed: int) -> list[dict[str, Any]]:
    quota = json.loads((CONFIG_DIR / "quota_matrix.json").read_text(encoding="utf-8"))
    pools = json.loads((CONFIG_DIR / "entity_pools.json").read_text(encoding="utf-8"))
    cfg = quota[mode]
    catalog = quota["scene_catalog"]
    rng = random.Random(seed)

    # Prepare entity queues (shuffle deterministically; max 2 uses per person name).
    person_names = pools["person_names"].copy()
    rng.shuffle(person_names)
    name_queue = person_names + person_names  # up to 2 uses max across dataset

    service_titles = pools["service_titles"].copy()
    rng.shuffle(service_titles)

    companies = pools["companies"].copy()
    rng.shuffle(companies)

    compounds = pools["residential_compounds"].copy()
    rng.shuffle(compounds)

    cities = pools["cities"].copy()
    styles = pools["register_styles"]

    specs: list[dict[str, Any]] = []
    name_idx = 0
    srv_idx = 0
    comp_idx = 0
    cpd_idx = 0
    city_idx = 0

    for track in ("TrackA_social", "TrackB_task"):
        scenes = _expand_counts(cfg["scenes"][track])
        rng.shuffle(scenes)

        if mode == "pilot20":
            rounds_seq = cfg["pilot_exact_rounds"][track].copy()
            rng.shuffle(rounds_seq)
        else:
            rounds_seq = _sample_rounds_for_track(track, cfg["length_buckets"], rng)

        values = _expand_counts(cfg["value_profiles"][track])
        rng.shuffle(values)

        if track == "TrackB_task":
            tb_comp = _expand_counts(cfg["track_b_complexity"])
            rng.shuffle(tb_comp)
        else:
            tb_comp = ["open_social"] * len(scenes)

        channels = cfg["channels"][track]
        hooks = pools["opening_hooks"][track]

        n_track = len(scenes)
        assert n_track == len(rounds_seq) == len(values) == len(tb_comp)

        for i in range(n_track):
            prefix = "soc" if track == "TrackA_social" else "tsk"
            cand_id = f"cand_{prefix}_{i + 1:03d}"
            scene_code = scenes[i]
            rounds = int(rounds_seq[i])
            bucket = _length_bucket(rounds, cfg["length_buckets"])
            value_profile = values[i]
            city_obj = cities[city_idx % len(cities)]
            city_idx += 1
            district = rng.choice(city_obj["districts"])

            b_name = name_queue[name_idx % len(name_queue)]
            name_idx += 1
            if track == "TrackA_social":
                a_name = name_queue[name_idx % len(name_queue)]
                if a_name == b_name:
                    name_idx += 1
                    a_name = name_queue[name_idx % len(name_queue)]
                name_idx += 1
                allowed_ab = [a_name, b_name, a_name[0], b_name[0]]
            else:
                a_title = service_titles[srv_idx % len(service_titles)]
                srv_idx += 1
                allowed_ab = [a_title, b_name, b_name[0] + "先生", b_name[0] + "女士", "工号" + str(1000 + (i * 137) % 8999)]

            company = companies[comp_idx % len(companies)]
            comp_idx += 1
            compound = compounds[cpd_idx % len(compounds)]
            cpd_idx += 1

            subscene = rng.choice(catalog[scene_code]["subscenes"])
            specs.append(
                {
                    "cand_id": cand_id,
                    "track": track,
                    "split": "social" if track == "TrackA_social" else "task",
                    "scene_code": scene_code,
                    "scene_name": catalog[scene_code]["name"],
                    "subscene_hint": subscene,
                    "target_rounds": rounds,
                    "length_bucket": bucket,
                    "value_profile": value_profile,
                    "task_complexity": tb_comp[i],
                    "channel": channels[i % len(channels)],
                    "city": city_obj["city"],
                    "city_tier": city_obj["tier"],
                    "district": district,
                    "register_style": styles[(i + city_idx) % len(styles)],
                    "opening_hook_hint": hooks[(i + comp_idx) % len(hooks)],
                    "need_reversal": False,
                    "need_e3_trap": False,
                    "a_persona_name": allowed_ab[0],
                    "b_persona_name": b_name,
                    "allowed_ab_names": allowed_ab,
                    "entity_seeds": [
                        f"{city_obj['city']}{district}",
                        company,
                        compound,
                        pools["virtual_codes"]["masked_phones"][i % len(pools["virtual_codes"]["masked_phones"])],
                    ],
                }
            )

    # Assign long-range reversals primarily to L2/L3/L4 non-control conversations.
    eligible_rev = [
        s for s in specs if s["length_bucket"] in ("L2", "L3", "L4") and s["value_profile"] != "low_leakage_control"
    ]
    rng.shuffle(eligible_rev)
    for s in eligible_rev[: int(cfg["reversal_count"])]:
        s["need_reversal"] = True

    # Assign natural E3 traps primarily to non-control conversations.
    eligible_e3 = [s for s in specs if s["value_profile"] != "low_leakage_control"]
    rng.shuffle(eligible_e3)
    for s in eligible_e3[: int(cfg["e3_trap_count"])]:
        s["need_e3_trap"] = True

    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic dialogue specs.")
    parser.add_argument("--mode", choices=("pilot20", "full260"), default="pilot20")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    specs = build_specs(args.mode, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in specs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(specs)} specs ({args.mode}) -> {args.out}")


if __name__ == "__main__":
    main()
