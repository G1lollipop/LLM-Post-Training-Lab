"""E11, offline part: why are answers longer after GRPO? Reads saved E10 predictions on the CPU."""
import argparse
import json
import os
from pathlib import Path
import random

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # An empty value does not hide the GPU on Windows.

import numpy as np

from e10_data import HERE, IDS, check, load, read
from e10_report import describe, load_set
from e11_detectors import measure

RUNS = [f"seed-{seed}" for seed in range(43, 48)]
MODELS = ["sft", *RUNS]
LABELS = HERE / "e11_labels.json"
STRATA = dict(loop=20, repeat=20, long=20, other=40)
LONG = 200


def load_rows(root):
    """The primary-set answers of all six models, checked against the published E10 results."""
    ids, published = read(IDS)["fresh"], read(HERE / "e10_results.json")
    rows = {}
    for name in MODELS:
        sha = (read(HERE / "e10_plan.json")["model"]["sft_files"]["adapter_model.safetensors"] if name == "sft"
               else published["jobs"][name]["training"]["adapter_sha256"])
        rows[name] = load_set(Path(root) / name / "eval/fresh", ids, sha)[0]
        fresh = published["results"]["fresh"]
        expected = fresh["sft"] if name == "sft" else fresh["runs"][name]
        check(all(expected[k] == v for k, v in describe(rows[name]).items()), f"{name} differs from e10_results.json")
    return rows


def stratum(row, features):
    return ("loop" if features["loop"] else "repeat" if features["repeated"] else
            "long" if row["tokens"] >= LONG else "other")


def draw_sample(rows, features):
    """A fixed random sample per stratum, shuffled so that a reader cannot see the stratum."""
    pools = {name: [] for name in STRATA}
    for model in MODELS:
        for i, row in enumerate(rows[model]):
            pools[stratum(row, features[model][i])].append((model, i))
    rng = random.Random(11)
    picked = [(name, *item) for name, size in STRATA.items() for item in rng.sample(pools[name], size)]
    rng.shuffle(picked)
    return picked, {name: len(pool) for name, pool in pools.items()}
