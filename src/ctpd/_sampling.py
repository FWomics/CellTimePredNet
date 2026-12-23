"""Mainline sampling with the approved small-candidate limit."""
import random
from collections import defaultdict

from .sequences import build_stage_sequences


def training_candidates(samples):
    return build_stage_sequences([s["id"] for s in samples if s["split"] == "train"])


def sample_epoch(candidates, samples, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for context in candidates:
        buckets[len(context)].append(context)
    singles = buckets[1]
    quota = len(singles)
    selected = {length: rng.sample(items, min(quota, len(items)))
                for length, items in sorted(buckets.items()) if length != 1}
    stages = defaultdict(list)
    lookup = {s["id"]: s for s in samples}
    for context in singles:
        stages[lookup[context[0]]["stage"]].append(context)
    maximum = max(map(len, stages.values()))
    selected[1] = [rows[i % len(rows)] for _, rows in sorted(stages.items()) for i in range(maximum)]
    return [context for length in sorted(selected) for context in selected[length]]


def inference_candidates(samples, targets):
    """Union of train-only contexts and contexts containing exactly one test target."""
    train = [s["id"] for s in samples if s["split"] == "train"]
    requested = set(targets)
    result = {tuple(c) for c in build_stage_sequences(train) if requested.intersection(c)}
    for sample in samples:
        if sample["split"] == "test" and sample["id"] in requested:
            pool = [s["id"] for s in samples if s["split"] == "train" and s["stage"] != sample["stage"]]
            for context in build_stage_sequences(sorted(pool + [sample["id"]])):
                if sample["id"] in context:
                    result.add(tuple(context))
    return sorted(result, key=lambda c: (len(c), c))


def legal_strata(stage, n_stages):
    return [(length, slot) for length in range(1, n_stages + 1) for slot in range(1, length + 1)
            if 1 <= stage - slot + 1 <= n_stages - length + 1]
