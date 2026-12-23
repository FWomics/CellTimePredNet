"""Original stage candidates and left-alignment helpers, without import-time configuration."""
import itertools
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple
import torch

def build_stage_sequences(filenames):
    # Group file names by stage.
    stages = defaultdict(list)
    for name in filenames:
        stage_num = int(name.split('_')[0].replace('stage', '')) # 1,2,3,4
        stages[stage_num].append(name)
# {
#     1: [
#         "stage1_01.csv",
#         "stage1_02.csv"
#     ],

#     2: [
#         "stage2_01.csv",
#         "stage2_02.csv"
#     ],

#     3: [
#         "stage3_01.csv"
#     ],

#     4: [
#         "stage4_01.csv"
#     ],

#     5: [
#         "stage5_01.csv"
#     ]
# }   
    results = []

    # Build the Cartesian product independently for each consecutive stage window.
    stage_ids = sorted(stages)
    for seq_len in range(1, len(stage_ids) + 1):
        for start_pos in range(0, len(stage_ids) - seq_len + 1):
            window = stage_ids[start_pos : start_pos + seq_len]
            if window != list(range(window[0], window[0] + seq_len)): # Skip windows with missing stages.
                continue
            for combo in itertools.product(*(stages[stage_id] for stage_id in window)): # Pass one iterable per stage.
                results.append(list(combo))

    return results

def _infer_num_stages(batch: List[Dict[str, Any]]) -> int:
    explicit_num_stages = [int(sample["num_stages"]) for sample in batch if sample.get("num_stages") is not None]
    if explicit_num_stages:
        if len(set(explicit_num_stages)) != 1:
            raise ValueError(f"Inconsistent num_stages within a batch: {sorted(set(explicit_num_stages))}")
        return explicit_num_stages[0]

    max_time_id = 0
    max_ews_len = 0
    for sample in batch:
        time_ids = sample.get("time_ids") or []
        if time_ids:
            max_time_id = max(max_time_id, max(int(t) for t in time_ids))
        max_ews_len = max(max_ews_len, len(sample.get("ews") or []))
    return max(max_time_id, max_ews_len, 1)

def _infer_cell_axis_policy(batch: List[Dict[str, Any]]) -> Dict[str, int | bool]:
    policies = [sample.get("cell_axis_policy") for sample in batch if sample.get("cell_axis_policy") is not None]
    if not policies:
        return {"bypass_pool": False, "target_width": 0, "min_cells": 0, "max_cells": 0}
    first = policies[0]
    for policy in policies[1:]:
        if policy != first:
            raise ValueError(f"Inconsistent cell_axis_policy within a batch: {policies}")
    return first

def _left_align_slots(
    slots: List[Optional[Tuple[str, Tuple[int, int]]]],
    mask_row: torch.Tensor,
    y_row: Optional[torch.Tensor],
):
    ordered = []
    for pos, slot in enumerate(slots):
        if slot is None:
            continue
        y_value = y_row[pos].item() if y_row is not None else 0.0
        ordered.append((slot, bool(mask_row[pos]), y_value))

    for pos, (slot, is_valid, y_value) in enumerate(ordered):
        slots[pos] = slot
        mask_row[pos] = is_valid
        if y_row is not None:
            y_row[pos] = y_value

    for pos in range(len(ordered), len(slots)):
        slots[pos] = None
        mask_row[pos] = False
        if y_row is not None:
            y_row[pos] = 0.0

def collate_fixed4(batch: List[Dict[str, Any]]):
    """
    Left-align observed time steps and pad each sequence to the batch length T.
    Return four values.
      - batch_slots contains B sequences of T slots.
        Each slot holds (path, shape, cell_axis_policy) or None.
      - mask is a [B, T] boolean tensor marking observed time steps.
      - y_pad contains [B, T] float targets or None for unlabeled data.
      - batch_dnb_feats contains padded features of shape [B, T, 1].
    """
    B = len(batch)
    T_max = _infer_num_stages(batch)
    batch_slots = []
    batch_dnb_feats = []
    mask = torch.zeros(B, T_max, dtype=torch.bool)
    has_label = (batch[0].get("y_scalar") is not None)
    y_pad = torch.zeros(B, T_max, dtype=torch.float32) if has_label else None
    cell_axis_policy = _infer_cell_axis_policy(batch)

    for i, sample in enumerate(batch):
        slots = [None] * T_max
        time_ids = sample["time_ids"]
        for k, t_id in enumerate(time_ids):
            j = int(t_id) - 1                # 1-based -> 0-based
            slots[j] = (sample["mmap_paths"][k], sample["shapes"][k], cell_axis_policy)
            mask[i, j] = True
            if has_label:
                y_pad[i, j] = float(sample["y_scalar"][k])

        ews = list(sample.get("ews") or [])
        padded_ews = ews[:T_max] + [0.0] * max(0, T_max - len(ews))
        batch_dnb_feats.append(padded_ews)

        _left_align_slots(slots, mask[i], y_pad[i] if has_label else None)
        batch_slots.append(slots)

    batch_dnb_feats = torch.tensor(batch_dnb_feats, dtype=torch.float32).unsqueeze(-1)
    return batch_slots, mask, y_pad, batch_dnb_feats
