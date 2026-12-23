"""Fixed-endpoint training and auditable full train-reference inference."""
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, kendalltau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ._io import load_dataset, new_directory, write_json
from ._sampling import training_candidates, sample_epoch, inference_candidates, legal_strata
from .model import CTPD
from .raw import H5PredictionWriter
from .sequences import collate_fixed4


def _members(root):
    return pd.read_csv(root / "sample_manifest.csv", dtype={"id": str, "sample": str}).to_dict("records")


def _meta(contexts, samples, root, manifest):
    lookup = {s["id"]: s for s in samples}
    return [dict(mmap_paths=[str(root / lookup[s]["matrix"]) for s in c],
                 shapes=[(manifest["latent_dim"], lookup[s]["n_cells"]) for s in c],
                 time_ids=[lookup[s]["stage"] for s in c], y_scalar=[lookup[s]["target"] for s in c],
                 ews=[0.] * len(c), num_stages=len(manifest["stage_order"]),
                 cell_axis_policy=manifest["cell_axis_policy"]) for c in contexts]


def _rng():
    ns = np.random.get_state()
    return dict(python=random.getstate(), numpy=(ns[0], torch.tensor(ns[1].astype(np.int64)), *ns[2:]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore(state):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], ns[1].cpu().numpy().astype(np.uint32), *ns[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resuming CUDA RNG requires the same visible device count")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _memory(device):
    return dict(rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)


def _duration(seconds):
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _context_predictions(model, context, samples, root, manifest, device):
    slots, mask, _, dnb = collate_fixed4(_meta([context], samples, root, manifest))
    predictions = model.predict_per_cell(slots, mask.to(device), dnb_feats=dnb.to(device))[0][0]
    values = [predictions[slot].detach().cpu().numpy().reshape(-1) for slot in range(len(context))]
    if any(not np.isfinite(value).all() for value in values):
        raise FloatingPointError("Nonfinite context prediction")
    return values


def _aggregate_sample(sid, stage, k, n_cells, sums, counts, train_counts):
    """Float64 length/slot reduction for saved predictions."""
    expected = legal_strata(stage, k)
    if {(n, p) for sample, n, p in counts if sample == sid} != set(expected):
        raise ValueError(f"Missing legal length/slot strata for {sid}")
    values = np.zeros(n_cells, dtype=np.float64)
    audit = []
    for length in range(1, k + 1):
        slots = [p for n, p in expected if n == length]
        for slot in slots:
            key = sid, length, slot
            start_stage = stage - slot + 1
            count_expected = int(np.prod([train_counts[st] for st in
                range(start_stage, start_stage + length) if st != stage], dtype=np.int64))
            if counts[key] != count_expected:
                raise ValueError("Incomplete or duplicated train-reference contexts")
            values += sums[key] / counts[key] / len(slots) / k
            audit.append(dict(length=length, slot=slot, n_contexts=counts[key], weight=1 / len(slots) / k))
    return values, audit


def train(dataset, output_dir, *, epochs=120, device="cpu", seed=44, sampling_seed=42,
          lr=1e-4, weight_decay=0.01, resume=None, save_every=3, progress=True):
    """Train to the fixed endpoint, recording optimization loss without inference."""
    root, manifest = load_dataset(dataset)
    if epochs < 1 or save_every < 1 or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid training budget or optimizer settings")
    device = torch.device(device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.manual_seed_all(seed)
    model = CTPD(manifest["latent_dim"], len(manifest["stage_order"]), device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    config = dict(seed=seed, sampling_seed=sampling_seed, lr=lr, weight_decay=weight_decay,
                  latent_dim=manifest["latent_dim"], num_stages=len(manifest["stage_order"]),
                  protocol="O_outer_train_reference_length_slot_equal", amp=False, batch_size=1)
    start, step, history = 1, 0, []
    if resume is not None:
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError("Resume training configuration changed")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        _restore(checkpoint["rng_state"])
        start, step, history = checkpoint["epoch"] + 1, checkpoint["global_step"], checkpoint["history"]
        if start > epochs:
            raise ValueError("Resume checkpoint already reached the requested endpoint")
    output = new_directory(output_dir)
    write_json(output / "config.json", dict(config, epochs=epochs))
    samples = _members(root)
    candidates = training_candidates(samples)
    began = time.perf_counter()
    with SummaryWriter(str(output / "tensorboard")) as writer:
        for epoch in range(start, epochs + 1):
            contexts = sample_epoch(candidates, samples, sampling_seed + epoch)
            generator = torch.Generator().manual_seed(sampling_seed + epoch)
            loader = DataLoader(_meta(contexts, samples, root, manifest), batch_size=1,
                                shuffle=True, generator=generator, collate_fn=collate_fixed4, num_workers=0)
            model.train()
            total = 0.
            epoch_began = time.perf_counter()
            for slots, mask, labels, dnb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = model(slots, mask.to(device), labels.to(device), dnb.to(device))[0]
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
                loss.backward()
                if any(not torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, step {step}")
                optimizer.step()
                loss_value = loss.item()
                writer.add_scalar("loss/iteration", loss_value, step)
                total += loss_value; step += 1
            record = dict(epoch=epoch, global_step=step, updates=len(contexts), loss=total / len(contexts),
                          counts_by_length={str(n): sum(len(c) == n for c in contexts)
                                            for n in range(1, config["num_stages"] + 1)})
            history.append(record)
            writer.add_scalar("avg_loss/train", record["loss"], epoch)
            writer.flush()
            write_json(output / "epoch_history.json", history)
            if epoch % save_every == 0 or epoch == epochs:
                state = dict(format="ctpd_checkpoint_v1", config=config,
                             epoch=epoch, global_step=step, history=history,
                             model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                             rng_state=_rng())
                target = output / f"epoch_{epoch}_model.pt"
                temporary = output / f"epoch_{epoch}_model.pt.partial"
                torch.save(state, temporary)
                temporary.replace(target)
            if progress:
                print(f"Epoch {epoch:03d}/{epochs:03d} | loss={record['loss']:.6f} | "
                      f"duration={_duration(time.perf_counter() - epoch_began)}", flush=True)
    duration = time.perf_counter() - began
    write_json(output / "training.json", dict(complete=True, epoch=epochs, global_step=step,
               seconds=duration, monitoring=dict(enabled=False), **_memory(device)))
    return output / f"epoch_{epochs}_model.pt"


@torch.no_grad()
def infer(dataset, checkpoint, output_dir, *, targets="all", device="cpu"):
    """Infer every legal context; split refers to the target's training membership."""
    root, manifest = load_dataset(dataset)
    device = torch.device(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if (state["config"]["latent_dim"] != manifest["latent_dim"] or
            state["config"]["num_stages"] != len(manifest["stage_order"])):
        raise ValueError("Checkpoint and dataset dimensions differ")
    model = CTPD(manifest["latent_dim"], len(manifest["stage_order"]), device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    if targets not in {"all", "train", "test"}:
        raise ValueError("targets must be all, train or test")
    samples = _members(root)
    requested = [s["id"] for s in samples if targets == "all" or s["split"] == targets]
    contexts = inference_candidates(samples, requested)
    output = new_directory(output_dir)
    sizes = {s["id"]: s["n_cells"] for s in samples}
    value_count = sum(sizes[name] for context in contexts for name in context)
    write_json(output / "inference_plan.json", dict(n_contexts=len(contexts), n_targets=len(requested),
               raw_prediction_values=value_count, raw_prediction_float32_bytes=4 * value_count,
               protocol="complete_train_reference_a"))
    writer = H5PredictionWriter(output / "raw_predictions.h5")
    handle = writer.handle
    handle.attrs.update(complete=False, epoch=state["epoch"], target_ids=json.dumps(requested),
                        stage_order=json.dumps(manifest["stage_order"]), protocol="complete_train_reference_a")
    cells = pd.read_csv(root / "cells.csv", dtype={"sample_id": str, "sample": str, "barcode": str})
    registry = {}
    for s in samples:
        codes = cells.loc[cells.sample_id == s["id"], "barcode"].tolist()
        aggregate_meta = SimpleNamespace(source_label="CTPD", sample_name=s["id"], stage=s["stage"],
                                        mmap_path=s["matrix"], barcodes=codes)
        number = writer.register_sample(aggregate_meta)
        group = writer.samples_group[f"{number:04d}"]
        group.attrs.update(sample=s["sample"], split=s["split"], target=s["target"])
        group.create_dataset("input_positions", data=cells.loc[cells.sample_id == s["id"], "input_position"].to_numpy())
        registry[s["id"]] = (number, s, aggregate_meta)
    context_matrix = np.full((len(contexts), len(manifest["stage_order"])), -1, dtype=np.int32)
    for seq, context in enumerate(contexts):
        context_matrix[seq, :len(context)] = [registry[n][0] for n in context]
    handle.create_dataset("contexts/sample_ids", data=context_matrix, compression="gzip")
    began = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for seq, context in enumerate(contexts):
            predictions = _context_predictions(model, context, samples, root, manifest, device)
            for slot, name in enumerate(context, 1):
                _, sample, record = registry[name]
                values = predictions[slot - 1]
                writer.append(split=sample["split"], global_seq_idx=seq, seq_len=len(context),
                              slot_pos=slot, stage=sample["stage"], aggregate=record, pred_values=values)
        handle.attrs["complete"] = True
    finally:
        storage = writer.close()
    write_json(output / "inference.json", dict(complete=True, n_contexts=len(contexts),
               n_targets=len(requested), checkpoint_epoch=state["epoch"], raw_storage=storage,
               seconds=time.perf_counter() - began, **_memory(device)))
    return output / "raw_predictions.h5"


def aggregate(raw_predictions, output_dir):
    """Average contexts within length/slot, then slots within length, then lengths."""
    with h5py.File(raw_predictions, "r") as raw:
        if not raw.attrs.get("complete", False):
            raise ValueError("Refuse incomplete raw predictions")
        groups = {int(k): g for k, g in raw["samples"].items()}
        names = {i: g.attrs["sample_name"] for i, g in groups.items()}
        requested = set(json.loads(raw.attrs["target_ids"]))
        if not requested or not requested.issubset(set(names.values())):
            raise ValueError("Raw requested targets are missing or unknown")
        k = len(json.loads(raw.attrs["stage_order"]))
        train_counts = {st: sum(g.attrs["stage"] == st and g.attrs["split"] == "train" for g in groups.values())
                        for st in range(1, k + 1)}
        contexts = raw["contexts/sample_ids"][:]
        sums, counts = {}, defaultdict(int)
        offset, seen = 0, set()
        for chunk in raw["predictions/blocks"].iter_chunks():
            for block in raw["predictions/blocks"][chunk]:
                seq, length, slot, sid, start, n = (int(block[f]) for f in
                    ["global_seq_idx", "seq_len", "slot_pos", "sample_id", "pred_offset", "pred_length"])
                if start != offset or n != len(groups[sid]["barcodes"]) or seq >= len(contexts):
                    raise ValueError("Raw prediction offsets, sample or context are corrupt")
                offset += n
                context = contexts[seq]
                if not 1 <= slot <= length <= k or context[slot - 1] != sid or np.count_nonzero(context >= 0) != length:
                    raise ValueError("Raw temporal slot identity is corrupt")
                if (seq, slot) in seen:
                    raise ValueError("Duplicated context/slot prediction")
                seen.add((seq, slot))
                stages = [int(groups[int(other)].attrs["stage"]) for other in context[:length]]
                if stages != list(range(stages[0], stages[0] + length)):
                    raise ValueError("Raw context stages are not consecutive")
                stage = int(groups[sid].attrs["stage"])
                if int(block["stage"]) != stage or int(block["split"]) != (groups[sid].attrs["split"] == "test"):
                    raise ValueError("Raw stage or split is corrupt")
                if names[sid] not in requested or any(groups[int(other)].attrs["split"] != "train"
                    for pos, other in enumerate(context[:length], 1) if pos != slot):
                    continue
                values = raw["predictions/values"][start:start + n].astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite raw predictions")
                key = sid, length, slot
                if key not in sums:
                    sums[key] = np.zeros(n, dtype=np.float64)
                sums[key] += values; counts[key] += 1
        if offset != len(raw["predictions/values"]):
            raise ValueError("Raw prediction stream is incomplete")
        output = new_directory(output_dir)
        rows, audit = [], []
        for sid, group in groups.items():
            if names[sid] not in requested:
                continue
            stage = int(group.attrs["stage"])
            values, sample_audit = _aggregate_sample(sid, stage, k, len(group["barcodes"]), sums, counts, train_counts)
            audit.extend(dict(sample=group.attrs["sample"], **row) for row in sample_audit)
            for barcode, position, value in zip(group["barcodes"].asstr()[:], group["input_positions"][:], values):
                rows.append(dict(sample=group.attrs["sample"], barcode=barcode, input_position=int(position),
                                 stage=stage, split=group.attrs["split"], target=float(group.attrs["target"]), time=float(value)))
        result = pd.DataFrame(rows).sort_values("input_position", kind="stable")
        if result.input_position.duplicated().any():
            raise ValueError("A cell was aggregated more than once")
        result.to_csv(output / "cell_times.csv", index=False)
        pd.DataFrame(audit).to_csv(output / "aggregation_strata.csv", index=False)
        write_json(output / "aggregation.json", dict(complete=True, n_cells=len(result),
                   stage_order=json.loads(raw.attrs["stage_order"]), protocol="length_equal_legal_slot_equal"))
    return output / "cell_times.csv"


def evaluate(cell_times, output_dir):
    """Evaluate held-out cells only; no cell-level nominal significance is reported."""
    frame = pd.read_csv(cell_times, dtype={"sample": str, "barcode": str})
    test = frame.loc[frame["split"] == "test"].copy()
    if test.empty or test[["sample", "barcode"]].duplicated().any() or not np.isfinite(test[["time", "target"]]).all().all():
        raise ValueError("Test times must be nonempty, unique and finite")
    if test.groupby("sample").target.nunique().max() != 1:
        raise ValueError("Each real sample must have a single stage target")
    test["absolute_error"] = abs(test.time - test.target)
    samples = test.groupby(["sample", "stage"], sort=True).agg(n_cells=("time", "size"), cell_MAE=("absolute_error", "mean")).reset_index()
    spearman, kendall = spearmanr(test.time, test.target).statistic, kendalltau(test.time, test.target).statistic
    metrics = dict(sample_equal_cell_MAE=float(samples.cell_MAE.mean()),
                   cell_equal_MAE=float(test.absolute_error.mean()),
                   Spearman=float(spearman) if np.isfinite(spearman) else None,
                   Kendall_tau_b=float(kendall) if np.isfinite(kendall) else None,
                   n_test_samples=len(samples), n_test_cells=len(test))
    output = new_directory(output_dir)
    samples.to_csv(output / "sample_metrics.csv", index=False)
    write_json(output / "metrics.json", metrics)
    return metrics
