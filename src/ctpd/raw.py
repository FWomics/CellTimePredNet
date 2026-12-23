"""Original compact raw-prediction writer, extracted without experiment imports."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import json
import numpy as np
import h5py

BLOCK_DTYPE = np.dtype([('split', 'u1'), ('global_seq_idx', '<u8'), ('seq_len', 'u1'), ('slot_pos', 'u1'), ('stage', 'u1'), ('sample_id', '<u4'), ('pred_offset', '<u8'), ('pred_length', '<u4')])

class H5PredictionWriter:

    def __init__(self, output_path: Path):
        if output_path.exists():
            raise FileExistsError(f'Refusing to overwrite existing inference file: {output_path}')
        self.output_path = output_path
        self.handle = h5py.File(output_path, 'x')
        self.handle.attrs['format'] = 'celltimeprednet_all_contexts_v1'
        self.handle.attrs['created_at'] = datetime.now().astimezone().isoformat()
        self.handle.attrs['split_encoding'] = json.dumps({'train': 0, 'test': 1})
        self.values = self.handle.create_dataset('predictions/values', shape=(0,), maxshape=(None,), chunks=(262144,), dtype='f4')
        self.blocks = self.handle.create_dataset('predictions/blocks', shape=(0,), maxshape=(None,), chunks=(4096,), dtype=BLOCK_DTYPE)
        self.samples_group = self.handle.create_group('samples')
        self.sample_ids: dict[tuple[str, str], int] = {}
        self.total_rows = 0

    def register_sample(self, aggregate: SampleAggregate) -> int:
        key = (aggregate.source_label, aggregate.sample_name)
        existing = self.sample_ids.get(key)
        if existing is not None:
            return existing
        sample_id = len(self.sample_ids)
        group = self.samples_group.create_group(f'{sample_id:04d}')
        group.attrs['source_label'] = aggregate.source_label
        group.attrs['sample_name'] = aggregate.sample_name
        group.attrs['stage'] = aggregate.stage
        group.attrs['mmap_path'] = aggregate.mmap_path
        group.create_dataset('barcodes', data=np.asarray(aggregate.barcodes, dtype=object), dtype=h5py.string_dtype(encoding='utf-8'))
        self.sample_ids[key] = sample_id
        return sample_id

    def append(self, *, split: str, global_seq_idx: int, seq_len: int, slot_pos: int, stage: int, aggregate: SampleAggregate, pred_values: np.ndarray) -> None:
        values = np.asarray(pred_values, dtype=np.float32).reshape(-1)
        if len(values) != len(aggregate.barcodes):
            raise ValueError(f'Prediction count does not match barcode count: sample={aggregate.sample_name}, pred={len(values)}, barcode={len(aggregate.barcodes)}')
        sample_id = self.register_sample(aggregate)
        offset = self.total_rows
        self.values.resize((offset + len(values),))
        self.values[offset:] = values
        block_idx = len(self.blocks)
        self.blocks.resize((block_idx + 1,))
        self.blocks[block_idx] = (0 if split == 'train' else 1, global_seq_idx, seq_len, slot_pos, stage, sample_id, offset, len(values))
        self.total_rows += len(values)
        if (block_idx + 1) % 128 == 0:
            self.handle.flush()

    def close(self) -> dict[str, Any]:
        total_blocks = len(self.blocks)
        total_samples = len(self.sample_ids)
        self.handle.flush()
        self.handle.close()
        return {'format': 'hdf5', 'schema': 'celltimeprednet_all_contexts_v1', 'path': str(self.output_path), 'prediction_dtype': 'float32', 'total_rows': self.total_rows, 'total_blocks': total_blocks, 'total_samples': total_samples, 'size_bytes': self.output_path.stat().st_size}
