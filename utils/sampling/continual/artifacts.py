"""Publish durable common-round results while keeping recovery files until commit."""
from bisect import bisect_right
import csv
from itertools import accumulate
import os
from pathlib import Path


def publish_file(source, target):
    """Atomically expose immutable output without copying a checkpoint or losing recovery."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.next')
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)
    # rename can be a no-op if a previous publication already linked the same inode.
    temporary.unlink(missing_ok=True)


def write_acquisitions(path, selected, factors, stages, pool, generated_store=None):
    """Source pool identity is pinned in data/initial_dataset.json."""
    chunks = generated_store.chunks if generated_store is not None else []
    pool_prefix = len(generated_store.initial_rows) if generated_store is not None else 0
    ends = list(accumulate(chunk['rows'] for chunk in chunks))
    cursor = stages[0]['training_rows']
    temporary = path.with_suffix('.next')
    with temporary.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('round', 'end_epoch', 'optimizer_steps', 'slot', 'training_row',
                         'source_kind', 'source', 'source_row', 'phase', 'slot_factor'))
        for stage in stages:
            selection = stage['selection']
            if selection is None:
                continue
            if stage['training_rows'] != cursor:
                raise ValueError('Non-contiguous acquisition records')
            phase = selection['diagnostics'].get('phase', '')
            for position in range(cursor, cursor + selection['added']):
                row = selected[position]
                kind, source, source_row = 'pool', pool, row
                if generated_store is not None:
                    if row < pool_prefix:
                        source_row = int(generated_store.initial_rows[row])
                    else:
                        offset = row - pool_prefix
                        block = bisect_right(ends, offset)
                        kind, source = 'generated', str(Path('data') / chunks[block]['path'])
                        source_row = offset - (ends[block - 1] if block else 0)
                writer.writerow((stage['stage'] + 1, stage['end_epoch'], stage['optimizer_steps_total'],
                                 position + 1, row, kind, source, source_row, phase, factors[position]))
            cursor += selection['added']
    if cursor != len(selected) or cursor != len(factors):
        raise ValueError('Acquisition ledger disagrees with the final budget')
    os.replace(temporary, path)
