"""Cross-check the formal 30k queue without loading trajectories or checkpoints."""
import csv
import json
from dataclasses import asdict

import numpy as np

from budding_yeast_v2.data.dataset_archive import file_sha256, fingerprint
from budding_yeast_v2.utils.sampling.benchmark.protocol import protected_keys
from budding_yeast_v2.data.systems.budding.real_mutants import visible_signatures

POOL_METHODS = ('random', 'topk', 'power', 'lcmd_ll', 'lev_ll', 'ntk_minvar_ll')
GENERATED_METHODS = ('random_generate', 'breed', 'ogas_round', 'hggs_full_z')
GUIDED = {'breed': [0, 875] + [1750]*8, 'ogas_round': [0, 583, 1166] + [1750]*7}
PREFIX, ADD, ROUNDS = 5000, 2500, 10


def check_identity(directory, method, root, schedule, spec, *, backfill=None):
    from budding_yeast_v2.utils.sampling.continual.runner import ContinualConfig, continual_sources

    config = json.loads((directory/'config.json').read_text())
    protocol = json.loads((root/'protocol.json').read_text())
    seed = protocol['config']['seed']
    resolved = config['resolved']
    sources = continual_sources()
    archived = False
    if backfill is not None:
        # Only allow the four archived seed-42 jobs, and only under the audited
        # source transition. Resume still requires exact source equality.
        archived = (seed == 42 and method in ('random', 'ntk_minvar_ll', 'ogas_round', 'hggs_full_z')
                    and fingerprint(config['sources']) == 'f0542c32da5632dd6d495bbb3450bfc3842050495ec7188f61652c6f681e1565'
                    and fingerprint(sources) == 'a3c4cf64c839da5d5dd78c3f06324db20fedbe233bd73491f2a29bc31df13f2e')
        from budding_yeast_v2.utils.sampling.continual import runner
        path = runner.__file__
        if (schedule.get('test_scope') != 'both' or backfill.get('test') != 'mutation_test'
                or backfill.get('protocol') != protocol['fingerprint']
                or backfill.get('split_sha256') != protocol['artifacts']['mutation_split.npz']
                or backfill.get('sha256') != file_sha256(directory/'model/model.ckpt')
                or sources.get(path) != '25c7e86e6b58b5d95c01916a5ecc37c5c8744341418d6faaeb59379f5e9433d5'):
            raise ValueError('Invalid cross-test backfill')
        sources = dict(sources)
        sources[path] = '7e93a5c6854cbe2e0300fc1c9a854a73cb24eb46bbd4e5a16b7915f31c7b4e28'
        schedule = dict(schedule, test_scope='source')
    if (resolved['total_optimizer_steps'] != 47000 or resolved['stage_steps_per_epoch'] != [235]*11
            or resolved['ensemble_members'] != (2 if method in ('power', 'topk') else 1)
            or resolved['generation_mode'] != ('continuous' if method in GENERATED_METHODS else None)
            or directory.name != f'seed_{seed}' or config['seed'] != seed
            or config['method'] != method or config['pool'] != 'lhs'
            or config['workflow'] != 'continual_rounds_wsd_v2' or config['diagnostic_only'] is not False
            or config['normalization'] != 'initial_train_frozen'
            or config['training'] != protocol['config'] or config['protocol'] != protocol['fingerprint']
            or config['continual'] != asdict(ContinualConfig(**schedule).validate())
            or config['lhs_config_sha256'] != file_sha256(spec) or (not archived and config['sources'] != sources)):
        raise ValueError(f'Stale source or configuration in {directory}')
    for name in ('lhs_split.npz', 'lhs_inputs.npz', 'mutation_split.npz', 'mutation_inputs.npz'):
        if file_sha256(root/name) != protocol['artifacts'][name]:
            raise ValueError(f'Changed shared protocol artifact: {name}')
    ref = protocol['real_reference']
    if file_sha256(ref['path']) != ref['sha256']:
        raise ValueError('Changed real reference')


def _pool_rows(slots, order):
    selected = order[:PREFIX].tolist()
    shards = [set(s) for s in np.array_split(order[PREFIX:], ROUNDS)]
    for i, item in enumerate(slots):
        row = int(item['source_row'])
        if (item['source_kind'] != 'pool' or item['source'] != 'lhs'
                or row != int(item['training_row']) or row not in shards[i // ADD]):
            raise ValueError(f'Wrong pool or candidate shard at acquisition {i+1}')
        selected.append(row)
    if len(selected) != 30000 or len(set(selected)) != 30000:
        raise ValueError('Expected 30k distinct pool rows')
    return selected


def _next_event(stream, event):
    line = stream.readline()
    if not line:
        raise ValueError(f'Missing ODE {event}')
    record = json.loads(line)
    if record['event'] != event:
        raise ValueError(f'Expected ODE {event}')
    return record


def _read_chunk(stream, chunk, seen_ids, totals, mixed):
    """One ordered map writes N starts and then N finishes, including failed inputs."""
    n = chunk['attempts']
    if not 1 <= n <= 128:
        raise ValueError('Invalid ODE chunk size')
    flags = chunk['reference_flags'] if mixed else [None]*n
    if mixed and (len(flags) != n or any(type(flag) is not bool for flag in flags)
                  or flags.count(False) != chunk['guided_queries']):
        raise ValueError('Invalid guided query flags')
    starts = [_next_event(stream, 'start') for _ in range(n)]
    successes = []
    for start, flag in zip(starts, flags, strict=True):
        end = _next_event(stream, 'finish')
        key = start['proposal_id']
        if (type(key) is not int or key < 0 or key in seen_ids or key != end['proposal_id']
                or start['overrides'] != end['overrides']):
            raise ValueError('Repeated or mismatched ODE proposal')
        seen_ids.add(key)
        attempts = end['diagnostics']['attempts']
        if not isinstance(attempts, list) or len(attempts) not in (1, 2):
            raise ValueError('Invalid solver attempt count')
        totals['solver_attempts'] += len(attempts)
        if end['status'] == 'success':
            if not any(a['success'] for a in attempts):
                raise ValueError('No successful solver attempt')
            successes.append((key, end['overrides'], flag))
        elif end['status'] != 'numerical_failure_or_timeout':
            raise ValueError('Unexpected ODE outcome')
    if len(successes) != chunk['valid']:
        raise ValueError('ODE success count disagrees with chunk')
    if mixed:
        guided = sum(not flag for _, _, flag in successes)
        prior = len(successes) - guided
        if (chunk['guided_successes'], chunk['prior_successes'],
                chunk['guided_failures'], chunk['prior_failures']) != (
                    guided, prior, flags.count(False)-guided, flags.count(True)-prior):
            raise ValueError('ODE branch accounting mismatch')
    return successes


def _block(data, block, successes, slots, offset, method, signatures):
    source = 'data/' + block['path']
    with np.load(data/block['path'], allow_pickle=False) as archive:
        meta, overrides = archive['candidate_metadata_json'], archive['overrides_json']
        inputs = protected_keys(archive['params'], archive['y_init'])
    if len(inputs) != 2 * len(successes) or block['rows'] != len(successes):
        raise ValueError('Generated block row count mismatch or duplicate input')
    before = len(signatures)
    signatures.update(inputs)
    if len(signatures) != before + len(inputs):
        raise ValueError('Repeated or protected effective/float32 input in generated block')
    guided = 0
    for j, (raw, value, result) in enumerate(zip(meta, overrides, successes, strict=True)):
        item = next(slots, None)
        key, params, flag = result
        row = json.loads(raw)
        if (not item or item['source_kind'] != 'generated' or item['source'] != source
                or int(item['source_row']) != j or int(item['training_row']) != offset+j
                or row['generation_proposal_index'] != key or json.loads(value) != params):
            raise ValueError('Generated training row disagrees with successful ODE query')
        if method in GUIDED:
            previous = PREFIX + ((offset-PREFIX)//ADD)*ADD
            field = 'breed_is_reference' if method == 'breed' else 'ogas_is_reference'
            if row[field] is not flag:
                raise ValueError('Stored proposal branch disagrees with ODE ledger')
            if method == 'breed' and not flag and not 0 <= row['breed_parent_row'] < previous:
                raise ValueError('Invalid Breed parent')
            guided += int(not flag)
        elif method == 'hggs_full_z':
            if row['hggs_stage'] not in ('A', 'D'):
                raise ValueError('Unknown HGGS stage')
            guided += int(row['hggs_stage'] == 'A')
    return guided


def _check_quotas(method, guided, report, loss_name):
    if method == 'hggs_full_z' and guided != [1500]*ROUNDS:
        raise ValueError('HGGS stored A/D quotas mismatch')
    if method not in GUIDED:
        return
    if guided != GUIDED[method] or sum(guided) != report['generation_costs']['guided_successes']:
        raise ValueError('Wrong successful guided quotas')
    for i, count in enumerate(guided):
        info = report['stage_records'][i]['selection']['diagnostics']
        signal = 'training_batch_delta_loss' if method == 'breed' else 'training_batch_loss'
        if method == 'ogas_round':
            expected = [(k*2350+99)//100 for k in range(1, 101)]
            if (info['update_batches'] != expected or info['ddpm_updates'] != 100
                    or info['discriminator_updates'] != 100):
                raise ValueError('Wrong OGAS auxiliary schedule')
        if (info['guided_successes'] != count or info['feedback_source'] != signal
                or info.get('feedback_loss') != loss_name
                or info['feedback_batches'] != 2350 or info['feedback_draws'] != 300800
                or (method == 'ogas_round' and info['feedback_rows'] != 6000)
                or (method == 'breed' and (info['feedback_rows'] != 450
                                           or info['feedback_unique_rows'] != PREFIX+i*ADD))):
            raise ValueError(f'Wrong feedback or guided successes in round {i+1}')


def _generated_rows(data, method, report, slots, blocks, signatures, loss_name):
    seen_ids = set()
    guided = [0]*ROUNDS
    offset, index = PREFIX, 0
    totals = dict(solver_attempts=0, solver_attempts_exact=True, incomplete_query_attempts=0)
    with (data/'ode_attempts.jsonl').open() as stream, (data/'acquisition.jsonl').open() as chunks:
        for line in chunks:
            chunk = json.loads(line)
            r = (offset-PREFIX)//ADD
            results = _read_chunk(stream, chunk, seen_ids, totals, method in GUIDED)
            if (r >= ROUNDS or chunk['accepted_total'] != offset + len(results)
                    or offset + chunk['attempts'] > PREFIX+(r+1)*ADD):
                raise ValueError('ODE chunk crossed round boundary or wrong accepted total')
            if not results:
                continue
            name = f'chunks/block_{index:06d}.npz'
            if (index >= len(blocks) or blocks[index]['path'] != name
                    or blocks[index]['sha256'] != report['artifacts']['data/'+name]):
                raise ValueError('Unverified generated data block')
            guided[r] += _block(data, blocks[index], results, slots, offset, method, signatures)
            offset += len(results)
            index += 1
        if stream.readline() or index != len(blocks) or next(slots, None) is not None or offset != 30000:
            raise ValueError('Incomplete or surplus ODE records')
    totals.update(attempted_inputs=len(seen_ids), finished_inputs=len(seen_ids),
                  failed_inputs=len(seen_ids)-(offset-PREFIX))
    costs = report['generation_costs']
    if any(costs[k] != v for k, v in totals.items()):
        raise ValueError('Reported ODE costs disagree with solver ledger')
    _check_quotas(method, guided, report, loss_name)


def check_evidence(directory, method, root, protocol, report):
    data = directory/'data'
    generated = method in GENERATED_METHODS
    hggs = method == 'hggs_full_z'
    if (report.get('unique_labels_accessed') != (35000 if hggs else 30000)
            or report['unique_training_inputs'] != 30000 or report['accepted'] != 30000
            or report['newly_accepted'] != 25000 or report['optimizer_steps'] != 47000
            or report['sources_unchanged'] is not True or report['retrain_final'] is not False
            or len(report['stage_records']) != 11 or (report['generation_costs'] is not None) != generated):
        raise ValueError('Formal budget, source or generation mismatch')
    for i, stage in enumerate(report['stage_records']):
        size = PREFIX + i*ADD
        if (stage['stage'] != i or stage['training_rows'] != size
                or stage['optimizer_steps_total'] != ((i+1)*2350 if i < ROUNDS else 47000)):
            raise ValueError(f'Wrong stage budget at stage {i}')
        selection = stage['selection']
        if i == ROUNDS:
            if selection is not None:
                raise ValueError('Unexpected terminal selection')
        elif (selection['added'] != ADD or selection['unique_training_rows'] != size + ADD
              or (not generated and selection['candidate_pool_evaluated'] != 8500)):
            raise ValueError(f'Wrong selection budget at stage {i}')
    with np.load(root/'lhs_split.npz', allow_pickle=False) as split:
        order = split['random_order']
        if (len(order) != 90000 or len(set(order)) != len(order)
                or not np.array_equal(np.sort(order), split['candidates'])
                or not np.array_equal(order[:PREFIX], split['initial'])):
            raise ValueError('Invalid LHS split')
    initial = json.loads((data/'initial_dataset.json').read_text())
    final = json.loads((data/'dataset.json').read_text())
    labels = json.loads((data/'label_access.json').read_text())
    pool_sha = protocol['pools']['lhs']['sha256']
    prefix = queries = order[:PREFIX].tolist()
    if hggs:
        gf = json.loads((data/'hggs_full_gf.json').read_text())
        prefix, queries = gf['selected_ids'], gf['coarse_source_ids']
        if queries[:PREFIX] != order[:PREFIX].tolist() or not set(queries) <= set(order):
            raise ValueError('Invalid HGGS coarse pool')
    if initial['rows'] != prefix or initial['source_sha256'] != pool_sha:
        raise ValueError('Wrong initial snapshot')
    with (directory/'acquisitions.csv').open(newline='') as handle:
        slots = csv.DictReader(handle)
        if not generated:
            queries = _pool_rows(slots, order)
            if final['rows'] != queries or final['source_sha256'] != pool_sha:
                raise ValueError('Wrong pool training snapshot')
        if (labels['pool_sha256'] != pool_sha or labels['revealed_ids'] != sorted(queries)
                or labels['unique_labels_accessed'] != len(queries)
                or sum(e['new_unique_labels'] for e in labels['events']) != len(queries)):
            raise ValueError('Wrong label access ledger')
        with np.load(protocol['real_reference']['path'], allow_pickle=False) as ref:
            signatures = set(visible_signatures(ref['params'], ref['y_init']))
        for pool in protocol['pools']:
            with np.load(root/f'{pool}_split.npz') as split, np.load(root/f'{pool}_inputs.npz') as inputs:
                held = np.r_[split['validation'], split['test']]
                signatures.update(protected_keys(inputs['params'][held], inputs['y_init'][held]))
        with np.load(root/'lhs_inputs.npz', allow_pickle=False) as inputs:
            selected = protected_keys(inputs['params'][queries], inputs['y_init'][queries])
        if len(selected) != 2 * len(queries) or not signatures.isdisjoint(selected):
            raise ValueError('Repeated or protected effective/float32 pool input')
        signatures.update(selected)
        if generated:
            path = data/'training_source_10.json'
            manifest = json.loads(path.read_text())
            origin = manifest['provenance']
            if (final['rows'] != list(range(30000)) or final['source_sha256'] != file_sha256(path)
                    or origin['initial_rows'] != prefix or origin['initial_source_sha256'] != pool_sha
                    or manifest['rows'] != 30000):
                raise ValueError('Wrong generated training snapshot')
            _generated_rows(data, method, report, slots, origin['generated_chunks'], signatures,
                            protocol['config']['loss'])
