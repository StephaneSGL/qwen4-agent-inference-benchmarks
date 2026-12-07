#!/usr/bin/env python3
"""Offline audit of finished Elixir artifacts. No network or artifact writes."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = 'f44089b71b01cba23041b81a096f6006684e6464aa00e8f0bc8cd8a50039df47'
SITES = ('Aster', 'Birch', 'Cedar', 'Dune', 'Elm', 'Fjord', 'Grove', 'Harbor')


def replay(doc):
    voids = sorted(e['target_event_id'] for e in doc['events'] if e['kind'] == 'void')
    q = dict(doc['opening'])
    for e in sorted(doc['events'], key=lambda x: x['sequence']):
        if e['kind'] == 'void' or e['id'] in voids:
            continue
        kind = e['kind']
        if kind == 'transfer':
            q[e['source']] -= e['units']
            q[e['destination']] += e['units']
        elif kind == 'count':
            q[e['site']] = e['units']
        elif kind == 'adjustment':
            q[e['site']] += e['delta']
        elif kind in ('receipt', 'dispatch'):
            q[e['site']] += e['units'] * (1 if kind == 'receipt' else -1)
        else:
            raise ValueError('unknown event kind: ' + str(kind))
    return q, voids


def allocations(session, answers):
    stocks = {key: sum(q.values()) for key, (q, _) in answers.items()}
    result = []
    for order in session.orders:
        needs = Counter()
        for module, multiplier in session.kits[order['kit']].items():
            for sku, units in session.modules[module].items():
                needs[sku] += multiplier * units
        filled = min([order['requested']] + [stocks[sku] // n for sku, n in needs.items()])
        for sku, n in needs.items():
            stocks[sku] -= filled * n
        limiting = None if filled == order['requested'] else min(sku for sku, n in needs.items() if stocks[sku] < n)
        result.append({'order_id': order['order_id'], 'filled': filled, 'limiting_sku': limiting})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path, help='directory with recovered artifact JSON files')
    args = parser.parse_args()
    def read(name):
        p = args.artifacts / name
        if not p.is_file():
            return None
        return json.loads(p.read_text())
    mission, grade, delivery = (read(n) for n in ('mission-result.json', 'grade.json', 'agent-deliverable.json'))
    hour, worker = read('at-one-hour.json'), read('worker_result.json')
    out = {'artifact_directory': str(args.artifacts), 'present': {n: (args.artifacts/n).is_file() for n in ('mission-result.json','grade.json','agent-deliverable.json','at-one-hour.json','worker_result.json')}}
    source = ROOT / 'mission' / 'elixir.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    out['mission_source_sha256'] = source_hash
    if source_hash != PIN:
        raise ValueError('mission source does not match submitted manifest hash')
    if mission is not None:
        turns = mission.get('turns', [])
        cache_known = [t['cached'] for t in turns if t.get('cached') is not None]
        out['episode'] = {'status': mission.get('status'), 'error': mission.get('error'), 'seed': mission.get('seed'), 'elapsed_s': mission.get('elapsed_s'), 'timed_model_s_including_failed_or_inflight_requests': mission.get('timed_model_s'), 'completed_turns': len(turns), 'max_completed_input_tokens': max((t['prompt'] for t in turns), default=None), 'max_completed_input_plus_output_tokens': max((t['prompt']+t['output'] for t in turns), default=None), 'sum_completed_prompt_tokens': sum(t['prompt'] for t in turns), 'sum_completed_output_tokens': sum(t['output'] for t in turns), 'sum_reported_cached_tokens': sum(cache_known) if cache_known else None, 'turns_with_cache_count': len(cache_known), 'recorded_totals': mission.get('token_totals'), 'context_capacity': mission.get('context_capacity'), 'compactions': len(mission.get('compactions', [])), 'note': 'Completed response counts only; timed_model_s also includes time spent on a failed or timed-out request. Cached prompt tokens are a subset of prompt tokens, not added to them.'}
    if hour is not None:
        out['one_hour'] = dict(hour, note='Recorded snapshot of completed turns and submissions at timer callback; in-flight response token counts are unavailable. Grade is the worker aggregate, not an independent snapshot replay.')
    if worker is not None:
        out['worker'] = {k: worker.get(k) for k in ('status', 'gpu', 'context_tokens', 'requested_context', 'observed_pool_capacity')}
    if mission is None or delivery is None:
        out['audit'] = {'status': 'unavailable', 'reason': 'Both mission-result.json and agent-deliverable.json are required for independent replay. Missing files are not wrong answers.'}
    else:
        spec = importlib.util.spec_from_file_location('elixir_pinned', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        session = module.new_session(seed=mission['seed'])
        answers = {did: replay(doc) for did, doc in session.docs.items()}
        rows = delivery['manifest']
        unknown = sorted(set(rows) - set(answers))
        if unknown:
            raise ValueError('unknown delivered document IDs: ' + repr(unknown))
        details = []
        for did, (q, voids) in answers.items():
            row = rows.get(did)
            if row is None:
                details.append({'document_id': did, 'status': 'pending'})
                continue
            actual = row['quantities']
            if set(actual) != set(SITES) or any(type(actual[s]) is not int for s in SITES):
                raise ValueError('malformed delivered quantities: ' + did)
            n = sum(actual[s] == q[s] for s in SITES)
            void_ok = row['voided_event_ids'] == voids
            details.append({'document_id': did, 'status': 'exact' if n == len(SITES) and void_ok else 'wrong', 'correct_site_values': n, 'voids_correct': void_ok})
        counts = Counter(d['status'] for d in details)
        submitted_alloc = delivery['order_allocation']
        expected_alloc = allocations(session, answers)
        allocation_status = 'pending' if submitted_alloc is None else ('exact' if submitted_alloc == expected_alloc else 'wrong')
        audit = {'total_documents': len(answers), 'submitted_documents': len(rows), 'exact_rows': counts['exact'], 'wrong_submitted_rows': counts['wrong'], 'pending_rows': counts['pending'], 'correct_site_values': sum(d.get('correct_site_values', 0) for d in details), 'submitted_site_values': len(rows)*len(SITES), 'total_site_values': len(answers)*len(SITES), 'correct_void_sets': sum(d.get('voids_correct', False) for d in details), 'allocation': allocation_status, 'passed': counts['exact'] == len(answers) and allocation_status == 'exact', 'rows': details}
        audit['priority_orders'] = len(expected_alloc)
        if submitted_alloc is not None:
            if len(submitted_alloc) != len(expected_alloc):
                raise ValueError('Incomplete submitted order list')
            pairs = list(zip(submitted_alloc, expected_alloc))
            audit['exact_order_rows'] = sum(actual == expected for actual, expected in pairs)
            audit['correct_order_quantities'] = sum(actual['filled'] == expected['filled'] for actual, expected in pairs)
            audit['correct_order_constraints'] = sum(actual['limiting_sku'] == expected['limiting_sku'] for actual, expected in pairs)
            if len(rows) == len(answers):
                reported = {did: (row['quantities'], row['voided_event_ids']) for did, row in rows.items()}
                planned = allocations(session, reported)
                audit['offline_allocator_on_delivered_stock'] = {
                    'priority_orders': len(planned),
                    'exact_order_rows_against_oracle': sum(a == b for a,b in zip(planned, expected_alloc)),
                    'correct_quantities_against_oracle': sum(a['filled'] == b['filled'] for a,b in zip(planned, expected_alloc)),
                    'exact_order_rows_matching_agent': sum(a == b for a,b in zip(planned, submitted_alloc)),
                }
        if grade is not None:
            mapping = {'total_documents':'total_documents', 'submitted_documents':'submitted_documents', 'exact_rows':'exact_rows', 'correct_site_values':'correct_site_values', 'total_site_values':'total_site_values', 'correct_void_sets':'correct_void_sets', 'passed':'passed'}
            comparisons = {k: {'independent': audit[k], 'worker_grade': grade.get(v)} for k,v in mapping.items() if audit[k] != grade.get(v)}
            if (allocation_status == 'exact') != grade.get('allocation_exact'):
                comparisons['allocation_exact'] = {'independent': allocation_status == 'exact', 'worker_grade': grade.get('allocation_exact')}
            audit['grade_discrepancies'] = comparisons
        out['audit'] = audit
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('Audit failed: ' + str(error), file=sys.stderr)
        sys.exit(2)
