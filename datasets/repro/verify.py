#!/usr/bin/env python3
"""Replay both archived Elixir deliveries without network access or third-party modules."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'mission'))
sys.path.insert(0, str(ROOT / 'runtime'))
import elixir
import analyze_results as audit


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hashes(directory):
    for name, expected in read(directory / 'checksums.json').items():
        file = directory / name
        require(file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(directory.resolve()), f'Unsafe or missing file: {name}')
        require(hashlib.sha256(file.read_bytes()).hexdigest() == expected, f'File differs: {name}')


def evaluate(arm):
    evidence = ROOT / 'evidence' / arm
    proc = subprocess.run([sys.executable, '-B', str(ROOT / 'runtime/analyze_results.py'), str(evidence)],
                          text=True, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    scores = result['audit']
    require(scores['grade_discrepancies'] == {}, f'{arm}: recorded and replayed grades differ')
    scores.pop('rows')
    return scores, read(evidence / 'agent-deliverable.json')


def stock_total(document):
    canceled = {e['target_event_id'] for e in document['events'] if e['kind'] == 'void'}
    stock = dict(document['opening'])
    total = sum(stock.values())
    for event in sorted(document['events'], key=lambda e: e['sequence']):
        kind = event['kind']
        if kind == 'void' or event['id'] in canceled:
            continue
        if kind == 'transfer':
            stock[event['source']] -= event['units']
            stock[event['destination']] += event['units']
            continue
        site = event['site']
        if kind == 'count':
            change = event['units'] - stock[site]
        elif kind == 'adjustment':
            change = event['delta']
        elif kind == 'dispatch':
            change = -event['units']
        elif kind == 'receipt':
            change = event['units']
        else:
            raise ValueError(f'Unexpected stock event: {kind}')
        stock[site] += change
        total += change
    return total


def check_inputs(session):
    journals = [json.loads(line) for line in (ROOT / 'inputs/journals.jsonl').read_text().splitlines()]
    require(journals == list(session.docs.values()), 'Input journals differ from the pinned generator')
    require(read(ROOT / 'inputs/release-plan.json') == session.call('get_release_plan', {}), 'Order input differs')
    task = read(ROOT / 'inputs/task.json')
    require((task['system'], task['user'], task['tools']) ==
            (elixir.SYSTEM_PROMPT, elixir.USER_PROMPT, elixir.TOOL_SCHEMAS), 'Task or tool definitions differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, help='optional directory containing the scores release')
    parser.add_argument('--traces', type=Path, help='optional directory containing the traces release')
    args = parser.parse_args()
    verify_hashes(ROOT)
    session = elixir.new_session(seed=read(ROOT / 'inputs/task.json')['seed'])
    check_inputs(session)
    answers = {did: audit.replay(doc) for did, doc in session.docs.items()}
    report = {'seed': session.seed, 'arms': {}}
    submissions = {}
    published = None
    if args.scores:
        verify_hashes(args.scores)
        published = read(args.scores / 'audit-summary.json')
    if args.traces:
        verify_hashes(args.traces)
    for arm in ('qwen4', 'davidau'):
        scores, delivery = evaluate(arm)
        if published:
            require(published[arm]['final'] == scores, f'{arm}: published final audit differs')
        submissions[arm] = delivery['manifest']
        checks = {'true_positive': 0, 'true_negative': 0, 'false_positive': 0, 'false_negative': 0}
        for did, row in delivery['manifest'].items():
            flagged = sum(row['quantities'].values()) != stock_total(session.docs[did])
            quantities, voids = answers[did]
            incorrect = row['quantities'] != quantities or row['voided_event_ids'] != voids
            checks[('true_' if flagged == incorrect else 'false_') + ('positive' if flagged else 'negative')] += 1
        hour_path = ROOT / 'evidence' / arm / 'at-one-hour.json'
        report['arms'][arm] = {'grade': scores, 'stock_conservation': checks,
                               'one_hour_observation': read(hour_path) if hour_path.is_file() else None}
    shared = set(submissions['qwen4']) & set(submissions['davidau'])
    matched = {'submitted_by_both': len(shared)}
    for arm, rows in submissions.items():
        matched[arm + '_exact'] = sum((rows[k]['quantities'], rows[k]['voided_event_ids']) == answers[k] for k in shared)
    report['same_documents'] = matched
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
