"""One full DavidAU episode using the pinned llama.cpp CUDA image.

Preparation and startup are deadline bounded. All failures preserve server logs.
"""
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import david_agent
import worker

CONTEXT = 262144
MISSION_SECONDS = 3900
URL = 'http://127.0.0.1:18080'
BINARY = '/app/llama-server'
MANIFEST = Path(__file__).with_name('david-weights.json')


def get_json(path):
    with urllib.request.urlopen(URL + path, timeout=5) as response:
        return json.load(response)


METRIC_NAMES = (
    'llamacpp:spec_decode_num_draft_tokens_total',
    'llamacpp:spec_decode_num_accepted_tokens_total',
    'llamacpp:spec_decode_num_drafts_total',
)


def metric_snapshot():
    try:
        with urllib.request.urlopen(URL + '/metrics', timeout=5) as response:
            lines = response.read(1024 * 1024).decode('utf-8').splitlines()
        values = {}
        for line in lines:
            match = re.fullmatch(r'([^\s{]+)(?:\{[^}]*\})?\s+([^\s]+)(?:\s+\S+)?', line)
            if match and match.group(1) in METRIC_NAMES:
                value = float(match.group(2))
                if not math.isfinite(value) or match.group(1) in values:
                    raise ValueError('Invalid or duplicate metric ' + match.group(1))
                values[match.group(1)] = value
        return {'status': 'ok' if len(values) == len(METRIC_NAMES) else 'incomplete',
                'values': values, 'missing': [x for x in METRIC_NAMES if x not in values]}
    except (OSError, ValueError) as exc:
        return {'status': 'unavailable', 'error': repr(exc), 'values': {}}


def save_metrics(output, before, after):
    deltas = {}
    for name in METRIC_NAMES:
        a, b = before.get('values', {}).get(name), after.get('values', {}).get(name)
        deltas[name] = b - a if a is not None and b is not None and b >= a else None
    drafted = deltas[METRIC_NAMES[0]]
    accepted = deltas[METRIC_NAMES[1]]
    data = {'source': 'llama.cpp a105b192467c08611c1a00aec4f322bb947275ee /metrics',
            'before': before, 'after': after, 'delta': deltas,
            'draft_generation_observed': None if drafted is None else drafted > 0,
            'acceptance_fraction': accepted / drafted if drafted and accepted is not None else None}
    (output / 'david-metrics.json').write_text(json.dumps(data, indent=2), encoding='utf-8')


def bounded_tail(path, limit=12000):
    try:
        with path.open('rb') as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - limit))
            return source.read(limit).decode('utf-8', errors='replace')
    except OSError:
        return None


def check_weight(path, entry, deadline):
    if path.stat().st_size != entry['size']:
        raise RuntimeError('Wrong GGUF size')
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while True:
            if time.monotonic() > deadline - MISSION_SECONDS - 60:
                raise RuntimeError('Deadline during GGUF hashing')
            block = source.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    if digest.hexdigest() != entry['sha256']:
        raise RuntimeError('Wrong GGUF SHA256')


def run(output_dir: Path, deadline: float) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    entry = json.loads(MANIFEST.read_text(encoding='utf-8'))
    log = output / 'server.log'
    proc = None
    try:
        if deadline - time.monotonic() < MISSION_SECONDS + 90:
            raise RuntimeError('Insufficient time for complete episode')
        help_run = subprocess.run([BINARY, '--help'], capture_output=True, text=True, timeout=30, check=True)
        help_text = help_run.stdout + help_run.stderr
        required = ('--spec-type', 'draft-mtp', '--spec-draft-n-max', '--jinja', '--slots', '--fit')
        missing = [x for x in required if x not in help_text]
        if missing:
            raise RuntimeError(f'Pinned llama-server lacks required options: {missing}')
        with tempfile.TemporaryDirectory(prefix='david-gguf-') as temporary:
            directory = Path(temporary)
            # Separate process makes download interruptible before the mission deadline.
            script = ('from huggingface_hub import hf_hub_download; import sys; '
                      'hf_hub_download(repo_id=sys.argv[1],filename=sys.argv[2],revision=sys.argv[3],'
                      'local_dir=sys.argv[4],token=False)')
            timeout = max(1, deadline - time.monotonic() - MISSION_SECONDS - 120)
            with (output / 'download.log').open('wb') as stream:
                subprocess.run([sys.executable, '-c', script, entry['repo'], entry['filename'],
                                entry['revision'], str(directory)], stdout=stream, stderr=stream,
                               timeout=timeout, check=True)
            model = directory / entry['filename']
            check_weight(model, entry, deadline)
            worker.event('weights_verified', target=entry['repo'], target_revision=entry['revision'],
                         sha256=entry['sha256'], size=entry['size'], draft='embedded MTP')
            cmd = [BINARY, '-m', str(model), '--alias', 'davidau', '--host', '127.0.0.1',
                   '--port', '18080', '--ctx-size', str(CONTEXT), '--parallel', '1',
                   '--seed', '42', '--gpu-layers', 'all', '--flash-attn', 'on',
                   '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--jinja',
                   '--slots', '--metrics', '--fit', 'off', '--spec-type', 'draft-mtp',
                   '--spec-draft-n-max', '3']
            worker.event('server_start', command=cmd, context_requested=CONTEXT)
            with log.open('wb') as stream:
                proc = subprocess.Popen(cmd, stdout=stream, stderr=stream, start_new_session=True)
            ready_by = min(time.monotonic() + 900, deadline - MISSION_SECONDS - 60)
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited: {proc.returncode}')
                if time.monotonic() >= ready_by:
                    raise RuntimeError('llama-server startup deadline expired')
                try:
                    if get_json('/health').get('status') == 'ok':
                        break
                except (OSError, ValueError, urllib.error.URLError):
                    pass
                time.sleep(2)
            models, slots, props = get_json('/v1/models'), get_json('/slots'), get_json('/props')
            (output / 'server-info.json').write_text(json.dumps({'models': models, 'slots': slots, 'props': props}, indent=2), encoding='utf-8')
            if [m.get('id') for m in models.get('data', [])] != ['davidau']:
                raise RuntimeError('Unexpected live model alias')
            if len(slots) != 1 or slots[0].get('n_ctx') != CONTEXT:
                raise RuntimeError(f'Wrong live slots/context: {slots!r}')
            if slots[0].get('speculative') is not True:
                raise RuntimeError('Server slot reports speculative decoding unavailable')
            if deadline - time.monotonic() < MISSION_SECONDS:
                raise RuntimeError('Insufficient time after server startup')
            profile = {'model': entry, 'command': cmd, 'requested_context': CONTEXT,
                       'observed_slot_context': slots[0]['n_ctx'], 'slots': len(slots),
                       'mtp': 'embedded; slot reports speculative decoding enabled',
                       'actual_mtp_generation': 'see david-metrics.json', 'cache_type': 'f16'}
            (output / 'david-profile.json').write_text(json.dumps(profile, indent=2), encoding='utf-8')
            worker.event('profile_verified', context_tokens=CONTEXT, mtp_initialized=True)
            before = metric_snapshot()
            worker.event('episode_start', context_tokens=CONTEXT, seconds=MISSION_SECONDS)
            try:
                return david_agent.run(base_url=URL, context_tokens=CONTEXT, seconds=MISSION_SECONDS, output_dir=output)
            finally:
                save_metrics(output, before, metric_snapshot())
    except Exception as exc:
        diagnostics = {'error': repr(exc), 'server_log_tail': bounded_tail(log),
                       'download_log_tail': bounded_tail(output / 'download.log')}
        (output / 'david-error.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
        worker.event('david_error', **diagnostics)
        raise
    finally:
        if proc is not None:
            worker.stop(proc)
