"""Offline-capable launcher preflight. No weights or network are touched."""
import json
import os
from pathlib import Path
import re
import subprocess

BINARY = '/app/llama-server'


def loader_env(app='/app'):
    env = os.environ.copy()
    old = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = app + (':' + old if old else '')
    return env


def preflight(output, binary=BINARY, app='/app'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    env = loader_env(app)
    receipt = {'loader_path': env['LD_LIBRARY_PATH'], 'binary': binary, 'checks': {}}
    def run(option):
        try:
            p = subprocess.run([binary, option], env=env, capture_output=True, text=True, timeout=30)
            return {'exit': p.returncode, 'stdout': p.stdout[-16000:], 'stderr': p.stderr[-16000:]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {'exit': None, 'stdout': '', 'stderr': repr(exc)}
    try:
        help_result = run('--help')
        receipt['checks']['help'] = help_result
        if help_result['exit'] != 0:
            raise RuntimeError('llama-server --help failed')
        device_result = run('--list-devices')
        receipt['checks']['devices'] = device_result
        # Enforce one CUDA device matching the authorized hardware family.
        device_text = device_result['stdout'] + '\n' + device_result['stderr']
        cuda = re.findall(r'^\s*(CUDA\d+):\s*(.+)$', device_text, re.MULTILINE)
        receipt['cuda_devices'] = [{'id': key, 'description': value} for key, value in cuda]
        if device_result['exit'] != 0 or len(cuda) != 1 or not re.search(r'\bRTX\s+PRO\s+6000\s+Blackwell\b', cuda[0][1], re.I):
            raise RuntimeError('Expected exactly one CUDA RTX PRO 6000 Blackwell device')
        receipt['status'] = 'ok'
        return env
    except Exception as exc:
        receipt['status'] = 'failed'
        receipt['error'] = repr(exc)
        raise
    finally:
        (output / 'david-loader-preflight.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
