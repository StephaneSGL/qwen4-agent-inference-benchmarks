"""Run the original Elixir agent on the pinned SGLang FP8/DFlash2 profile.

The server must expose enough capacity for the full common context; no fallback
context and no second mission are allowed. The caller owns GPU checks, deadline
signals, result collection and artifact transport.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time

import agent
import worker

ROOT = Path(__file__).resolve().parent.parent
CONTEXT = 262144
MISSION_SECONDS = 3900
# BF16 caches and ReplaySSM are unchanged. This is a proposed RTX setting;
# the server's reported allocation is the authority on whether it fits.
MAMBA_CACHE_SIZE = 16
MEM_FRACTION_STATIC = 0.90


def run(output_dir: Path, deadline: float) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if deadline - time.monotonic() < MISSION_SECONDS + 90:
        raise RuntimeError('Insufficient time for setup and the complete mission')
    spec = importlib.util.spec_from_file_location('prior_gpu_run', ROOT / 'gpu' / 'run.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the pinned GPU worker')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.note = lambda kind, **fields: worker.event('gpu_' + kind, **fields)
    help_text = worker.get_help()
    required = ('--max-mamba-cache-size', '--speculative-draft-window-size',
                '--mamba-track-interval', '--enable-linear-replayssm-spec')
    missing = [flag for flag in required if flag not in help_text]
    if missing:
        raise RuntimeError(f'Pinned SGLang runtime is missing required flags: {missing}')
    proc = None
    log = output / 'server.log'
    with tempfile.TemporaryDirectory(prefix='elixir-rtx-') as directory:
        work = Path(directory)
        try:
            old.fetch('sglang', work / 'model')
            old.fetch('sglang-draft', work / 'draft')
            worker.event('weights_verified', target=old.INVENTORY['sglang']['repo'],
                         target_revision=old.INVENTORY['sglang']['revision'],
                         draft=old.INVENTORY['sglang-draft']['repo'],
                         draft_revision=old.INVENTORY['sglang-draft']['revision'])
            if deadline - time.monotonic() < MISSION_SECONDS + 90:
                raise RuntimeError('Insufficient time after weight verification')
            cmd = worker.build_command(old, work / 'model', work / 'draft', CONTEXT,
                                       help_text, MAMBA_CACHE_SIZE, MEM_FRACTION_STATIC)
            worker.event('server_start', command=cmd, context_requested=CONTEXT,
                         replay_requested=True)
            with log.open('wb') as stream:
                proc = subprocess.Popen(cmd, stdout=stream, stderr=stream, start_new_session=True)
            ready_by = min(time.monotonic() + 900, deadline - MISSION_SECONDS - 60)
            info = worker.read_live_settings(proc, log, ready_by)
            (output / 'server-info.json').write_text(json.dumps(info, ensure_ascii=False, default=str), encoding='utf-8')
            settings = dict(info['/server_info'])
            for name in ('reasoning_parser', 'tool_call_parser'):
                settings[name] = info['/model_info'].get(name)
            profile = worker.verify_profile(settings)
            if settings.get('context_length') != CONTEXT:
                raise RuntimeError('Live server context differs from the required 262144')
            pools = worker.capacity(info.get('/v1/loads?include=core,memory', {})) or worker.capacity(settings)
            if not pools or min(pools) <= CONTEXT:
                raise RuntimeError(f'Insufficient or unavailable live token pool for full context: {pools}')
            # SGLang reserves one context token and five further input tokens.
            # Refuse a server whose reported input limit differs from that contract.
            max_input = settings.get('max_req_input_len')
            if max_input != CONTEXT - 6:
                raise RuntimeError(f'Unexpected live max_req_input_len: {max_input!r}')
            if deadline - time.monotonic() < MISSION_SECONDS:
                raise RuntimeError('Insufficient time for the complete mission')
            metadata = {'requested_context': CONTEXT, 'effective_context': CONTEXT,
                        'observed_pool_capacity': pools, 'max_req_input_len': max_input,
                        'max_request_tokens_from_pinned_scheduler': CONTEXT - 1, 'command': cmd,
                        'verified_profile': profile, 'settings': settings}
            (output / 'qwen-profile.json').write_text(json.dumps(metadata, ensure_ascii=False, default=str), encoding='utf-8')
            worker.event('profile_verified', context_tokens=CONTEXT,
                         observed_pool_capacity=pools, max_req_input_len=max_input,
                         max_request_tokens_from_pinned_scheduler=CONTEXT-1, settings=profile)
            worker.event('episode_start', context_tokens=CONTEXT, seconds=MISSION_SECONDS)
            return agent.run(base_url=worker.URL, context_tokens=CONTEXT,
                             seconds=MISSION_SECONDS, output_dir=output)
        except Exception as exc:
            worker.event('qwen_error', error=repr(exc), log_tail=worker.tail(log))
            raise
        finally:
            if proc is not None:
                worker.stop(proc)
