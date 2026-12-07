"""Single Qwen4 episode worker; stdout is a stream of ELIXIR_EVENT JSON records."""
import base64
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
URL = 'http://127.0.0.1:18080'
CONTEXT = 1_048_576
MISSION_SECONDS = 3900
JOB_SECONDS = 5190


def event(kind, **fields):
    print('ELIXIR_EVENT ' + json.dumps({'event': kind, **fields}, ensure_ascii=False, default=str), flush=True)


def store_artifacts(output_dir):
    """Emit JSON files as gzip+base64 chunks; manifest digests cover original bytes.

    Each artifact_part has relative path, zero-based part, and <=4096 base64 chars.
    artifact_end gives parts, encoded_chars, raw_bytes, and sha256 of raw JSON.
    Collect parts in order, base64-decode, gunzip, then check length and sha256.
    Only regular, non-symlink .json files, <=32 MiB each, are emitted.
    """
    root = Path(output_dir).resolve()
    if not root.exists():
        return
    for path in sorted(root.rglob('*.json')):
        if path.is_symlink() or not path.is_file() or root not in path.resolve().parents:
            continue
        if path.stat().st_size > 32 * 1024 * 1024:
            event('artifact_skipped', path=str(path.relative_to(root)), reason='over 32 MiB')
            continue
        data = path.read_bytes()
        try:
            json.loads(data)
        except (ValueError, UnicodeDecodeError):
            event('artifact_skipped', path=str(path.relative_to(root)), reason='invalid JSON')
            continue
        encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode('ascii')
        name = str(path.relative_to(root))
        parts = [encoded[i:i+4096] for i in range(0, len(encoded), 4096)]
        for index, part in enumerate(parts):
            event('artifact_part', path=name, part=index, data=part)
        event('artifact_end', path=name, parts=len(parts), encoded_chars=len(encoded), raw_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), encoding='gzip+base64')


def request(path, timeout=30):
    with urllib.request.urlopen(URL + path, timeout=timeout) as response:
        return json.load(response)


def read_live_settings(proc, log, deadline):
    marker = 'The server is fired up and ready to roll!'
    while time.monotonic() < deadline and proc.poll() is None:
        if marker in tail(log, 2_000_000):
            break
        time.sleep(1)
    else:
        raise RuntimeError('Server exited or the warm-up deadline expired before readiness')
    info = {}
    for path in ('/v1/models', '/model_info', '/server_info', '/v1/loads?include=core,memory'):
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                info[path] = request(path, min(30, max(1, deadline-time.monotonic())))
                break
            except (OSError, ValueError) as exc:
                event('profile_read_retry', path=path, error=str(exc))
                time.sleep(1)
        else:
            raise RuntimeError(f'No post-warmup response from {path}')
    if not any(row.get('id') == 'qwen4' for row in info['/v1/models'].get('data', [])):
        raise RuntimeError('The approved model alias is missing')
    return info


def tail(path, limit=6000):
    if not path.exists():
        return ''
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size-limit))
        return f.read().decode('utf-8', 'replace')


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def capacity(obj):
    """Return explicitly exposed token-pool capacity, not context setting or free ratio."""
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ('max_total_num_tokens', 'max_total_tokens', 'token_capacity') and isinstance(value, int) and not isinstance(value, bool) and value > 0:
                found.append(value)
            found.extend(capacity(value))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(capacity(item))
    return found


def get_help():
    p = subprocess.run([sys.executable, '-m', 'sglang.launch_server', '--help'], capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise RuntimeError('sglang --help failed: ' + (p.stderr or p.stdout)[-3000:])
    return p.stdout


def build_command(old, model, draft, context, help_text, mamba, fraction):
    cmd = old.command('sglang', model, draft, True, 'agents')
    def replace(flag, value):
        cmd[cmd.index(flag)+1] = str(value)
    replace('--context-length', context)
    replace('--mem-fraction-static', fraction)
    # Hopper supports FlashInfer; retain prior known path. BF16 draft/target KV
    # may limit capacity; this is reported, never disguised as full capacity.
    if '--max-mamba-cache-size' in help_text:
        cmd += ['--max-mamba-cache-size', str(mamba)]
    if '--speculative-draft-window-size' in help_text:
        cmd += ['--speculative-draft-window-size', '2048']
    cmd += ['--mamba-track-interval', '256', '--enable-linear-replayssm-spec']
    return cmd


def verify_profile(settings):
    expected = {
        'enable_linear_replayssm_spec': True, 'mamba_track_interval': 256,
        'speculative_algorithm': 'DFLASH', 'speculative_dflash_block_size': 8,
        'speculative_use_block_verification': True, 'disable_radix_cache': False,
        'kv_cache_dtype': 'bfloat16', 'mamba_ssm_dtype': 'bfloat16',
        'linear_attn_prefill_backend': 'flashinfer', 'linear_attn_decode_backend': 'flashinfer',
        'reasoning_parser': 'qwen4', 'tool_call_parser': 'qwen4',
    }
    mismatches = {key: settings.get(key) for key in expected if settings.get(key) != expected[key]}
    if mismatches:
        raise RuntimeError(f'Live server differs from the approved ReplaySSM profile: {mismatches}')
    return expected


def main():
    start = time.monotonic()
    deadline = start + JOB_SECONDS
    def alarm(_signum, _frame):
        raise TimeoutError('Worker time budget exhausted')
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(JOB_SECONDS)
    output = ROOT / 'results'
    output.mkdir(parents=True, exist_ok=True)
    proc = None
    log = output / 'server.log'
    entered = False
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
        if len(gpu.splitlines()) != 1 or 'H200' not in gpu.upper() or int(gpu.split(',')[1].strip()) < 130000:
            raise RuntimeError('Expected one H200 141GB: ' + gpu)
        event('hardware', gpu=gpu, image=os.environ.get('RUN_IMAGE'))
        spec = importlib.util.spec_from_file_location('prior_gpu_run', ROOT / 'gpu' / 'run.py')
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        old.note = lambda kind, **fields: event('gpu_' + kind, **fields)
        help_text = get_help()
        with tempfile.TemporaryDirectory(prefix='elixir-') as work:
            work = Path(work)
            old.fetch('sglang', work / 'model')
            old.fetch('sglang-draft', work / 'draft')
            event('weights_verified', target=old.INVENTORY['sglang']['repo'], target_revision=old.INVENTORY['sglang']['revision'], draft=old.INVENTORY['sglang-draft']['repo'], draft_revision=old.INVENTORY['sglang-draft']['revision'])
            # Setup retries precede the sole invocation of agent.run.
            attempts = [(CONTEXT, 16, 0.93), (CONTEXT, 16, 0.90),
                        (524288, 16, 0.90), (262144, 16, 0.90)]
            selected = None
            for n, (ctx, mamba, fraction) in enumerate(attempts):
                if deadline-time.monotonic() < MISSION_SECONDS+90:
                    event('setup_budget_exhausted', remaining_s=deadline-time.monotonic())
                    break
                cmd = build_command(old, work/'model', work/'draft', ctx, help_text, mamba, fraction)
                event('server_start', attempt=n+1, command=cmd, context_requested=ctx, replay_requested=True)
                log = output / f'server-{n+1}.log'
                with log.open('ab') as out:
                    proc = subprocess.Popen(cmd, stdout=out, stderr=out, start_new_session=True)
                ready_deadline = min(time.monotonic()+900, deadline-MISSION_SECONDS-60)
                try:
                    info = read_live_settings(proc, log, ready_deadline)
                except RuntimeError as exc:
                    event('server_start_failed', attempt=n+1, returncode=proc.poll(), error=str(exc), log_tail=tail(log))
                    stop(proc)
                    proc = None
                    continue
                server_settings = dict(info['/server_info'])
                for name in ('reasoning_parser', 'tool_call_parser'):
                    server_settings[name] = info['/model_info'].get(name)
                (output/f'server-info-{n+1}.json').write_text(json.dumps(info,default=str))
                pools = capacity(info.get('/v1/loads?include=core,memory',{})) or capacity(server_settings)
                event('server_report', attempt=n+1, requested_context=ctx, configured=server_settings.get('context_length'), draft=server_settings.get('speculative_algorithm'), replay=server_settings.get('enable_linear_replayssm_spec'), pool_candidates=pools)
                if not pools:
                    event('server_rejected', reason='effective token pool not exposed; cannot establish capacity')
                    stop(proc); proc = None
                    continue
                profile = verify_profile(server_settings)
                if server_settings.get('context_length') != ctx:
                    raise RuntimeError('Live target context differed from the launch arguments')
                event('profile_verified', settings=profile)
                effective = min(ctx, min(pools))
                if effective < ctx and ctx == CONTEXT:
                    event('context_reduced', requested=ctx, effective=effective, reason='reported token pool is smaller; no full-capacity claim')
                if effective < 8192:
                    stop(proc); proc = None
                    continue
                selected = effective
                break
            if selected is None:
                raise RuntimeError('No usable server configuration; episode not started')
            # Imported only once, after setup has succeeded. Never retry an entered mission.
            import agent
            entered = True
            event('episode_start', context_tokens=selected, seconds=MISSION_SECONDS)
            result = agent.run(base_url=URL, context_tokens=selected, seconds=MISSION_SECONDS, output_dir=output)
            event('episode_result', status=result['status'], elapsed_s=result['elapsed_s'], grade=result['grade'])
            (output/'worker_result.json').write_text(json.dumps({'status':result['status'], 'context_tokens': selected, 'requested_context':ctx, 'gpu':gpu, 'command':cmd, 'observed_pool_capacity':pools}, ensure_ascii=False, default=str), encoding='utf-8')
    except Exception as exc:
        event('worker_error', error=repr(exc), episode_entered=entered, log_tail=tail(log))
        return 1
    finally:
        if proc is not None:
            stop(proc)
        store_artifacts(output)
        event('worker_end', elapsed_s=time.monotonic()-start, episode_entered=entered)
        signal.alarm(0)
    return int(result['status'] not in ('submitted','time_budget'))


if __name__ == '__main__':
    sys.exit(main())
