"""Run one sealed Elixir comparison arm on a single RTX PRO 6000 Blackwell."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

import worker


def gpu_query(fields):
    return subprocess.check_output(
        ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
        text=True, timeout=8,
    ).strip()


def hardware():
    raw = gpu_query('name,memory.total,driver_version')
    if len(raw.splitlines()) != 1:
        raise RuntimeError('Expected exactly one NVIDIA device')
    name, total, driver = (field.strip() for field in raw.split(','))
    if 'RTX PRO 6000 BLACKWELL' not in name.upper() or not 94_000 <= int(total) <= 99_000:
        raise RuntimeError('Unexpected GPU: ' + raw)
    return {'name': name, 'total_mib': int(total), 'driver': driver}


def sample(done, phase, started, readings, errors):
    while not done.is_set():
        try:
            observed_phase = phase[0]
            util, memory, watts = (v.strip() for v in gpu_query('utilization.gpu,memory.used,power.draw').split(','))
            readings.append([round(time.monotonic()-started, 2), observed_phase, int(util), int(memory),
                             None if 'N/A' in watts or 'Not Supported' in watts else float(watts)])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if len(errors) < 4:
                errors.append(str(exc)[:160])
        done.wait(2)


def telemetry(rows, errors):
    scope = {}
    for phase in ('all', 'mission'):
        subset = rows if phase == 'all' else [row for row in rows if row[1] == phase]
        if subset:
            utilization = sorted(row[2] for row in subset)
            scope[phase] = {'samples':len(subset), 'peak_device_mib':max(row[3] for row in subset),
                            'gpu_busy_mean_pct':statistics.fmean(utilization),
                            'gpu_busy_median_pct':statistics.median(utilization),
                            'gpu_busy_p95_pct':utilization[math.ceil(.95*len(utilization))-1]}
    return {'columns':['worker_s','phase','gpu_busy_pct','device_used_mib','power_w'],
            'source':'nvidia-smi, device-wide sampled counters', 'summary':scope, 'samples':rows, 'errors':errors}


def main(arm):
    started = time.monotonic()
    deadline = started + 4699
    output = worker.ROOT/'results'
    output.mkdir()
    done = threading.Event()
    phase = ['setup']
    readings, errors = [], []
    thread = None
    entered = False
    exit_code = 1
    emit = worker.event

    def mark(kind, **fields):
        nonlocal entered
        if kind == 'episode_start':
            entered = True
            phase[0] = 'mission'
        emit(kind, **fields)

    worker.event = mark
    def expire(*_):
        raise TimeoutError('Worker deadline expired')
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(4699)
    try:
        gpu = hardware()
        mark('hardware', arm=arm, gpu=gpu, image=os.environ['RUN_IMAGE'])
        thread = threading.Thread(target=sample,args=(done,phase,started,readings,errors),daemon=True)
        thread.start()
        import preflight
        os.environ.update(preflight.preflight(output))
        controller = importlib.import_module('agent' if arm == 'qwen' else 'david_agent')
        controller_emit = controller.emit
        def observe_result(**fields):
            if fields.get('event') == 'result':
                phase[0] = 'shutdown'
            controller_emit(**fields)
        controller.emit = observe_result
        result = importlib.import_module(arm).run(output, deadline)
        phase[0] = 'shutdown'
        exit_code = 0 if result['status'] in ('submitted', 'time_budget') else 1
        mark('episode_result', arm=arm, status=result['status'], grade=result['grade'], elapsed_s=result['elapsed_s'])
        (output/'worker_result.json').write_text(json.dumps({'arm':arm,'gpu':gpu,'status':result['status'],
                    'context_tokens':result['context_capacity'],'reasoning':result.get('reasoning_effort'),
                    'profile_image':os.environ['RUN_IMAGE']}))
    except Exception as exc:
        mark('worker_error', arm=arm, error=repr(exc), episode_entered=entered)
    finally:
        phase[0] = 'shutdown'
        done.set()
        if thread is not None:
            thread.join(timeout=10)
        (output/'gpu-utilization.json').write_text(json.dumps(telemetry(readings,errors)))
        worker.store_artifacts(output)
        mark('worker_end', arm=arm, elapsed_s=time.monotonic()-started, episode_entered=entered)
        signal.alarm(0)
    return exit_code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=['qwen','david'])
    sys.exit(main(parser.parse_args().arm))
