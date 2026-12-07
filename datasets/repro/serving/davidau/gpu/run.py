"""Run one engine on one dedicated GPU. Each measurement uses the archived vLLM inputs."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import base64

ROOT=Path(__file__).resolve().parent
INVENTORY=json.loads((ROOT/'weights.json').read_text())
URL='http://127.0.0.1:18080'
def note(event,**data):
    print(json.dumps({'engine_comparison':event,**data},ensure_ascii=False),flush=True)

def confirm(directory,entry):
    for filename,wanted in entry['files'].items():
        path=directory/filename
        if path.stat().st_size!=wanted['size']:raise ValueError(f'Unexpected size of {filename}')
        digest=hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(8*1024**2),b''):digest.update(chunk)
        if digest.hexdigest()!=wanted['sha256']:raise ValueError(f'Wrong digest for {filename}')

def fetch(engine,directory):
    from huggingface_hub import snapshot_download
    entry=INVENTORY[engine];directory.mkdir()
    snapshot_download(entry['repo'],revision=entry['revision'],allow_patterns=list(entry['files']),local_dir=str(directory),token=False,max_workers=8)
    confirm(directory,entry)
    note('weights_verified',repo=entry['repo'],revision=entry['revision'],files=len(entry['files']))

def command(engine,model,draft,use_draft,suite):
    cache=(suite=='agents');context=16384 if cache else 8192
    if engine=='sglang':
        server=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','qwen4',
                '--host','127.0.0.1','--port','18080','--tp-size','1','--random-seed','42','--dtype','bfloat16',
                '--context-length',str(context),'--max-running-requests','1','--kv-cache-dtype','bfloat16',
                '--qsa-indexer-dtype','fp8_e4m3','--mamba-ssm-dtype','bfloat16','--mem-fraction-static','0.85',
                '--chunked-prefill-size','8192','--linear-attn-prefill-backend','flashinfer',
                '--linear-attn-decode-backend','flashinfer','--no-ple-offload-embedding',
                '--enable-metrics','--enable-cache-report','--tool-call-parser','qwen4','--reasoning-parser','qwen4','--trust-remote-code']
        if not cache:server.append('--disable-radix-cache')
        if use_draft:server+=['--speculative-algorithm','DFLASH','--speculative-draft-model-path',str(draft),
                         '--speculative-dflash-block-size','8','--speculative-draft-kv-cache-dtype','bf16','--speculative-use-block-verification']
    else:
        weights=next(iter(INVENTORY['llamacpp']['files']));head=next(iter(INVENTORY['llamacpp-draft']['files']))
        server=['/app/llama-server','-m',str(model/weights),'--alias','qwen4','--host','127.0.0.1','--port','18080',
                '--ctx-size',str(context),'--parallel','1','--seed','42','--gpu-layers','all','--flash-attn','on',
                '--cache-type-k','bf16','--cache-type-v','bf16','--jinja','--slots','--metrics',
                '--cache-prompt' if cache else '--no-cache-prompt']
        if cache:server+=['--slot-save-path',str(model.parent/'slot-state')]
        if not use_draft:server+=['--spec-type','none']
        if use_draft:server+=['--spec-type','draft-dflash2','--model-draft',str(draft/head),'--gpu-layers-draft','all',
                              '--spec-draft-n-max','7','--cache-type-k-draft','bf16','--cache-type-v-draft','bf16']
    return server

def shutdown(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=14)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=8)

def snapshot(tag,at):
    try:
        with urllib.request.urlopen(URL+'/metrics',timeout=4) as resp:
            lines=resp.read(4*1024**2).decode().splitlines()
        selected=[line for line in lines if line and not line.startswith('#') and '_bucket{' not in line and any(k in line.lower() for k in ('draft','spec_','cache_hit','prompt_tokens','generation_tokens','prefix_hit'))]
        for offset in range(0,len(selected),12):note('metrics',tag=tag,when=at,rows=selected[offset:offset+12])
    except (OSError,ValueError) as exc:note('metrics_unavailable',tag=tag,when=at,error=type(exc).__name__)

def profile(args,workspace,which,suite,deadline):
    engine=args.engine; model=workspace/'model';draft=workspace/'draft';tag=which+'-'+suite
    (workspace/'slot-state').mkdir(exist_ok=True)
    cmd=command(engine,model,draft,which=='dflash2',suite);note('start_profile',tag=tag,command=cmd)
    logfile=workspace/(tag+'.log');start=time.monotonic()
    with logfile.open('wb') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=log,start_new_session=True)
        try:
            ready_by=min(deadline-15,start+660)
            while time.monotonic()<ready_by:
                if proc.poll() is not None:raise RuntimeError(f'Server exited with {proc.returncode}')
                try:
                    with urllib.request.urlopen(URL+'/v1/models',timeout=2) as response:
                        if any(m['id']=='qwen4' for m in json.load(response)['data']):break
                except (OSError,KeyError,ValueError):pass
                time.sleep(2)
            else:raise TimeoutError('Server readiness deadline')
            note('ready',tag=tag,startup_s=time.monotonic()-start)
            outfile=workspace/(tag+'.json');client=ROOT.parent/'client/engine_bench.py'
            cli=[sys.executable,str(client),'--url',URL,'--model','qwen4','--engine','llama.cpp' if engine=='llamacpp' else engine,
                 '--suite',suite,'--out',str(outfile),'--configuration',json.dumps(cmd)]
            if suite=='agents':cli+=['--reset-agent-cache','--save-native-inputs']
            if engine=='sglang':cli.append('--require-echo')
            if suite=='agents' and which=='dflash2' and engine=='sglang':cli.append('--sglang-spec-details')
            snapshot(tag,'before_workload')
            result=subprocess.run(cli,timeout=max(2,deadline-time.monotonic()-12))
            snapshot(tag,'after_workload')
            if outfile.exists():
                data=outfile.read_bytes();packed=base64.b64encode(gzip.compress(data,mtime=0)).decode()
                for i in range(0,len(packed),1600):note('result_part',tag=tag,offset=i,data=packed[i:i+1600])
                note('result_end',tag=tag,chars=len(packed),sha256=hashlib.sha256(data).hexdigest())
            if result.returncode:raise RuntimeError('Portable client reported a failure')
        finally:
            shutdown(proc)
            with logfile.open(errors='replace') as src:
                for line in src:
                    if 'draft acceptance =' in line or 'spec_accept' in line and 'len' in line:
                        note('acceptance_log',tag=tag,line=line.strip()[:650])
                    if 'dflash' in line.lower() and any(term in line.lower() for term in ('fused','falling back','draft kv ring')):
                        note('dflash_execution_path',tag=tag,line=line.strip()[:650])
            with logfile.open('rb') as src:
                src.seek(max(0,logfile.stat().st_size-3600));note('server_tail',tag=tag,text=src.read().decode(errors='replace'))

def main(args):
    if not args.execute:
        for arm,suite in [('ordinary','text'),('dflash2','text'),('dflash2','agents')]:
            note('offline_plan',engine=args.engine,arm=arm,suite=suite,command=command(args.engine,Path('/tmp/model'),Path('/tmp/draft'),arm=='dflash2',suite))
        return 0
    start=time.monotonic()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip()
    if len(gpu.splitlines())!=1 or 'RTX PRO 6000' not in gpu.upper() or 'SERVER EDITION' not in gpu.upper() or int(gpu.split(',')[1].strip())<90000:raise RuntimeError('Unexpected GPU: '+gpu)
    note('hardware',gpu=gpu,image=os.environ.get('RUN_IMAGE'),engine=args.engine)
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp);entries=[INVENTORY[args.engine],INVENTORY[args.engine+'-draft']]
        need=sum(f['size'] for e in entries for f in e['files'].values())+4*1024**3
        if shutil.disk_usage(directory).free<need:raise RuntimeError('Insufficient free disk')
        fetch(args.engine,directory/'model')
        failures=[]
        for which,suite in [('ordinary','text'),('dflash2','text'),('dflash2','agents')]:
            if start+args.seconds-time.monotonic()<120:
                failures.append((which,suite,'Insufficient remaining time'));break
            if which=='dflash2' and suite=='text':
                try:fetch(args.engine+'-draft',directory/'draft')
                except Exception as exc:
                    failures.append(('dflash2','draft download',str(exc)));note('draft_error',error=str(exc));break
            try:profile(args,directory,which,suite,start+args.seconds)
            except Exception as exc:
                failures.append((which,suite,str(exc)));note('profile_error',tag=which+'-'+suite,error=str(exc))
                if which=='dflash2' and suite=='text' and 'Server exited' in str(exc):break
        note('finished',failures=failures,elapsed_s=time.monotonic()-start)
        return int(bool(failures))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',choices=['sglang','llamacpp'],required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--seconds',type=int,default=2450)
    sys.exit(main(p.parse_args()))
