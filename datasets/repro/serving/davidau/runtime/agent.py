"""One continuous Qwen4 agent episode, with private grading and native prompt receipts."""

import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mission'))
import elixir

SEED = 20261207
EFFORT = 'xhigh'
JOINT_OUTPUT_LIMIT = 262144 + 131072
TEMPLATE = {'enable_thinking': True, 'reasoning_effort': EFFORT, 'preserve_thinking': True}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def persist(path, value):
    temp = path.with_suffix('.partial')
    temp.write_text(compact(value) + '\n')
    temp.replace(path)


def emit(**fields):
    print('ELIXIR_EVENT ' + compact(fields), flush=True)


def post(url, body, timeout, headers=None):
    request = Request(url, data=compact(body).encode(), headers={'Content-Type':'application/json', **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'HTTP {error.code}: '+error.read(1400).decode(errors='replace')) from error


def chat(messages, template):
    return {'model':'qwen4', 'messages':messages, 'tools':elixir.TOOL_SCHEMAS, 'chat_template_kwargs':template}


def ids_for(url, messages, template):
    value=post(url+'/v1/tokenize', {**chat(messages, template), 'add_generation_prompt':True}, 180)
    ids=value['tokens']
    if not ids or value.get('count',len(ids)) != len(ids):
        raise ValueError('Incomplete native tokenizer output')
    return ids


def proof(url, messages):
    high = ids_for(url,messages,{**TEMPLATE,'reasoning_effort':'high'})
    strongest = ids_for(url,messages,TEMPLATE)
    if high == strongest:
        raise ValueError('No observable effect from xhigh in the pinned chat renderer')
    pinned=json.loads(Path(__file__).with_name('native-receipt.json').read_bytes())
    if digest(strongest)!=pinned['xhigh']['sha256'] or digest(high)!=pinned['high']['sha256']:
        raise ValueError('Live renderer differs from the pinned target tokenizer on the actual mission')
    return {'high_sha256':digest(high),'xhigh_sha256':digest(strongest),'xhigh_tokens':len(strongest),
            'high_tokens':len(high),'first_difference':next((i for i,(x,y) in enumerate(zip(high,strongest)) if x!=y),min(len(high),len(strongest)))}


def progress(session):
    g=session.grade()
    return {k:v for k,v in g.items() if k != 'details' and not isinstance(v,(list,dict))}


def trim_history(messages, session):
    # Keep complete assistant/tool exchange groups, the original instructions and outstanding work.
    starts=[i for i,m in enumerate(messages) if i>=2 and m['role']=='assistant']
    if len(starts)<3:
        raise ValueError('Cannot shorten this individual exchange without losing input evidence')
    cut=starts[len(starts)//2]
    note={'role':'user','content':'Context handoff within the same shift. Your submitted manifest, orders, and tool state are still available. '+
          'Use release_status and read_manifest as needed to resume. Submitted inventory rows so far: '+str(len(session.submissions))+'.'}
    return [*messages[:2],note,*messages[cut:]],cut-2


def run(base_url, context_tokens, seconds, output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    session=elixir.new_session(seed=SEED)
    messages=[{'role':'system','content':elixir.SYSTEM_PROMPT},{'role':'user','content':elixir.USER_PROMPT}]
    modes=proof(base_url,messages)
    receipt={'seed':SEED,'model':'qwen4','reasoning_effort':EFFORT,'template':TEMPLATE,'effort_probe':modes,
             'context_capacity':context_tokens,'joint_output_limit':JOINT_OUTPUT_LIMIT,'sampling':{'temperature':0,'seed':42},'time_budget_s':seconds,'tools_sha256':digest(elixir.TOOL_SCHEMAS),
             'input_sha256':digest(messages),'turns':[],'compactions':[],'token_totals':{'prompt':0,'output':0,'cached':0},
             'milestones':[],'max_single_prompt':0,'max_single_prompt_plus_output':0,'timed_model_s':0.0,'tool_s':0.0,'nudges':0,'status':'running'}
    started=time.monotonic(); deadline=started+seconds; last_event=0; estimate=modes['xhigh_tokens']
    requested_headers={'x-sglext-return-input-ids':'1','x-sglext-return-output-ids':'1'}
    allowed={item['function']['name'] for item in elixir.TOOL_SCHEMAS}
    state_lock=threading.Lock()
    def hour_mark():
        with state_lock:
            point={'elapsed_s':round(time.monotonic()-started,3),'turns_completed':len(receipt['turns']),
                   'max_completed_prompt':receipt['max_single_prompt'],'completed_output_tokens':receipt['token_totals']['output'],
                   'grade':progress(session)}
        persist(out/'at-one-hour.json',point)
        emit(event='one_hour',**point)
    hour_timer=threading.Timer(max(0,3600-(time.monotonic()-started)),hour_mark)
    hour_timer.daemon=True
    if seconds>=3600:hour_timer.start()
    try:
        while time.monotonic()<deadline:
            remaining=deadline-time.monotonic()
            if remaining<2:
                break
            if estimate>=context_tokens-65536:
                actual=len(ids_for(base_url,messages,TEMPLATE))
                while actual+32768>=context_tokens:
                    messages,removed=trim_history(messages,session)
                    after=len(ids_for(base_url,messages,TEMPLATE));receipt['compactions'].append({'before':actual,'after':after,'removed_messages':removed})
                    if after>=actual:raise RuntimeError('Context compaction failed to reduce input size')
                    actual=after
                estimate=actual
            limit=min(JOINT_OUTPUT_LIMIT,context_tokens-estimate-16)
            if limit<1:raise ValueError('No generation capacity')
            body={**chat(messages,TEMPLATE),'reasoning_effort':EFFORT,'temperature':0,'seed':42,'tool_choice':'auto','max_tokens':limit,'stream':False}
            before=time.monotonic(); first=not receipt['turns']
            try:
                response=post(base_url+'/v1/chat/completions',body,max(1,deadline-before),requested_headers if first else None)
            finally:
                model_seconds=time.monotonic()-before;receipt['timed_model_s']+=model_seconds
            if response.get('error'):raise RuntimeError(str(response['error'])[:600])
            msg=response['choices'][0]['message'];finish=response['choices'][0]['finish_reason']; usage=response['usage']
            n_in,n_out=usage['prompt_tokens'],usage['completion_tokens'];kv=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            if first:
                ext=response.get('sglext') or {}; echoed=ext.get('input_ids'); output_ids=ext.get('output_ids');
                if not isinstance(echoed,list) or digest(echoed)!=modes['xhigh_sha256'] or len(echoed)!=n_in:
                    raise ValueError('First live request did not echo the independently rendered xhigh prompt')
                receipt['first_chat_receipt']={'exact_xhigh_prompt':True,'prompt_id_sha256':digest(echoed),'output_id_sha256':digest(output_ids) if output_ids else None}
            receipt['token_totals']['prompt']+=n_in;receipt['token_totals']['output']+=n_out
            if kv is not None:receipt['token_totals']['cached']+=kv
            receipt['max_single_prompt']=max(n_in,receipt['max_single_prompt']);receipt['max_single_prompt_plus_output']=max(n_in+n_out,receipt['max_single_prompt_plus_output'])
            calls=msg.get('tool_calls') or [];tokens=msg.get('reasoning_content') or msg.get('reasoning') or ''
            assistant={'role':'assistant','content':msg.get('content') or None}
            if tokens:assistant['reasoning_content']=tokens
            if calls:assistant['tool_calls']=calls
            step={'turn':len(receipt['turns'])+1,'prompt':n_in,'output':n_out,'cached':kv,'wall_s':round(model_seconds,4),
                  'finish':finish,'reasoning_chars':len(tokens),'message_sha256':digest(assistant),'action_names':[]}
            receipt['turns'].append(step)
            if finish=='length' and calls:
                assistant.pop('tool_calls',None);calls=[]
            messages.append(assistant); estimate=n_in+n_out+64
            for call in calls:
                fn=call['function'];name=fn['name'];tool_start=time.monotonic()
                try:
                    args=json.loads(fn['arguments']) if isinstance(fn['arguments'],str) else fn['arguments']
                    if name not in allowed or not isinstance(args,dict):raise ValueError('Unknown tool or invalid arguments')
                    with state_lock:
                        result=session.call(name,args)
                except (KeyError,ValueError,TypeError,IndexError,ArithmeticError) as error:
                    result={'error':str(error)[:400]}
                s=compact(result); estimate+=len(s.encode())+32
                messages.append({'role':'tool','tool_call_id':call['id'],'content':s})
                step['action_names'].append(name);receipt['tool_s']+=time.monotonic()-tool_start
            if not calls:
                if len(session.submissions)==len(session.docs) and session.release_submission is not None and finish=='stop':
                    receipt['status']='submitted';break
                messages.append({'role':'user','content':'The release is still open. Continue the same assignment with the available tools. Use release_status to locate pending work, and submit the final allocation when ready.'})
                receipt['nudges']+=1
            if time.monotonic()-last_event>=60 or first:
                last_event=time.monotonic();receipt['elapsed_s']=round(last_event-started,3)
                state=progress(session);persist(out/'checkpoint.json',{'state':state,'turn':len(receipt['turns']),'elapsed_s':receipt['elapsed_s'],'max_prompt':receipt['max_single_prompt']})
                receipt['milestones'].append({'elapsed_s':receipt['elapsed_s'],'turns':len(receipt['turns']),'submitted':state['submitted_documents'],'exact':state['exact_rows'],'max_prompt':receipt['max_single_prompt'],'output_tokens':receipt['token_totals']['output']})
                emit(event='progress',elapsed_s=receipt['elapsed_s'],turn=len(receipt['turns']),max_prompt=receipt['max_single_prompt'],output_tokens=receipt['token_totals']['output'],submitted=state['submitted_documents'],exact=state['exact_rows'])
    except (TimeoutError,URLError) as error:
        receipt['status']='time_budget' if time.monotonic()>=deadline-2 else 'transport_error';receipt['error']=str(error)[:600]
    except Exception as error:
        receipt['status']='error';receipt['error']=f'{type(error).__name__}: {error}'[:900]
    finally:
        hour_timer.cancel()
        if hour_timer.is_alive():hour_timer.join(timeout=3)
        if receipt['status']=='running':receipt['status']='time_budget'
        receipt['elapsed_s']=round(time.monotonic()-started,3);receipt['grade']=progress(session)
        persist(out/'mission-result.json',receipt);persist(out/'grade.json',session.grade())
        persist(out/'agent-deliverable.json',{'manifest':session.submissions,'order_allocation':session.release_submission})
        emit(event='result',status=receipt['status'],elapsed_s=receipt['elapsed_s'],grade=receipt['grade'],max_prompt=receipt['max_single_prompt'],turns=len(receipt['turns']),error=receipt.get('error'))
    return receipt
