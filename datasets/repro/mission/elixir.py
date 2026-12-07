"""Elixir: original, offline, stateful stock reconciliation mission."""
from __future__ import annotations
import random
from collections import defaultdict

SITES = ['Aster', 'Birch', 'Cedar', 'Dune', 'Elm', 'Fjord', 'Grove', 'Harbor']
SYSTEM_PROMPT = '''You are completing one warehouse release mission. Use the supplied tools. Work independently, preserve accuracy, and submit the deliverable incrementally. Tool outputs are the authoritative evidence. Do not assume an external shell, network, or files. The task is finished when every SKU has been submitted and you have checked the release status.'''
USER_PROMPT = '''ELIXIR - warehouse cutover reconciliation

A single cutover release needs a verified closing inventory for 576 products at eight depots. Each product has an opening stock and an ordered event journal. Reconstruct the closing stock at each depot and identify the journal events that were voided. Submit one manifest row per product. All quantities are whole units.

Rules: process journal entries in ascending sequence order. A receipt adds units; a dispatch subtracts units; a transfer subtracts from its source and adds to its destination; an adjustment adds the signed delta; a count replaces the current quantity at the named depot. A void cancels the referenced earlier non-void event completely, as though that event never occurred. The void has no other stock effect. Apply voids before replaying the journal; this also matters for a canceled count. No event is voided more than once. Opening balances are not events. All other journal entries remain effective even if a count later supersedes their effect at one depot. The result is the closing quantity after the last journal entry.

Use list_documents to enumerate products, and read_documents to obtain source evidence in batches. Submit the 8 closing quantities and the IDs of all voided events for each product using submit_manifest. Submissions can be replaced to correct mistakes. Use release_status to find missing rows and read_manifest to review saved rows. The calculate tool performs bounded arithmetic only. Then read the release plan and allocate the prioritized orders using the reconstructed stocks. Submit the full allocation as the single final release deliverable. The evaluator independently checks all values. Finish by reporting the status and any unresolved uncertainty. Do not invent evidence or declare completion for missing rows.'''

def schema(name, description, properties, required):
    return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':properties,'required':required,'additionalProperties':False}}}
TOOL_SCHEMAS = [
 schema('list_documents','List product source documents and their IDs.', {'offset':{'type':'integer','minimum':0},'limit':{'type':'integer','minimum':1,'maximum':100}}, []),
 schema('read_documents','Read one to four product source documents.', {'ids':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':4,'uniqueItems':True}}, ['ids']),
 schema('submit_manifest','Submit or replace one or more independent product rows. quantities must contain all eight named sites, voided_event_ids must contain exactly the canceled event IDs.', {'rows':{'type':'array','minItems':1,'maxItems':8,'items':{'type':'object','properties':{'document_id':{'type':'string'},'quantities':{'type':'object','properties':{s:{'type':'integer'} for s in SITES},'required':SITES,'additionalProperties':False},'voided_event_ids':{'type':'array','items':{'type':'string'},'uniqueItems':True}},'required':['document_id','quantities','voided_event_ids'],'additionalProperties':False}}}, ['rows']),
 schema('read_manifest','Read submitted manifest rows by IDs or page, for review and recovery.', {'ids':{'type':'array','items':{'type':'string'},'maxItems':24},'offset':{'type':'integer','minimum':0},'limit':{'type':'integer','minimum':1,'maximum':24}}, []),
 schema('calculate','Evaluate up to 24 integer arithmetic expressions using +, -, *, //, %, parentheses and unary signs; no stock-specific logic.', {'expressions':{'type':'array','minItems':1,'maxItems':24,'items':{'type':'string','maxLength':300}}}, ['expressions']),
 schema('get_release_plan','Read the bill of materials and priority-ordered cutover orders.', {}, []),
 schema('submit_release_plan','Submit or replace the complete order allocation.', {'allocations':{'type':'array','minItems':1,'maxItems':144,'items':{'type':'object','properties':{'order_id':{'type':'string'},'filled':{'type':'integer','minimum':0},'limiting_sku':{'type':['string','null']}},'required':['order_id','filled','limiting_sku'],'additionalProperties':False}}}, ['allocations']),
 schema('release_status','Return coverage and submission validation, without revealing the correct answers.', {}, [])]

class Session:
    def __init__(self, seed=20261207, *, miniature=False):
        self.seed=seed
        self.miniature=miniature
        self.docs={}
        self.submissions={}
        self.tool_calls=0
        self.release_submission=None
        rng=random.Random(seed)
        for i in range(1,13 if miniature else 577):
            did=f'ELX-{i:03d}'
            opening={s:rng.randint(90,260) for s in SITES}
            events=[]
            for j in range(1,25):
                eid=f'{did}-E{j:02d}'
                kind=rng.choice(['receipt','dispatch','transfer','adjustment','count'])
                site=rng.choice(SITES)
                if kind=='transfer':
                    dest=rng.choice([s for s in SITES if s!=site])
                    event={'id':eid,'sequence':j,'kind':kind,'source':site,'destination':dest,'units':rng.randint(1,24)}
                elif kind=='adjustment':
                    event={'id':eid,'sequence':j,'kind':kind,'site':site,'delta':rng.choice([-1,1])*rng.randint(1,15)}
                elif kind=='count':
                    event={'id':eid,'sequence':j,'kind':kind,'site':site,'units':rng.randint(90,250)}
                else:
                    event={'id':eid,'sequence':j,'kind':kind,'site':site,'units':rng.randint(1,25)}
                events.append(event)
            # Retrospective voids include counts and transfers; spread targets through the ledger.
            for k,target in enumerate(rng.sample(events,3),25):
                events.append({'id':f'{did}-E{k:02d}','sequence':k,'kind':'void','target_event_id':target['id']})
            self.docs[did]={'document_id':did,'product':f'Elixir component {i:03d}','opening':opening,'events':events}
        # All products enter the module graph. Modules can also be shared by kits.
        ids=list(self.docs); rng.shuffle(ids)
        module_count=2 if miniature else 96
        kit_count=2 if miniature else 48
        order_count=6 if miniature else 144
        self.modules={f'MOD-{i+1:03d}':{x:rng.randint(1,3) for x in sorted(ids[i*6:(i+1)*6])} for i in range(module_count)}
        module_ids=list(self.modules)
        self.kits={}
        for i in range(kit_count):
            selected=set(module_ids[2*i:2*i+2])
            selected.update(rng.sample(module_ids,min(2,len(module_ids))))
            self.kits[f'KIT-{i+1:03d}']={x:rng.randint(1,3) for x in sorted(selected)}
        self.orders=[{'order_id':f'ORD-{i+1:03d}','kit':f'KIT-{(i%kit_count)+1:03d}','requested':rng.randint(30,120)} for i in range(order_count)]
        self.expected={did:_solve(doc) for did,doc in self.docs.items()}
        stocks={did:sum(result[0].values()) for did,result in self.expected.items()}
        self.expected_allocations=[]
        for order in self.orders:
            bom=self._expand(order['kit'])
            filled=min(order['requested'],min(stocks[sku]//units for sku,units in bom.items()))
            for sku,units in bom.items(): stocks[sku]-=filled*units
            limiting=None if filled==order['requested'] else min(sku for sku,units in bom.items() if stocks[sku]<units)
            self.expected_allocations.append({'order_id':order['order_id'],'filled':filled,'limiting_sku':limiting})
    def _expand(self,kit):
        bom=defaultdict(int)
        for module,multiplier in self.kits[kit].items():
            for sku,units in self.modules[module].items(): bom[sku]+=multiplier*units
        return dict(bom)
    def call(self,name,arguments):
        self.tool_calls += 1
        if not isinstance(arguments,dict): return {'error':'arguments must be an object'}
        if name=='list_documents':
            offset=arguments.get('offset',0); limit=arguments.get('limit',24)
            if type(offset)!=int or type(limit)!=int or offset<0 or not 1<=limit<=100: return {'error':'invalid offset or limit'}
            ids=list(self.docs); return {'documents':[{'document_id':x,'product':self.docs[x]['product']} for x in ids[offset:offset+limit]],'total':len(ids),'next_offset':offset+limit if offset+limit<len(ids) else None}
        if name=='read_documents':
            ids=arguments.get('ids')
            if not isinstance(ids,list) or not 1<=len(ids)<=4 or any(not isinstance(x,str) or x not in self.docs for x in ids) or len(set(ids))!=len(ids): return {'error':'ids must be one to four distinct known document IDs'}
            # Deep copy prevents callers mutating evidence.
            import copy
            return {'documents':[copy.deepcopy(self.docs[x]) for x in ids]}
        if name=='submit_manifest':
            rows=arguments.get('rows')
            if not isinstance(rows,list) or not 1<=len(rows)<=8: return {'error':'rows must contain one to eight rows'}
            accepted=[]; errors=[]
            for index,row in enumerate(rows):
                if not isinstance(row,dict) or set(row)!={'document_id','quantities','voided_event_ids'}: errors.append({'index':index,'error':'invalid row fields'}); continue
                did=row['document_id']; q=row['quantities']; voids=row['voided_event_ids']
                if not isinstance(did,str) or did not in self.docs: errors.append({'index':index,'error':'unknown document'}); continue
                if not isinstance(q,dict) or set(q)!=set(SITES) or any(type(v)!=int for v in q.values()): errors.append({'index':index,'error':'quantities must contain exactly eight integer site values'}); continue
                if not isinstance(voids,list) or any(not isinstance(v,str) for v in voids) or len(set(voids))!=len(voids): errors.append({'index':index,'error':'invalid void IDs'}); continue
                self.submissions[did]={'quantities':dict(q),'voided_event_ids':sorted(voids)}; accepted.append(did)
            return {'accepted':accepted,'errors':errors,'submitted_count':len(self.submissions)}
        if name=='read_manifest':
            ids=arguments.get('ids')
            if ids is None:
                offset=arguments.get('offset',0); limit=arguments.get('limit',24)
                if type(offset)!=int or offset<0 or type(limit)!=int or not 1<=limit<=24: return {'error':'invalid page'}
                keys=sorted(self.submissions); ids=keys[offset:offset+limit]
                next_offset=offset+limit if offset+limit<len(keys) else None
            else:
                if not isinstance(ids,list) or len(ids)>24 or any(not isinstance(x,str) or x not in self.docs for x in ids) or len(set(ids))!=len(ids): return {'error':'invalid IDs'}
                next_offset=None
            return {'rows':[{'document_id':did,**self.submissions[did]} for did in ids if did in self.submissions],'missing_ids':[did for did in ids if did not in self.submissions],'next_offset':next_offset,'submitted_count':len(self.submissions)}
        if name=='calculate':
            expressions=arguments.get('expressions')
            if not isinstance(expressions,list) or not 1<=len(expressions)<=24: return {'error':'expressions must contain 1 to 24 strings'}
            result=[]
            for expression in expressions:
                try: result.append({'expression':expression,'value':_calculate(expression)})
                except (ValueError, ZeroDivisionError, SyntaxError, OverflowError): result.append({'expression':expression,'error':'invalid or out-of-range expression'})
            return {'results':result}
        if name=='get_release_plan':
            import copy
            return {'modules':copy.deepcopy(self.modules),'kits':copy.deepcopy(self.kits),'orders':copy.deepcopy(self.orders),'rules':'Each kit lists module quantities; each module lists component SKU quantities. Expand all modules, multiplying quantities and summing repeated SKU requirements. Pool closing inventory across all eight sites per SKU. Process orders in the listed order. For each order, fill as many whole kits as possible up to requested, consume the components immediately, and carry remaining stocks forward. For a partially filled order, limiting_sku is the lexicographically smallest SKU whose remaining stock after this order is less than the quantity needed for one further kit. For a fully filled order, limiting_sku is null. All components are required.'}
        if name=='submit_release_plan':
            rows=arguments.get('allocations')
            if not isinstance(rows,list) or len(rows)!=len(self.orders): return {'error':f'exactly {len(self.orders)} allocation rows required'}
            if any(not isinstance(r,dict) or set(r)!={'order_id','filled','limiting_sku'} or not isinstance(r['order_id'],str) or type(r['filled'])!=int or r['filled']<0 or (r['limiting_sku'] is not None and not isinstance(r['limiting_sku'],str)) for r in rows): return {'error':'invalid allocation row'}
            if [r['order_id'] for r in rows]!=[o['order_id'] for o in self.orders]: return {'error':'order IDs must appear once in priority order'}
            self.release_submission=[dict(r) for r in rows]
            return {'accepted':True,'orders':len(rows)}
        if name=='release_status':
            missing=[x for x in self.docs if x not in self.submissions]
            return {'submitted_count':len(self.submissions),'total':len(self.docs),'missing_document_ids':missing,'manifest_complete':not missing,'release_plan_submitted':self.release_submission is not None,'complete':not missing and self.release_submission is not None,'note':'Completeness only; correctness is independently graded after the run.'}
        return {'error':'unknown tool'}
    def grade(self):
        correct_values=0; correct_voids=0; exact_rows=0; details=[]
        for did,doc in self.docs.items():
            expected_q,expected_v=self.expected[did]; sub=self.submissions.get(did)
            if sub is None:
                details.append({'document_id':did,'submitted':False}); continue
            n=sum(sub['quantities'][s]==expected_q[s] for s in SITES)
            v=sub['voided_event_ids']==expected_v
            correct_values+=n; correct_voids+=int(v); exact_rows+=int(n==len(SITES) and v)
            details.append({'document_id':did,'submitted':True,'correct_site_values':n,'voids_correct':v,'exact':n==len(SITES) and v})
        allocation_exact=self.release_submission==self.expected_allocations
        return {'allocation_exact':allocation_exact,'release_plan_submitted':self.release_submission is not None,'total_documents':len(self.docs),'submitted_documents':len(self.submissions),'correct_site_values':correct_values,'total_site_values':len(self.docs)*len(SITES),'correct_void_sets':correct_voids,'exact_rows':exact_rows,'passed':exact_rows==len(self.docs) and allocation_exact,'tool_calls':self.tool_calls,'details':details}

def _solve(doc):
    voids=sorted(e['target_event_id'] for e in doc['events'] if e['kind']=='void')
    q=dict(doc['opening'])
    for e in sorted(doc['events'],key=lambda x:x['sequence']):
        if e['kind']=='void' or e['id'] in voids: continue
        k=e['kind']
        if k=='receipt': q[e['site']]+=e['units']
        elif k=='dispatch': q[e['site']]-=e['units']
        elif k=='transfer': q[e['source']]-=e['units']; q[e['destination']]+=e['units']
        elif k=='adjustment': q[e['site']]+=e['delta']
        elif k=='count': q[e['site']]=e['units']
    return q,voids

def _calculate(expression):
    import ast
    if not isinstance(expression,str) or len(expression)>300: raise ValueError()
    tree=ast.parse(expression,mode='eval')
    if sum(1 for _ in ast.walk(tree))>100: raise ValueError()
    def walk(node):
        if isinstance(node,ast.Constant) and type(node.value)==int: value=node.value
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value=walk(node.operand); value=value if isinstance(node.op,ast.UAdd) else -value
        elif isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod)):
            left=walk(node.left); right=walk(node.right)
            if isinstance(node.op,ast.Add): value=left+right
            elif isinstance(node.op,ast.Sub): value=left-right
            elif isinstance(node.op,ast.Mult): value=left*right
            elif isinstance(node.op,ast.FloorDiv): value=left//right
            else: value=left%right
        else: raise ValueError()
        if abs(value)>10**15: raise ValueError()
        return value
    return walk(tree.body)

def new_session(seed=20261207, *, miniature=False): return Session(seed, miniature=miniature)
