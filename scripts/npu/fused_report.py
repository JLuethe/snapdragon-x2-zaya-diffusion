"""Gate private QKV traces on device evidence and export aggregate errors only."""
import argparse
import csv
from scripts.compare import MODES,requests
from collections import Counter
import json
from pathlib import Path
import re

from scripts.npu.evidence import BASE,OUT,rows
from scripts.npu.layer0_report import ROLES,error,floats
from scripts.npu.short_report import check

LABEL='hvx-zaya-q8k nhvx 8 vtcm 737280'
CASES=[('sequence',15),('json',6),('repeat',8),('long',7)]


def weight_type(layer,role):
    # Pinned Q4_K_M export mixes Q4_K and Q6_K value projections.
    high={0,1,2,3,4,7,10,13,16,19,22,25,28,31,34,35,36,37,38,39}
    return 14 if role=='v' and layer in high else 12


def preflight(model):
    from scripts.check_heads import inspect
    index={}
    with model.open('rb') as stream:
        if not inspect(stream,index=index):
            raise ValueError('expected TiDAR model')
    counts=Counter()
    for layer in range(40):
        for role,size in ROLES.items():
            name=f'blk.{layer}.attn_{role}.weight'
            shape,dtype,offset=index[name]
            row={12:1152,14:1680}[dtype]
            if (shape!=(2048,size) or dtype!=weight_type(layer,role)
                    or offset%32 or offset+row*size>model.stat().st_size):
                raise ValueError(name)
            counts[dtype]+=1
    return dict(q4_k=counts[12],q6_k=counts[14])


def calls(folder):
    timed=Counter()
    ready=False
    with (folder/'server.log' if (folder/'server.log').exists() else folder/'run.log').open() as stream:
        for line in stream:
            if 'server_run_i: model loaded' in line:
                ready=True
            if 'HTP0 profile-op MUL_MAT|' not in line or LABEL not in line:
                continue
            if not ready and (folder/'server.log').exists():
                continue
            _,io,dims,types,strides,kernel,timing=line.split('HTP0 profile-op ',1)[1].split('|',6)
            m=re.fullmatch(r'blk\.(\d+)\.attn_([qkv])\.weight x .*',io)
            if not m or kernel!=LABEL or not re.search(r'cycles [1-9]',timing):
                raise ValueError('invalid projection event')
            layer,role=m.groups()
            size=ROLES[role]
            shape=re.fullmatch(fr'2048:{size} x 2048:(\d+) -> {size}:\1',dims)
            expected='q6_K' if weight_type(int(layer),role)==14 else 'q4_K'
            if not shape or types!=expected+' x f32 -> f32':
                raise ValueError((dims,types))
            row='144:1152' if types.startswith('q4') else '210:1680'
            if strides!=f'{row} x 4:8192 -> 4:{4*size}' or not 1<=int(shape[1])<=128:
                raise ValueError('unsupported layout')
            timed[int(layer),role,int(shape[1])]+=1
    return timed


def isolated(cpu,trial):
    log=(trial/'run.log').read_text()
    if 'layer-zero replay complete' not in log or 'Sampled peak' not in log:
        raise ValueError('incomplete replay')
    counts=calls(trial)
    expected=Counter((0,r,n) for r in ROLES for n in (1,8,16))
    if counts!=expected:
        raise ValueError('missing fused dispatch')
    metrics={}
    for role,size in ROLES.items():
        for n in (1,8,16):
            key=role+str(n)
            result=error(floats(trial,key,n*size),floats(cpu,key,n*size))
            if result['rel_l2']>=1e-6:
                raise ValueError('isolated accuracy regression')
            metrics[key]=result
    return dict(errors=metrics,profiled_calls=sum(counts.values()),vtcm_bytes=737280,
                previous_materialized_bytes=2*2048*1536*4)


def mismatch(actual,ref):
    if actual['prompt']!=ref['prompt'] or actual['timing']['cache_n'] or ref['timing']['cache_n'] or actual['limit']>ref['limit']:
        raise ValueError('unmatched request')
    a,b=actual['tokens'],ref['tokens'][:actual['limit']]
    for pos,(u,v) in enumerate(zip(a,b),1):
        if u!=v:
            return pos
    if a!=b:
        return min(len(a),len(b))+1
    expected=ref['stop'] if len(ref['tokens'])<=actual['limit'] else 'limit'
    return 0 if actual['stop']==expected else 'stop'


def schedule(folder,layers,mode):
    graphs={}
    with (folder/'ops.tsv').open() as f:
        for line in f:
            r=line.rstrip().split('\t')
            if r[0]!='N' or r[5]!='1':
                continue
            if r[4]!='HTP0':
                raise ValueError('CPU compute')
            if r[6]!='MUL_MAT':
                continue
            m=re.fullmatch(r'blk\.(\d+)\.attn_([qkv])\.weight',r[12])
            if not m:
                continue
            key=int(m[1]),m[2]
            size,width,d2,d3=map(int,r[9].split(','))
            if (r[8]!='f32' or size!=ROLES[key[1]] or d2!=1 or d3!=1 or
                    not 1<=width<=128 or list(map(int,r[10].split(',')[:2]))!=[4,4*size]):
                raise ValueError('unsupported scheduler layout')
            graph=graphs.setdefault(r[1],{})
            if key in graph:
                raise ValueError('duplicate projection')
            graph[key]=width
    if mode=='none' and set(graphs.get('1',{}).values())=={2}:
        del graphs['1']  # pre-ready sequence-removal check
    required={(i,r) for i in range(40) for r in ROLES}
    if not graphs or any(g.keys()!=required or len(set(g.values()))!=1 for g in graphs.values()):
        raise ValueError('incomplete QKV graph')
    return Counter((i,r,width) for g in graphs.values() for (i,r),width in g.items() if i<layers)


def regression(run,ref):
    if any([(r.get('case'),r.get('limit')) for r in records]!=requests(True) for records in (run,ref)):
        raise ValueError('incomplete regression suite')
    differences={}
    for actual,control in zip(run,ref):
        delta=mismatch(actual,control)
        if delta:
            differences[f"{actual['case']}-{actual['limit']}"]=delta
    return dict(matches=14-len(differences),first_delta=differences)


def historical(mode):
    """Pin known failures by request identity, including repeated sequence limits."""
    if mode not in MODES:
        raise ValueError('unknown mode')
    with (OUT/'raw.csv').open() as stream:
        saved=[r for r in csv.DictReader(stream) if r['trial']=='standard-'+mode]
    if [(r['case'],int(r['limit'])) for r in saved]!=requests(True):
        raise ValueError('invalid historical suite')
    return {f"{r['case']}-{r['limit']}":int(r['first_delta_cpu']) for r in saved
            if int(r['first_delta_cpu'])}


def transitions(before,after):
    shared=before.keys() & after.keys()
    return dict(recovered=sorted(before.keys()-after.keys()),
                regressed=sorted(after.keys()-before.keys()),
                unresolved=sorted(shared),
                earlier=sorted(k for k in shared if isinstance(after[k],int)
                               and isinstance(before[k],int) and after[k]<before[k]))


def drafts(run,mode):
    proposed=accepted=0
    for r in run:
        n=r['timing'].get('draft_n',0)
        a=r['timing'].get('draft_n_accepted',0)
        if not 0<=a<=n or (mode=='none' and n):
            raise ValueError('invalid draft counts')
        proposed+=n
        accepted+=a
    if mode!='none' and not proposed:
        raise ValueError('no speculative execution recorded')
    return dict(proposed=proposed,accepted=accepted) if proposed else {}


def probe(name):
    folder=BASE/name
    config=json.loads((folder/'config.json').read_text())
    run=check(name)
    counts=drafts(run,config['mode'])
    roles=config.get('fused_roles','qkv') if config['fused_layers'] else ''
    if config['fused_layers'] and (roles not in ('qkv','qk','v','q','k','qv','kv')
                                  or config['fused_layers'] not in (1,4,10,20,40)):
        raise ValueError('invalid projection selection')
    if config.get('raw'):
        score=regression(run,rows('raw-cpu'))
        changes=transitions(historical(config['mode']),score['first_delta'])
        long=next(r for r in run if r['case']=='long')
        return dict(long_ms=long['total_ms'],**counts,mode=config['mode'],roles=roles,layers=config['fused_layers'] or 0,profiled_calls=None,
                    small_buffers=config['small_buffers'],vs_archive=changes,**score)
    expected=CASES if config['fused_probe'] else [('sequence',15)] if config.get('raw_sequence') else []
    if not expected or [(r['case'],r['limit']) for r in run]!=expected:
        raise ValueError('incomplete trial')
    layers=config['fused_layers'] or 0
    timed=calls(folder)
    scheduled=schedule(folder,layers,config['mode'])
    scheduled=Counter({k:v for k,v in scheduled.items() if k[1] in roles})
    if timed!=scheduled:
        raise ValueError(('unverified placement',sum(timed.values()),sum(scheduled.values())))
    ref=rows('raw-cpu')
    differences={}
    for r in run:
        control=min((c for c in ref if c['case']==r['case'] and c['limit']>=r['limit']),key=lambda c:c['limit'])
        differences[r['case']]=mismatch(r,control)
    return dict(**counts,mode=config['mode'],roles=roles,layers=layers,profiled_calls=sum(timed.values()),
                small_buffers=config['small_buffers'],first_delta=differences)


def compare_controls(summaries):
    controls={}
    for record in summaries:
        if record['profiled_calls'] is not None or record['layers']:
            continue
        key=record['mode'],record['small_buffers']
        if key in controls:
            raise ValueError('ambiguous full-suite control')
        controls[key]=record['first_delta']
    for record in summaries:
        if record['profiled_calls'] is not None or not record['layers']:
            continue
        key=record['mode'],record['small_buffers']
        if key not in controls:
            raise ValueError('include a raw control with matching mode and buffer policy')
        record['vs_control']=transitions(controls[key],record['first_delta'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated',nargs=2,type=Path)
    parser.add_argument('trials',nargs='*')
    args=parser.parse_args()
    if args.isolated:
        record=isolated(*args.isolated)
        (OUT/'fused-isolated.json').write_text(json.dumps(record,indent=2)+'\n')
        print(record)
    if args.trials:
        summaries=[]
        for name in args.trials:
            summary=probe(name)
            guard=(BASE/name/'guard.log').read_text()
            peak=re.findall(r'Sampled peak ([0-9.]+) C, elapsed ([0-9.]+) s',guard)
            if len(peak)!=1 or not 0<float(peak[0][0])<75 or not 0<float(peak[0][1])<=120:
                raise ValueError('incomplete or out-of-bounds guard record')
            summary.update(peak_c=float(peak[0][0]),guard_seconds=float(peak[0][1]))
            summaries.append(summary)
        compare_controls(summaries)
        print(summaries)
        (OUT/'fused-predictions.json').write_text(json.dumps(summaries,indent=2)+'\n')
