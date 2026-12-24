"""Reduce private diagnostics to operation metadata and numerical measurements."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import statistics as stats

BASE=Path('local/npu')
OUT=Path('results/npu')
MODES=('none','draft-tidar','draft-tidar-sf')
LAYERS=('attn_q','attn_k','attn_v','attn_output','ffn_gate_up_exps','ffn_down_exps')


def rows(name):
    if name in ('cpu4','cpu12','one-chat') and not (BASE/name).exists():
        name='ref-'+('one' if name=='one-chat' else name)
    return list(map(json.loads,(BASE/name/'samples.jsonl').read_text().splitlines()))


def trace(path, width=8):
    counts=Counter()
    ops=Counter()
    with (path/'ops.tsv').open() as f:
        first=f.readline().rstrip().split('\t')
        if first[7]!='embd' or first[9] not in ('2048,2,1,1',f'2048,{width},1,1'):
            raise ValueError(f'expected a fixed {width}-token probe')
        setup=first[9]=='2048,2,1,1'
        f.seek(0)
        for line in f:
            r=line.rstrip('\n').split('\t')
            if setup and int(r[1])==1:
                continue  # internal model setup
            if r[0]=='S':
                counts['splits']+=1
                for key,value in zip(('logical_bytes','prepare_us','submit_us','sync_us'),r[4:]):
                    counts[key]+=int(value)
            elif r[0]=='N':
                role=r[4] if r[5]=='1' else 'metadata_or_inactive'
                counts[role]+=1
                ops[r[6],role]+=1
            else:
                raise ValueError('unexpected record')
    if not counts['splits'] or not ops:
        raise ValueError('empty trace')
    return counts,ops


def profile(path):
    counts=Counter()
    kernels=defaultdict(Counter)
    blocks=defaultdict(Counter)
    ready=False
    with (path/'server.log').open() as f:
        for line in f:
            if 'server_run_i: model loaded' in line:
                ready=True
            if not ready:
                continue
            for kind,us,err in re.findall(r'ZAYA_QUEUE (read|write) (\d+) (\d+)',line):
                key=kind if err=='0' else kind+'_nonzero'
                counts[key]+=1
                counts[key+'_us']+=int(us)
            counts['backend_samples']+=line.count('Backend sampler selected token')
            if 'HTP0 profile-op ' not in line:
                continue
            op,io,_,types,_,label,timing=line.split('HTP0 profile-op ',1)[1].split('|',6)
            usec,cycles=map(int,re.match(r'usec (\d+) cycles (\d+)',timing).groups())
            if not cycles:
                counts['untimed']+=1
                continue
            if op=='OPBATCH':
                counts['batches']+=1
                counts['batch_us']+=usec
                continue
            kernel=label.split()[0]
            engine=kernel.split('-')[0]
            if engine not in ('hmx','hvx'):
                engine='other'
            counts[engine+'_us']+=usec
            counts[engine+'_cycles']+=cycles
            counts[op]+=1
            kernels[op,kernel,types].update(calls=1,us=usec,cycles=cycles)
            for block,weight in re.findall(r'blk\.(\d+)\.(\w+)\.weight',io):
                if op.startswith('MUL_MAT') and weight in LAYERS:
                    blocks[int(block)][weight]+=1
            for name in ('markov_w1','markov_w2','tidar_output','token_embd'):
                if name+'.weight' in io:
                    counts[name+'_'+op]+=1
    if not ready or not kernels:
        raise ValueError('missing device events')
    counts['complete_weight_sets']=sum(all(v[k] for k in LAYERS) for v in blocks.values())
    return counts,kernels,blocks


def write(name,cols,records):
    with (OUT/name).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols)
        w.writerows(records)


def inventory():
    matrix={}
    data={}
    hw=[]
    blocks=[]
    names=['orig8','layout8','live-hvx','fp16-trace','scale-4','scale-10','scale-20','scale-40',
           'res-draft-tidar','res-draft-tidar-sf','expert-probe',*['queue-'+m for m in MODES]]
    for name in names:
        path=BASE/name
        cnt,matrix[name]=trace(path)
        prof,k,b=profile(path)
        data[name]=dict(scheduler=dict(cnt),device=dict(prof),tokens=rows(name)[0]['tokens'])
        if name.startswith('queue-') or name=='expert-probe':
            if set(cnt).difference({'splits','logical_bytes','prepare_us','submit_us','sync_us','metadata_or_inactive','HTP0'}):
                raise ValueError('unexpected backend')
            if prof['complete_weight_sets']!=40 or prof['backend_samples']!=9 or not prof['ARGMAX'] or (name!='expert-probe' and not prof['write']):
                raise ValueError('insufficient hardware evidence')
            if data[name]['tokens']!=rows('ar9')[0]['tokens']:
                raise ValueError('token mismatch')
            for (op,kernel,types),v in sorted(k.items()):
                hw.append([name,op,kernel,types,v['calls'],v['us'],v['cycles']])
            for i,v in sorted(b.items()):
                blocks.append([name,i,*[v[w] for w in LAYERS]])
        print(name,cnt['CPU'],cnt['HTP0'],prof['complete_weight_sets'],prof['hmx_us'],prof['hvx_us'],prof['write'],prof['read'])
    keys=sorted(set().union(*matrix.values()))
    widths={}
    for w in (1,7,8,16,24):
        ref=rows('shape-cpu-'+str(w))[0]['tokens']
        trial='shape-block-'+str(w)
        got=rows(trial)[0]['tokens']
        c,_,_=profile(BASE/trial)
        if got!=ref or c['complete_weight_sets']!=1:
            raise ValueError(trial)
        widths[w]=dict(cpu=ref,block=got,device_weight_sets=c['complete_weight_sets'])
    (OUT/'widths.json').write_text(json.dumps(widths,indent=2)+'\n')
    write('compatibility.csv',['op','placement',*names],[[*key,*[matrix[n][key] for n in names]] for key in keys])
    write('kernels.csv','trial op kernel types calls us cycles'.split(),hw)
    write('layers.csv',['trial','layer',*LAYERS],blocks)
    (OUT/'profiles.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


def benchmarks():
    summary=[]
    samples={}
    refs={r['case']:r for r in rows('cpu4')}
    names=['cpu4','cpu12','one-chat',*['head-'+m for m in MODES[1:]],
           *[p+'-'+m for p in ('device','sleep','expert') for m in MODES]]
    for name in names:
        path=BASE/name
        if name in ("cpu4","cpu12","one-chat") and not path.exists():
            path=BASE/("ref-"+("one" if name=="one-chat" else name))
        log=(path/'guard.log').read_text()
        if 'Stopped' in log or 'Traceback' in log:
            raise ValueError(name)
        peak=float(re.search('Sampled peak ([0-9.]+)',log)[1])
        samples[name]=rs=rows(name)
        if len(rs)!=3*json.loads((path/'config.json').read_text())['repeat']:
            raise ValueError(name)
        means=re.findall(r'mean len =\s+([0-9.]+)',(path/'server.log').read_text())
        accepted=drafted=0
        for i,r in enumerate(rs):
            ref=refs[r['case']]
            r['match']=all(ref[k]==r[k] for k in ('tokens','stop','prompt','limit'))
            t=r['timing']
            accepted+=t.get('draft_n_accepted',0)
            drafted+=t.get('draft_n',0)
            if means:
                r['committed_per_cycle']=float(means[i])
        def med(key):
            return round(stats.median(r.get(key,r['timing'].get(key)) for r in rs),2)
        summary.append([name,len(rs),sum(r['match'] for r in rs),*[med(k) for k in
            ('prompt_per_second','predicted_per_second','ttft_ms','total_ms','cpu_cores')],
            round(max(r['rss_peak_kib'] for r in rs)/1024),peak,accepted,drafted,med('committed_per_cycle') if means else ''])
        print(*summary[-1])
    write('benchmarks.csv','trial requests matches prompt_tps decode_tps ttft_ms total_ms cpu_cores rss_mib peak_C accepted drafted committed_per_cycle'.split(),summary)
    (OUT/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    inventory()
    benchmarks()
