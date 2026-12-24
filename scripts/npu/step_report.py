"""Compare like-for-like incremental histories and check probability readout."""
import argparse
import json
import re
from evidence import BASE, MODES, OUT, rows, trace, profile


def read(name):
    path=BASE/name
    log=(path/'guard.log').read_text()
    if 'Sampled peak' not in log or 'Stopped' in log or 'Traceback' in log:
        raise ValueError(name)
    records=list(map(json.loads,(path/'incremental.jsonl').read_text().splitlines()))
    data={r['case']: r for r in records}
    if len(records)!=5 or len(data)!=5:
        raise ValueError('incomplete suite')
    return data


def compare(cpu, run, control):
    result={}
    for key,ref in cpu.items():
        row=run[key]
        n=ref['position']
        if row['position']!=n or row['prompt']!=ref['prompt']:
            raise ValueError(key)
        a,b=ref['tokens'],row['tokens']
        same=a[:n-1]==b[:n-1]
        top=row['top']
        if len(top)!=5 or top[0][0]!=b[n-1]:
            raise ValueError('invalid ranking')
        result[key]=dict(position=n,shared_history=same,cpu_token=a[n-1],top=top,
                         gap=top[0][1]-top[1][1],drafted=row['drafted'],
                         complete_cpu_match=a==b and row['stop']==ref['stop'])
        if control:
            old=next(r for r in control if r['case']==key)
            result[key]['matches_control']=old['tokens']==b and old['stop']==row['stop']
    return result


def dispatch(name, width=8):
    path=BASE/name
    cfg=json.loads((path/'config.json').read_text())
    if not all(cfg[k] for k in ('strict','trace','sampling')) or cfg['mode'] not in MODES[1:]:
        raise ValueError(name)
    scheduler,ops=trace(path,width)
    device,_,_=profile(path)
    sample,=rows(name)
    if (any(role not in ('HTP0','metadata_or_inactive') for _,role in ops)
        or device['complete_weight_sets']!=40 or device['backend_samples']!=len(sample['tokens'])
        or sample['prompt']!=width or not sample['timing'].get('draft_n')
        or (width==8 and sample['tokens']!=rows('ar9')[0]['tokens'])):
        raise ValueError('invalid hardware probe')
    heads=[]
    with (path/'server.log').open() as f:
        for line in f:
            if 'HTP0 profile-op MUL_MAT|token_embd.weight ' not in line:
                continue
            _,_,shape,_,_,kernel,timing=line.split('|')
            n=int(shape.split(' -> 262147:')[1])
            us,cycles=map(int,re.match(r'usec (\d+) cycles (\d+)',timing).groups())
            if cycles>0:
                heads.append(dict(width=n,kernel=kernel.split()[0],us=us,cycles=cycles))
    if not heads:
        raise ValueError('missing vocabulary projection')
    return dict(mode=cfg['mode'],draft_max=cfg.get('draft_max',7),tokens=sample['tokens'],cpu_nodes=scheduler['CPU'],htp_nodes=scheduler['HTP0'],
                blocks=device['complete_weight_sets'],samples=device['backend_samples'],heads=heads)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vector',action='store_true')
    p.add_argument('--vocab',action='store_true')
    args=p.parse_args()
    if args.vocab:
        paired={k:dispatch(k,29) for k in ('seq-standard','seq-vocab','three-draft-tidar','three-draft-tidar-sf')}
        (OUT/'vocab-dispatch.json').write_text(json.dumps(paired,indent=2)+'\n')
    cpu=read('step-cpu')
    report={'step-cpu':compare(cpu,cpu,rows('raw-cpu'))}
    for prefix in ['step']+(['vector'] if args.vector else []):
        for mode in MODES:
            name=prefix+'-'+mode
            run=read(name)
            if mode!='none' and not all(r['drafted'] for r in run.values()):
                raise ValueError('no speculative verification')
            report[name]=compare(cpu,run,rows('standard-'+mode) if prefix=='step' else None)
    if args.vector:
        probes={k:dispatch(k) for k in ('postboot-draft-tidar','vector-check')}
        (OUT/'vector-dispatch.json').write_text(json.dumps(probes,indent=2)+'\n')
    for name,measurements in report.items():
        print(name,[(key,r['top'][0][0],round(r['gap'],4),r.get('matches_control')) for key,r in measurements.items()])
    (OUT/'incremental.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
