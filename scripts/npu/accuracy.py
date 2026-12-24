"""Compare greedy token IDs and stops across raw trials without publishing responses."""
import argparse
import json
from evidence import BASE, MODES, OUT, rows, write


def difference(ref,row):
    for key in ('case','limit','prompt'):
        if ref[key]!=row[key]:
            raise ValueError(key)
    a,b=ref['tokens'],row['tokens']
    if a==b:
        return 0 if ref['stop']==row['stop'] else 'stop'
    return next((n for n,(x,y) in enumerate(zip(a,b),1) if x!=y),min(len(a),len(b))+1)


def raw():
    cpu=rows('raw-cpu')
    if len(cpu)!=14:
        raise ValueError('incomplete CPU suite')
    details=[]
    for prefix in ('standard','raw'):
        ordinary=rows(prefix+'-none')
        for mode in MODES:
            trial=prefix+'-'+mode
            rs=rows(trial)
            if len(rs)!=14:
                raise ValueError('incomplete suite')
            for ref,ar,row in zip(cpu,ordinary,rs,strict=True):
                details.append([trial,row['case'],row['limit'],row['prompt'],len(row['tokens']),row['stop'],
                                difference(ref,row),difference(ar,row)])
            print(trial,'CPU matches',sum(difference(a,b)==0 for a,b in zip(cpu,rs)),
                  'ordinary matches',sum(difference(a,b)==0 for a,b in zip(ordinary,rs)))
    write('raw.csv','trial case limit prompt_n generated stop first_delta_cpu first_delta_ordinary'.split(),details)


def margins(names):
    data={}
    for name in names:
        rs=list(map(json.loads,(BASE/name/'margins.jsonl').read_text().splitlines()))
        if len(rs)!=5:
            raise ValueError(name)
        data[name]=rs
        print(name,[(r['case'],r['selected'],round(r['gap'],4)) for r in rs])
    (OUT/'margins.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--margins',nargs='+')
    args=parser.parse_args()
    raw()
    if args.margins:
        margins(args.margins)
