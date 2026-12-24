"""Compare persistent buffers at matched committed positions without graph changes."""
import math
import re
import struct
from evidence import BASE, rows, write

# (prefix length, ordinary graph, two-forward graph, rollback distance)
POINTS = ((29,2,1,0), (35,8,4,2), (39,12,7,4))


def load(mode,prefix="persistent"):
    name=prefix+'-'+mode
    folder=BASE/name
    result,=rows(name)
    ref=next(x for x in rows('standard-'+mode) if x['case']=='sequence' and x['limit']==15)
    if any(result[k]!=ref[k] for k in ('tokens','stop','prompt')):
        raise ValueError('readback perturbed completion')
    if mode!='none':
        accepts=re.findall(r'accepted (\d+)/7 draft tokens, new n_tokens = (\d+)',(folder/'server.log').read_text())
        if accepts[:2]!=[('5','35'),('3','39')]:
            raise ValueError('different rollback positions')
    records={}
    for line in (folder/'ops.tsv').read_text().splitlines():
        r=line.split('\t')
        if r[0]!='N' or r[6] not in ('CPY','SET_ROWS'):
            continue
        match=re.match(r'cache_([rskv])_l(\d+) ',r[7])
        if not match or '(reshaped)' in r[7]:
            continue
        graph,idx=int(r[1]),int(r[3])
        file=folder/f'{graph}-{idx}.bin'
        if not file.exists():
            continue
        kind,layer=match.groups()
        key=graph,kind,int(layer)
        if key in records or r[4]!='HTP0':
            raise ValueError(key)
        data=file.read_bytes()
        if kind in 'kv':
            indices=(folder/f'{graph}--{idx}.bin').read_bytes()
            slots=[x[0] for x in struct.iter_unpack('<q',indices)]
            if r[8]!='f16' or r[10].split(',')[:2]!=['2','512']:
                raise ValueError('unexpected KV layout')
            records[key]=(data,slots)
        else:
            stride=int(r[10].split(',')[1])
            if r[8]!='f32' or stride!={'r':10240,'s':512}[kind]:
                raise ValueError('unexpected state layout')
            records[key]=(data,stride)
    return records


def values(entry,kind,position,rollback,expected):
    raw,layout=entry
    if kind in 'kv':
        if layout!=expected or position-1 not in layout:
            raise ValueError(('physical KV slot mismatch',position,layout))
        return struct.unpack_from('<256e',raw,512*(position-1))
    return struct.unpack_from('<%df'%(layout//4),raw,rollback*layout)


def compare(prefix,filename):
    a,b=load('none'),load('draft-tidar',prefix)
    results=[]
    for pos,ar,tf,rollback in POINTS:
        ordinary=list(range(29)) if pos==29 else [pos-1]
        verify=list(range(29)) if pos==29 else list(range(pos+rollback-8,pos+rollback))
        for kind in 'krvs':
            errors=[]
            for layer in range(40):
                x=values(a[ar,kind,layer],kind,pos,0,ordinary)
                y=values(b[tf,kind,layer],kind,pos,rollback,verify)
                error=math.dist(x,y)/max(math.hypot(*x),1e-20)
                if not math.isfinite(error):
                    raise ValueError('non-finite state')
                errors.append(error)
                results.append([pos,layer,kind,rollback if kind in 'rs' else '',
                                sum(u!=v for u,v in zip(x,y)),max(abs(u-v) for u,v in zip(x,y)),error])
            print(pos,kind,'different layers',sum(e>0 for e in errors),'first',next((i for i,e in enumerate(errors) if e>0),None),
                  'layer0/max/final',*[round(e,6) for e in (errors[0],max(errors),errors[-1])])
    write(filename,'positions layer buffer rollback differing_elements max_abs relative_l2'.split(),results)


if __name__=='__main__':
    compare('persistent','states.csv')
    compare('qkv','states-qkv.csv')
