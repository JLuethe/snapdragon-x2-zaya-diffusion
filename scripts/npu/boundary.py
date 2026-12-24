"""Compare long-prompt layer-zero state and independently decode Q6_K embeddings."""
import json
import math
import re
import struct
from functools import lru_cache
from scripts.check_heads import inspect
from scripts.npu.run import MODEL
from scripts.npu.evidence import BASE, OUT, rows


def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def decode(block):
    """Original, FP16 tile scale and additional FP16 output rounding."""
    d, = struct.unpack_from('<e', block, 208)
    scales = struct.unpack_from('<16b', block, 192)
    for i in range(256):
        group, lane = divmod(i, 128)
        sub, j = divmod(lane, 32)
        lo = block[group*64 + (sub%2)*32 + j] >> (4*(sub//2))
        hi = block[128+group*32+j] >> (2*sub)
        q = (lo & 15) + 16*(hi & 3) - 32
        scale = d*scales[i//16]
        tiled = half(scale)*q
        yield scale*q, tiled, half(tiled)


def capture(name, control):
    path = BASE/name
    sample, = rows(name)
    ref, = [r for r in rows(control) if r['case']=='long']
    if sample['tokens'] != ref['tokens'][:2] or sample['prompt'] != 1801 or sample['stop']!='limit':
        raise ValueError(name)
    device = 'CPU' if control=='raw-cpu' and name=='boundary-cpu' else 'HTP0'
    if device=='HTP0' and json.loads((path/'refs.json').read_text())!=dict(before=0,after=0,exit_code=0):
        raise ValueError('device status')
    def read(g, i):
        return (path/f'{g}-{i}.bin').read_bytes()
    indices = {}
    with (path/'ops.tsv').open() as stream:
        for line in stream:
            r = line.rstrip().split('\t')
            if r[0]!='N' or r[5]!='1':
                continue
            if r[4]!=device:
                raise ValueError('unexpected placement')
            match = re.match(r'cache_([kvrs])_l0 \(view\)',r[7])
            if match and r[6] in ('CPY','SET_ROWS') and ',0,' not in r[9]:
                k = match[1]
                if (r[8],r[10].split(',')[1]) != {'k':('f16','512'),'v':('f16','512'),
                                                    'r':('f32','10240'),'s':('f32','512')}[k]:
                    raise ValueError('unexpected layout')
                key = int(r[1]),k
                if key in indices:
                    raise ValueError('duplicate state')
                indices[key] = int(r[3])
    history, state, prev = [], {}, {}
    for g,width in enumerate([128]*14+[9,1],2):
        ids = struct.unpack(f'<{width}i', read(g,-100000))
        pos = len(history)
        history.extend(ids)
        for k in 'kvrs':
            idx = indices[g,k]
            raw = read(g,idx)
            if k in 'kv':
                slots = struct.unpack(f'<{width}q',read(g,-idx))
                if slots != tuple(range(pos,pos+width)) or raw[:pos*512]!=prev.get(k,b''):
                    raise ValueError('write outside committed prefix')
                prev[k] = raw[:len(history)*512]
                raw = prev[k][pos*512:]
            state[g,k] = raw
    if history[-1]!=sample['tokens'][0]:
        raise ValueError('decode input')
    return history, state


def compare():
    ids, cpu = capture('boundary-cpu','raw-cpu')
    same, htp = capture('boundary-htp','standard-none')
    other, keep = capture('boundary-keep','raw-cpu')
    if ids!=same or ids!=other:
        raise ValueError('unequal history')
    result = dict(matched_input_ids=len(ids), unique_ids=len(set(ids)), steps=[])
    changed = [0,0]
    for name, expected in [('boundary-htp',['f16']*15+['f32']),('boundary-keep',['f32']*16)]:
        with (BASE/name/'server.log').open() as f:
            types = [m[1] for line in f if (m:=re.search(
                r'HTP0 profile-op GET_ROWS\|token_embd.weight .*?q6_K x i32 -> (f\d+).*cycles [1-9]',line))]
        if types[1:]!=expected:
            raise ValueError('unexpected embedding dispatch')
    with open(MODEL,'rb') as model:
        index = {}
        if not inspect(model,index=index):
            raise ValueError('wrong model')
        shape, dtype, start = index['token_embd.weight']
        if shape != (2048,262147) or dtype!=14:
            raise ValueError('expected Q6_K')
        @lru_cache(maxsize=64)
        def reference(token):
            if not 0<=token<shape[1]:
                raise ValueError('token ID')
            model.seek(start+1680*token)
            cols = list(zip(*(v for _ in range(8) for v in decode(model.read(210)))))
            return [struct.pack('<2048f',*col) for col in cols]
        pos = 0
        for g,width in enumerate([128]*14+[9,1],2):
            a,b = [(BASE/name/f'{g}-0.bin').read_bytes() for name in ('boundary-cpu','boundary-keep')]
            original,tiled,rounded = (b''.join(col) for col in zip(*(reference(t) for t in ids[pos:pos+width])))
            if original!=a or tiled!=b:
                raise ValueError((g,'independent decode mismatch',original==a,tiled==b))
            if g==17:
                for j, (x,y) in enumerate(((original,tiled),(tiled,rounded))):
                    changed[j]=sum(u!=v for u,v in zip(struct.iter_unpack('<f',x),struct.iter_unpack('<f',y)))
            pos += width
            row = dict(end=pos, width=width)
            for k in 'kvrs':
                fmt = '<e' if k in 'kv' else '<f'
                x,y,z = [[i[0] for i in struct.iter_unpack(fmt,d[g,k])] for d in (cpu,htp,keep)]
                row[k] = [math.dist(x,v)/max(math.hypot(*x),1e-20) for v in (y,z)]
            result['steps'].append(row)
    result['decode_row_scale_changes'],result['simulated_extra_f16_changes']=changed
    return result


if __name__=='__main__':
    result = compare()
    print(result['steps'][-1])
    (OUT/'boundary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
