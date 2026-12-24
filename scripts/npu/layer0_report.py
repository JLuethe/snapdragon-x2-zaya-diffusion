"""Validate isolated layer-zero trials and export only aggregate errors."""
import argparse
import json
import math
import re
import struct
from array import array
from collections import Counter
from pathlib import Path

D=2048
ROLES={'q':1024,'k':256,'v':256}
MODES='cpu hmx hvx precise match pipeline pairwise sf held held_sf sum_hmx sum_hvx'.split()


def floats(folder,name,count):
    raw=(folder/(name+'.bin')).read_bytes()
    data=array('f')
    data.frombytes(raw)
    if len(data)!=count or not all(map(math.isfinite,data)):
        raise ValueError(f'invalid {name} shape or nonfinite data')
    return data


def error(x,y):
    if len(x)!=len(y) or not x:
        raise ValueError('mismatched rows')
    return dict(rel_l2=math.dist(x,y)/max(math.hypot(*y),1e-30),
                max_abs=max(abs(a-b) for a,b in zip(x,y)))


def worst(x,y):
    return {k:max(x[k],y[k]) for k in x}


def profile(path,mode):
    log=(path/'run.log').read_text()
    if 'layer-zero replay complete' not in log or 'Sampled peak' not in log:
        raise ValueError('incomplete run')
    ops=Counter()
    engines=[]
    for line in log.splitlines():
        if 'HTP0 profile-op ' not in line:
            continue
        op,_,dims,types,_,kernel,timing=line.split('HTP0 profile-op ',1)[1].split('|',6)
        if not re.search(r'cycles [1-9]',timing):
            raise ValueError('untimed '+op)
        ops[op]+=1
        if op=='MUL_MAT':
            engines.append(kernel.split()[0])
        if op=='SUM_ROWS' and (not dims.startswith('2048:') or types!='f32 -> f32'):
            raise ValueError('unexpected reduction')
    if mode in ('hmx','hvx'):
        expected=dict(ADD=6,MUL=12,RMS_NORM=6,MUL_MAT=9,OPBATCH=15)
        kernels=['hvx-tiled']*3+[mode+'-tiled']*6
    elif mode.startswith('sum_'):
        expected=dict(MUL_MAT=1,OPBATCH=1)
        kernels=[mode[4:]+'-tiled']
    else:
        kernels=[]
        if mode=='precise':
            expected=dict(GET_ROWS=3,MUL=3,SUM_ROWS=3,OPBATCH=3)
        elif mode=='match':
            expected=dict(ABS=3,ARGMAX=3,CLAMP=3,DIV=3,GET_ROWS=6,MUL=6,OPBATCH=3,SCALE=12,SUM_ROWS=3)
        else:
            expected=dict(ABS=16,ADD=16,ARGMAX=16,CLAMP=16,DIV=16,GET_ROWS=64,MUL=96,
                          OPBATCH=16,RMS_NORM=16,SCALE=64,SUM_ROWS=48)
    if mode in ('held','held_sf'):
        expected={op:4*count for op,count in expected.items()}
    if ops!=expected or engines!=kernels:
        raise ValueError((mode,ops,engines))
    return dict(events=dict(ops),matmul=dict(Counter(engines)))


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def grid_errors(x,actual):
    if len(x)!=D or len(actual)!=D:
        raise ValueError('grid length')
    changed=0
    peak=0
    for i in range(0,D,256):
        block=x[i:i+256]
        m=max(block,key=abs)
        inv=f32(-127/m) if m else 0
        d=f32(1/inv) if inv else 0
        for a,b in zip(block,actual[i:i+256]):
            code=round(f32(a*inv))
            changed+=round(b*inv)!=code if inv else b!=0
            peak=max(peak,abs(b-f32(code*d)))
    return dict(code_differences=changed,max_abs=peak)


def cancellation(x):
    if len(x)!=8*256:
        raise ValueError('cancellation shape')
    result=[]
    for start in (0,128):
        pairs=[(x[b*256+i],(2046-start/256)*2**(-10-i%5))
               for b in range(8) for i in range(start,start+128)]
        result.append(dict(exact=sum(a==b for a,b in pairs),
                           matches_half=sum(a==struct.unpack('e',struct.pack('e',b))[0] for a,b in pairs),
                           max_abs=max(abs(a-b) for a,b in pairs)))
    return result


def report(paths):
    cpu=paths['cpu']
    result=dict(profiles={k:profile(v,k) for k,v in paths.items() if k!='cpu'})
    stages={}
    for n in (1,8,16):
        for stage in ('add','scale','rms','norm'):
            ref=floats(cpu,f'full{n}-{stage}',D*n)
            for kind in ('full','half'):
                key=f'{kind}{n}-{stage}'
                vals=floats(paths['hmx'],key,D*n)
                if vals!=floats(paths['hvx'],key,D*n):
                    raise ValueError('solver affected scaling')
                stages[key]=error(vals,ref)
    result['stages']=stages
    original=floats(Path('local/npu/boundary-cpu'),'17-0',D)
    added=[f32(a+b) for a,b in zip(original,floats(cpu,'res_scale_in.bias',D))]
    scaled=[f32(a*b) for a,b in zip(added,floats(cpu,'res_scale_in.weight',D))]
    denom=math.sqrt(math.sumprod(scaled,scaled)/D+1e-5)
    rms=[a/denom for a in scaled]
    normalized=[a*b for a,b in zip(rms,floats(cpu,'blk.0.attn_norm.weight',D))]
    result['arithmetic_control']={s:error(floats(cpu,'full1-'+s,D),v) for s,v in
                                  zip(('add','scale','rms','norm'),(added,scaled,rms,normalized))}
    history=Path('local/npu/boundary-cpu')
    qk=floats(history,'17-41',2560)[1::2]
    result['saved_cpu_state']={
        'q':error(floats(cpu,'q1',1024),qk[:1024]),
        'k':error(floats(cpu,'k1',256),qk[1024:]),
        'delayed_v':error(floats(cpu,'v1',256)[128:],floats(history,'17-51',128))}

    activation=floats(cpu,'full1-norm',D)
    result['grid']={}
    result['projection']={}
    for role,size in ROLES.items():
        result['grid'][role]=grid_errors(activation,floats(paths['match'],'grid-'+role,D))
        weights=floats(cpu,'blk.0.attn_'+role+'.weight',D*size)
        exact=[math.sumprod(weights[i:i+D],activation) for i in range(0,len(weights),D)]
        measurements={}
        for n in (1,8,16):
            if floats(cpu,f'full{n}-norm',D*n)!=activation*n:
                raise ValueError('width-dependent reference input')
            baseline=floats(cpu,role+str(n),size*n)
            modes=['cpu','hmx','hvx']+(['precise','match'] if n==1 else [])
            for mode in modes:
                name='precise-'+role if mode in ('precise','match') else role+str(n)
                vals=floats(paths[mode],name,size*n)
                measurements[f'{mode}{n}']=dict(cpu=error(vals,baseline),dot=error(vals,exact*n))
        result['projection'][role]=measurements
    result['accumulation']={k:cancellation(floats(paths[k],'accumulation',2048)) for k in ('sum_hmx','sum_hvx')}
    result['pipeline']={}
    for mode in ('pipeline','pairwise','sf','held','held_sf'):
        held=mode.startswith('held')
        case='held' if held else 'pipeline'
        ref=floats(cpu,case,(64 if held else 16)*1536)
        vals=floats(paths[mode],case,len(ref))
        offset=0
        summary={}
        for role,size in ROLES.items():
            peak=dict(rel_l2=0,max_abs=0)
            for p in range(offset,len(ref),1536):
                peak=worst(peak,error(vals[p:p+size],ref[p:p+size]))
            summary[role]=peak
            offset+=size
        result['pipeline'][mode]=summary
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument('--'+mode.replace('_','-'),type=Path,required=True)
    args=vars(parser.parse_args())
    if len(set(p.resolve() for p in args.values()))!=len(args):
        raise ValueError('duplicate trial')
    data=report(args)
    Path('results/npu/layer0.json').write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(data['accumulation'],data['grid'])
