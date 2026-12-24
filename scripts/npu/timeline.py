"""Audit real layer-zero sequence commits through the first disputed prediction."""
import math
import struct
import re
from scripts.npu.evidence import BASE,rows,write,MODES
from scripts.npu.short_report import check

# graph, number of real (non-mask) rows, committed rows, next target graph
STEPS = {
    'none': [(2,29,29,3)] + [(g,1,1,g+1) for g in range(3,13)],
    'draft-tidar': [(1,29,29,4),(4,8,6,7),(7,8,4,10)],
    'draft-tidar-sf': [(1,29,29,2),(2,1,1,4),(4,8,8,6),(6,5,1,8)],
}


def causal(raw, position):
    if len(raw)!=512 or any(value != (0 if i < position else -math.inf)
                           for i,(value,) in enumerate(struct.iter_unpack('<e',raw))):
        raise ValueError('unexpected visibility')


def same_slot(previous,slot,next_buffer,selected,size):
    if not (0<=slot<len(previous)//size and 0<=selected<len(next_buffer)//size
            and previous[slot*size:(slot+1)*size]==next_buffer[selected*size:(selected+1)*size]):
        raise ValueError('wrong rollback state')


def history_check(ids,state):
    projections={}
    for pos in range(30,40):
        current=state[pos,'r']
        if state[pos-1,'r'][1::2]!=current[::2]:
            raise ValueError('incorrect convolution history shift')
        projection=(current[1::2],state[pos,'s'])
        if projections.setdefault(ids[pos-1],projection)!=projection:
            raise ValueError('same ID has inconsistent raw projection')


def load(mode):
    name='timeline-'+mode
    row,=check(name)
    folder=BASE/name
    ref,=[r for r in rows('standard-'+mode) if r['case']=='sequence' and r['limit']==15]
    if any(row[k]!=ref[k] for k in ('prompt','tokens','stop')):
        raise ValueError('changed result')
    def read(graph,index):
        return (folder/f'{graph}-{index}.bin').read_bytes()
    def ints(graph,index,fmt='i'):
        return [v for v, in struct.iter_unpack('<'+fmt,read(graph,index))]
    expected=ints(2 if mode=='none' else 1,-100000)+row['tokens'][:10]
    if len(expected)!=39:
        raise ValueError('history')
    if mode!='none':
        accepts=re.findall(r'accepted (\d+/\d+) draft tokens, new n_tokens = (\d+)',(folder/'server.log').read_text())
        if accepts[:2]!=([('5/7','35'),('3/7','39')] if mode=='draft-tidar' else [('7/7','38'),('0/4','39')]):
            raise ValueError('acceptance changed')
    indices={}
    with (folder/'ops.tsv').open() as stream:
        for line in stream:
            r=line.rstrip().split('\t')
            if r[0]!='N' or r[5]!='1':
                continue
            if r[4]!='HTP0':
                raise ValueError('CPU node')
            if r[6] in ('SET_ROWS','CPY') and ',0,' not in r[9] and re.match(r'cache_[kvrs]_l0 \(view\)',r[7]):
                key=int(r[1]),r[7][6]
                if key in indices:
                    raise ValueError('duplicate state')
                indices[key]=int(r[3])
    committed={k:b'' for k in 'kv'}
    result={}
    pos=0
    for g,width,n,nxt in STEPS[mode]:
        if ints(g,-100000)[:n]!=expected[pos:pos+n]:
            raise ValueError('wrong accepted inputs')
        if mode!='none':
            mask=read(g,-100001)
            for j in range(width):
                causal(mask[j*512:(j+1)*512],pos+j+1)
        for k in 'kvrs':
            idx=indices[g,k]
            data=read(g,idx)
            if k in 'kv':
                slots=ints(g,-idx,'q')
                if slots!=list(range(pos,pos+len(slots))) or len(slots)<width or data[:pos*512]!=committed[k]:
                    raise ValueError('KV history changed')
                committed[k]=data[:(pos+n)*512]
                for j in range(n):
                    result[pos+j+1,k]=struct.unpack_from('<256e',data,(pos+j)*512)
            else:
                size,source=(10240,-100010) if k=='r' else (512,-100020)
                selected=0 if mode=='none' else ints(nxt,source-1)[0]
                same_slot(data,width-n,read(nxt,source),selected,size)
                for j in range(0 if pos else n-1,n):
                    result[pos+j+1,k]=struct.unpack_from(f'<{size//4}f',data,(width-1-j)*size)
        pos+=n
    history_check(expected,result)
    return expected,result


def report():
    history,base=load('none')
    table=[]
    for mode in MODES[1:]:
        inputs,actual=load(mode)
        if inputs!=history:
            raise ValueError('unmatched history')
        for pos in range(29,40):
            values=[]
            for k in 'kvrs':
                x,y=base[pos,k],actual[pos,k]
                error=math.dist(x,y)/max(math.hypot(*x),1e-20)
                if not math.isfinite(error):
                    raise ValueError('nonfinite values')
                values.append(error)
            for sel in (slice(1,2048,2),slice(2049,None,2)):
                x,y=base[pos,'r'][sel],actual[pos,'r'][sel]
                values.append(math.dist(x,y)/max(math.hypot(*x),1e-20))
            table.append([mode,pos,*values])
    write('timeline.csv','mode committed k_rel_l2 v_rel_l2 r_rel_l2 s_rel_l2 raw_q_rel_l2 raw_k_rel_l2'.split(),table)


if __name__=='__main__':
    report()
