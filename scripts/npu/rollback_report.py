"""Verify the observed acceptance lengths, layer-zero state selection and subsequent target."""
import re
import struct
from scripts.npu.evidence import BASE,write
from scripts.npu.short_report import check,compare
from scripts.npu.timeline import causal,same_slot


def audit(mode):
    sf=mode=='draft-tidar-sf'
    name='injected-sf-post' if sf else 'injected-tf'
    folder=BASE/name
    records=check(name)
    control=check('timeline-'+mode)
    if len(records)!=8 or compare(records,control*8):
        raise ValueError('changed unforced output')
    starts=sorted(int(p.name.split('-')[0]) for p in folder.glob('*--100000.bin') if p.stat().st_size==29*4)
    if len(starts)!=8:
        raise ValueError('expected eight full prefills')
    events=[]
    pending=None
    with (folder/'server.log').open() as stream:
        for line in stream:
            match=re.search(r'ZAYA_INJECT (\d+) (\d+)',line)
            if match:
                if pending is not None:
                    raise ValueError('missing acceptance')
                pending=tuple(map(int,match.groups()))
            accepted=re.search(r'accepted (\d+)/7 draft tokens, new n_tokens = (\d+)',line)
            if pending and accepted:
                events.append((*pending,*map(int,accepted.groups())))
                pending=None
    def read(g,i):
        return (folder/f'{g}-{i}.bin').read_bytes()
    def ints(g,i,fmt='i'):
        return [v for v, in struct.iter_unpack('<'+fmt,read(g,i))]
    result=[]
    for requested,(start,record,event) in enumerate(zip(starts,records,events,strict=True)):
        pos=30 if sf else 29
        end=pos+requested+1
        if event!=(requested,pos,requested,end) or record['timing']['cache_n']!=0:
            raise ValueError(('unexpected acceptance',event))
        g=start+3
        nxt=g+(2 if sf else 3)
        ids=ints(g,-100000)
        expected=record['tokens'][pos-29:pos-29+9]
        if ids[:requested+1]!=expected[:requested+1] or (requested<7 and ids[1+requested]!=4):
            raise ValueError('invalid injected history')
        if ints(nxt,-100000)[0]!=expected[requested+1]:
            raise ValueError('wrong next input')
        for src,size,idx in [(-100010,10240,41),(-100020,512,56)]:
            for next_graph in ([nxt] if sf else [g+1,nxt]):
                slot,=ints(next_graph,src-1)
                if slot!=(7-requested if sf or next_graph==g+1 else 0):
                    raise ValueError('slot index')
                same_slot(read(g,idx),7-requested,read(next_graph,src),slot,size)
        for idx in (121,123):
            if ints(nxt,-idx,'q')[0]!=end or read(g,idx)[:end*512]!=read(nxt,idx)[:end*512]:
                raise ValueError('KV prefix')
        causal(read(nxt,-100001)[:512],end+1)
        result.append([mode,requested,event[2],end,7-requested,record['stop']])
    return result


if __name__=='__main__':
    write('rollback.csv','mode requested accepted committed rollback_slot stop'.split(),
          audit('draft-tidar')+audit('draft-tidar-sf'))
