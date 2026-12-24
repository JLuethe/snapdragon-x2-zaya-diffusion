"""Account for logical host mapping events, never export addresses or FDs."""
import json
import re
from evidence import BASE, OUT, rows

EVENT=re.compile(r'HTP0 (mapped|unmapped) buffer: base (0x[0-9a-f]+) size (\d+) fd (\d+)(?: pinned (\d+))?')


def reduce_events(lines):
    active={}
    total=peak=maps=unmaps=0
    sizes=[]
    for line in lines:
        if 'mapping failed' in line or 'unmap failed' in line:
            raise ValueError('mapping error')
        event=EVENT.search(line)
        if not event:
            continue
        action,base,size,fd,pinned=event.groups()
        key=(base,fd)
        n=int(size)
        if action=='mapped':
            if key in active or pinned is None:
                raise ValueError('duplicate or unknown mapping')
            active[key]=(n,int(pinned))
            total+=n
            sizes.append(n)
            peak=max(total,peak)
            maps+=1
        else:
            if key not in active or active.pop(key)[0]!=n:
                raise ValueError('unmatched release')
            total-=n
            unmaps+=1
    if not maps or any(not pin for _,pin in active.values()):
        raise ValueError('missing events or outstanding unpinned mapping')
    return dict(maps=maps,unmaps=unmaps,peak_mapped_bytes=peak,
                unmatched_pinned_bytes=total,sizes_bytes=sorted(sizes))


if __name__=='__main__':
    folder=BASE/'map-standard'
    refs=json.loads((folder/'refs.json').read_text())
    samples=rows(folder.name)
    if any(refs.values()) or len(samples)!=2 or any(r['tokens']!=rows('ar9')[0]['tokens'] for r in samples):
        raise ValueError('trial failed')
    with (folder/'server.log').open() as log:
        summary=reduce_events(log)
    summary.update(refs=refs,requests=len(samples),server_hwm_kib=max(r['rss_peak_kib'] for r in samples))
    print(summary)
    (OUT/'mapping.json').write_text(json.dumps(summary,indent=2)+'\n')
