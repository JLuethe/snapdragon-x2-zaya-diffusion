"""Validate the stopped smaller-buffer control and export only aggregate sizes."""
import json
import re

from scripts.npu.evidence import BASE, OUT
from scripts.npu.packing import trace


def stopped(folder,plan):
    config=json.loads((folder/'config.json').read_text())
    refs=json.loads((folder/'refs.json').read_text())
    if not (config['small_buffers'] and config['maps'] and config['strict'] and
            config['fused_probe'] and not config['fused_dir'] and config['mode']=='none'):
        raise ValueError('wrong recovery trial')
    if refs!=dict(before=0,after=0,exit_code=1) or (folder/'samples.jsonl').exists():
        raise ValueError('unexpected recovery state')
    with (folder/'server.log').open() as stream:
        names,sizes=trace(stream)
    if len(names)!=plan['tensors'] or sizes!=plan['weight_maps']['512']:
        raise ValueError('allocation plan mismatch')
    mapped=[]
    failed=[]
    weights={}
    loading=True
    with (folder/'server.log').open() as stream:
        for line in stream:
            if 'HTP0 model buffer size' in line:
                loading=False
            if 'HTP0 profile-op ' in line or 'server_run_i: model loaded' in line:
                raise ValueError('unexpected device execution or ready state')
            item=re.search(r'HTP0 (allocated|mapped) buffer: .* size (\d+) fd (\d+) pinned 0',line)
            if item:
                action,size,fd=item.groups()
                if action=='allocated' and loading:
                    weights[fd]=int(size)
                elif action=='mapped' and fd in weights:
                    if int(size)!=weights[fd] or fd in mapped or failed:
                        raise ValueError('inconsistent mapping')
                    mapped.append(fd)
            failure=re.search(r'ZAYA single-attempt buffer mapping failed .* size (\d+) fd (\d+)',line)
            if failure:
                size,fd=failure.groups()
                if weights.get(fd)!=int(size) or fd in mapped:
                    raise ValueError('unexpected failure')
                failed.append(int(size))
    if len(failed)!=1 or len(weights)!=len(sizes):
        raise ValueError('missing or repeated failure')
    return dict(packing_target_mib=512,matched_weight_allocations=len(sizes),
                successful_weight_maps_bytes=[weights[fd] for fd in mapped],
                failed_weight_map_bytes=failed[0],profile_events=0,responses=0,refs=refs)


if __name__=='__main__':
    result=stopped(BASE/'small-0-none',json.loads((OUT/'packing.json').read_text()))
    (OUT/'recovery.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
