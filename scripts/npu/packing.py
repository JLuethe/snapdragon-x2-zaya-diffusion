"""Replay the private host planner offline against a successful weight allocation trace."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from scripts.npu.run import ROOT, MODEL


def trace(stream):
    creation={}
    initialized=set()
    sizes=[]
    for line in stream:
        if 'HTP0 model buffer size' in line:
            break
        if 'create_tensor: loading tensor ' in line:
            creation.setdefault(line.split()[-1],None)
        if 'HTP0 init-tensor ' in line:
            name=line.split('HTP0 init-tensor ')[1].split()[0]
            if name in initialized:
                raise ValueError('duplicate tensor')
            initialized.add(name)
        m=re.search(r'HTP0 allocated buffer: .* size (\d+) fd \d+ pinned 0',line)
        if m:
            sizes.append(int(m[1]))
    else:
        raise ValueError('incomplete model trace')
    if not initialized or not sizes or initialized-creation.keys():
        raise ValueError('incomplete allocation records')
    return [k for k in creation if k in initialized],sizes


def sections(source):
    for start,end in [('static size_t ggml_backend_hexagon_buffer_type_get_alignment(',
                       'static size_t parse_size('),
                      ('struct ggml_backend_hexagon_alloc_unit {',
                       'static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n('),
                      ('static bool zaya_qkv(', 'static void ggml_hexagon_graph_repack(')]:
        if source.count(start)!=1 or source.count(end)!=1:
            raise ValueError('host source changed')
        yield source[source.index(start):source.index(end,source.index(start))]


def validate(output,count,reference=None):
    *names,result=output.splitlines()
    expected={f'blk.{i}.attn_{r}.weight' for i in range(count) for r in 'qkv'}
    selected,*sizes=map(int,result.split())
    if (selected!=len(expected) or len(names)!=selected or set(names)!=expected or
            not sizes or any(n<=0 or n%(2<<20) for n in sizes)):
        raise ValueError('unexpected host selection or DMA64 layout')
    if reference is not None and sizes!=reference:
        raise ValueError('planner differs from recorded host allocations')
    return selected,sizes


def replay(build):
    with (ROOT/'local/npu/map-standard/server.log').open() as stream:
        names,observed=trace(stream)
    src=ROOT/'local/llama/ggml'
    htp=src/'src/ggml-hexagon'
    with TemporaryDirectory(dir=ROOT/'local/npu') as temp:
        work=Path(temp)
        (work/'planner.inc').write_text('\n'.join(sections((build/'dispatch.cpp').read_text())))
        binary=work/'packing'
        subprocess.run(['c++','-std=c++17','-O1',*['-I'+str(p) for p in
                        (work,src/'include',src/'src',htp,htp/'htp')],
                        'scripts/npu/packing.cpp','-Lbuild/bin','-lggml-base','-o',binary],check=True)
        report=dict(tensors=len(names),selected={},weight_maps={},evidence='offline host replay',
                    matched_default_allocations=len(observed))
        for cap,count in [(1024,0),(512,1),(512,4),(512,10),(512,20),(512,40),(546,40),(576,40),(640,40)]:
            env=dict(LD_LIBRARY_PATH=str(ROOT/'build/bin'),ZAYA_FUSED_LAYERS=str(count))
            out=subprocess.check_output([binary,MODEL,str(cap)],env=env,input='\n'.join(names)+'\n',text=True)
            selected,sizes=validate(out,count,observed if cap==1024 else None)
            if report['weight_maps'].setdefault(str(cap),sizes)!=sizes:
                raise ValueError('inconsistent plans across stages')
            report['selected'][str(count)]=selected
        return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    print(json.dumps(replay(args.build),indent=2))
