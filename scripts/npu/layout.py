"""Relink the model translation unit in isolation with a selectable CCA layout."""
from pathlib import Path
import shlex
import subprocess

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--legacy',action='store_true',help='retain CPU ARANGE for diagnosis')
parser.add_argument('--cca',action='store_true',help='batch two single-step convolution taps')
parser.add_argument('--top1', action='store_true', help='replace 16-way expert sorting with direct argmax')
parser.add_argument('--cca-shaped',action='store_true',help='keep original add ranks after pairing taps')
args=parser.parse_args()
legacy=args.legacy
if sum((legacy,args.cca,args.top1,args.cca_shaped))>1:
    parser.error('select one diagnostic')
obj=Path('build/src/CMakeFiles/llama.dir')
src=Path('local/llama/src/models/zaya1.cpp').resolve()
variant = 'legacy' if legacy else ('cca' if args.cca else ('top1' if args.top1 else 'layout'))
if args.cca_shaped:
    variant='cca-shaped'
out=(Path('local/npu')/variant).resolve()
out.mkdir(exist_ok=True)
unity, = [p for p in (obj/'Unity').glob('*.cxx') if str(src) in p.read_text()]
original='    y = ggml_add(ctx, ggml_permute(ctx, y, 0, 2, 1, 3), ggml_reshape_2d(ctx, b, n_embd_head, n_group));'
assert src.read_text().count(original)==1
# Same logical permutation, bias and arithmetic. Materialize the input to ADD.
new='''    y = ggml_permute(ctx, y, 0, 2, 1, 3);
    if (!ggml_is_contiguous(y)) {
        y = ggml_cont(ctx, y);
    }
    y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, n_embd_head, n_group));'''
code=src.read_text().replace(original,new)
if args.top1:
    anchor='ggml_argsort_top_k(ctx0, real, 1)'
    assert code.count(anchor)==1
    code=code.replace(anchor,'ggml_reshape_2d(ctx0, ggml_argmax(ctx0, real), 1, n_rows)')
if args.cca or args.cca_shaped:
    anchor='    GGML_ASSERT(w->ne[3] == 2);'
    assert code.count(anchor)==1
    taps=Path('scripts/npu/cca.inc').read_text()
    if args.cca_shaped:
        taps=taps[:taps.index('        ggml_tensor * prev =')]+Path('scripts/npu/cca-shaped.inc').read_text()
    code=code.replace(anchor,anchor+'\n'+taps)
(out/'zaya1.cpp').write_text(code)
(out/'unit.cpp').write_text(unity.read_text().replace(str(src),str(out/'zaya1.cpp')))
flags = [f for line in (obj/'flags.make').read_text().splitlines() if line.startswith('CXX_')
         for f in shlex.split(line.split('=',1)[1])]
subprocess.run(['c++',*flags,'-I'+str(src.parent),'-c',str(out/'unit.cpp'),'-o',str(out/'unit.o')],check=True)
# For the pinned ZAYA graph, derive descending rollback indices by inclusive scan.
# The fill is out of place, so the backing convolution state is never modified.
graph=Path('local/llama/src/llama-graph.cpp')
arange="""    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));"""
replacement="""    GGML_ASSERT(K > 0 && K <= 32 && ggml_nelements(conv_x) >= K);
    ggml_tensor * shape = ggml_view_1d(ctx0, conv_x, K, 0);
    ggml_tensor * ones = ggml_fill(ctx0, shape, 1.0f);
    ggml_tensor * s_slot_rev = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ones), -1.0f, (float) K);"""
assert graph.read_text().count(arange)==1
(out/'graph.cpp').write_text(graph.read_text().replace(arange,arange if legacy else replacement))
subprocess.run(['c++',*flags,'-c',str(out/'graph.cpp'),'-o',str(out/'graph.o')],check=True)
objects=[str(p.resolve()) for p in obj.rglob('*.o') if p.name not in (unity.name+'.o','llama-graph.cpp.o')]
objects.append(str(out/'graph.o'))
assert len(objects)>10 and Path(str(unity)+'.o').is_file()
subprocess.run(['c++','-shared','-Wl,-soname,libllama.so.1',str(out/'unit.o'),*objects,
                '-Lbuild/bin','-lggml','-lggml-cpu','-lggml-base','-o',str(out/'new.so')],check=True)
(out/'new.so').replace(out/'libllama.so.1')
