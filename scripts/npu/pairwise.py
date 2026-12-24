"""Relink only a private v81 DSP variant using the pinned local build."""
from pathlib import Path
import argparse
import os
import shlex
import subprocess
import tempfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sf',action='store_true',help='use native single-precision additions')
args=parser.parse_args()
os.umask(0o077)
os.environ.setdefault('QEMU_LD_PREFIX',str(Path.home()/'Code/qvac-a16/x86-sysroot'))
base=Path('local/hexagon/dsp').resolve()
obj=Path('CMakeFiles/ggml-htp-v81.dir')
source=Path('local/llama/ggml/src/ggml-hexagon/htp/sum-rows-ops.c').resolve()
out=Path(tempfile.mkdtemp(prefix='pairwise.',dir='local/npu')).resolve()
anchor='static inline HVX_Vector hvx_row_reduce_sum_f32(const uint8_t * restrict src, uint32_t num_elems) {'
text=source.read_text()
if text.count(anchor)!=1:
    raise ValueError('pinned reduction changed')
unit=out/source.name
kernel=Path('scripts/npu/pairwise.inc').read_text()
if args.sf:
    kernel=kernel.replace('Q6_Vqf32_vadd_VsfVsf','Q6_Vsf_vadd_VsfVsf').replace(
        'Q6_Vqf32_vadd_Vqf32Vqf32','Q6_Vsf_vadd_VsfVsf').replace(
        'return Q6_Vsf_equals_Vqf32(hvx_vec_reduce_sum_qf32(groups[0]));','''HVX_Vector total = groups[0];
    for (int offset = 64; offset >= 4; offset /= 2)
        total = Q6_Vsf_vadd_VsfVsf(total,Q6_V_vror_VR(total,offset));
    return total;''')
unit.write_text(text.replace(anchor,anchor+'\n'+kernel))
flags=[f for line in (base/obj/'flags.make').read_text().splitlines() if line.startswith('C_')
       for f in shlex.split(line.split('=',1)[1])]
link=shlex.split((base/obj/'link.txt').read_text())
target=out/'libggml-htp-v81.so'
original=str(obj/(source.name+'.obj'))
if link.count(original)!=1 or link.count('-o')!=1:
    raise ValueError('unexpected DSP link command')
link[link.index('-o')+1]=str(target)
link[link.index(original)]=str(out/'pairwise.obj')
subprocess.run([link[0],*flags,'-I'+str(source.parent),'-c',unit,'-o',out/'pairwise.obj'],cwd=base,check=True)
subprocess.run(link,cwd=base,check=True)
if target.read_bytes()==(base/target.name).read_bytes():
    raise ValueError('unchanged DSP')
print(out.relative_to(Path.cwd()))
