"""Build a private paired v81 DSP and host plugin using the existing pinned objects."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

os.umask(0o077)
os.environ.setdefault('QEMU_LD_PREFIX',str(Path.home()/'Code/qvac-a16/x86-sysroot'))
base=Path('local/hexagon/dsp').resolve()
obj=Path('CMakeFiles/ggml-htp-v81.dir')
src=Path('local/llama/ggml').resolve()
htp=src/'src/ggml-hexagon'
out=Path(tempfile.mkdtemp(prefix='fused.',dir='local/npu')).resolve()
print(out.relative_to(Path.cwd()),flush=True)
def edit(text,anchor,code):
    if text.count(anchor)!=1:
        raise ValueError(anchor)
    return text.replace(anchor,code)

source=htp/'htp/matmul-ops.c'
anchor='int op_matmul(struct htp_ops_context * octx) {'
body=Path('scripts/npu/fused-qkv.inc').read_text()
unit=out/source.name
unit.write_text(edit(source.read_text(),anchor,body+'\n'+anchor+'''
    if (octx->op_params[15]==0x5a515638) return zaya_project(octx);
'''))
flags=[f for line in (base/obj/'flags.make').read_text().splitlines() if line.startswith('C_')
       for f in shlex.split(line.split('=',1)[1])]
link=shlex.split((base/obj/'link.txt').read_text())
original=str(obj/(source.name+'.obj'))
if link.count(original)!=1 or link.count('-o')!=1:
    raise ValueError('unexpected DSP link command')
link[link.index('-o')+1]=str(out/'libggml-htp-v81.so')
link[link.index(original)]=str(out/'fused.obj')
subprocess.run([link[0],*flags,'-I'+str(source.parent),'-c',unit,'-o',out/'fused.obj'],cwd=base,check=True)
subprocess.run(link,cwd=base,check=True)
