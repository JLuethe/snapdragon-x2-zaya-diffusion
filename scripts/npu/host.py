"""Generate local-only sampler guard and DSP queue timing sources."""
from pathlib import Path
import shlex
import subprocess

root = Path.cwd()
out = root/'local/npu/lib'
obj = Path('build/common/CMakeFiles/llama-common.dir')
src = Path('local/llama/common/sampling.cpp')
anchor = '    // apply reasoning budget first'
code = src.read_text()
assert code.count(anchor) == 1
code = code.replace(anchor, r'''
    if (getenv("ZAYA_DEVICE_SAMPLE")) {
        fprintf(stderr, "NPU-only rejected CPU token sampling at index %d\n", idx);
        fflush(stderr);
        std::_Exit(78);
    }
''' + anchor)
(out/'sampling.cpp').write_text(code)
flags = [f for line in (obj/'flags.make').read_text().splitlines() if line.startswith('CXX_')
         for f in shlex.split(line.split('=',1)[1])]
subprocess.run(['c++',*flags,'-I'+str(src.resolve().parent),'-c',str(out/'sampling.cpp'),
                '-o',str(out/'sampling.o')],check=True)
cmd = [s for s in shlex.split((obj/'link.txt').read_text()) if not s.startswith('-Wl,--dependency-file')]
cmd[cmd.index('-o')+1] = str(out/'common.so')
cmd[cmd.index('CMakeFiles/llama-common.dir/sampling.cpp.o')] = str(out/'sampling.o')
subprocess.run(cmd,cwd='build/common',check=True)
(out/'common.so').replace(out/'libllama-common.so.1')
