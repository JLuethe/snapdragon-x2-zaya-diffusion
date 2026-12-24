"""Build a private fault-injection library for the 29-token sequence fixture only."""
from pathlib import Path
import shlex
import subprocess

out=Path('local/npu/rollback-lib').resolve()
out.mkdir(exist_ok=True)
obj=Path('build/common/CMakeFiles/llama-common.dir')
src=Path('local/llama/common/speculative.cpp').resolve()
code=src.read_text()
anchor='            // a new draft has been sampled'
if code.count(anchor)!=1:
    raise ValueError('draft hook changed')
code=code.replace(anchor,r"""
            // Change only the first proposal of each uncached sequence request.
            // The target, sampler, acceptance and state machinery remain unmodified.
            if (const char * start=getenv("ZAYA_INJECT_AT")) {
                if (dp.pos0==atoi(start) && !result.empty()) {
                    static int requested=0;
                    constexpr int ids[]={236743,236828,236764,236743,236819,236764,236743,236770,236771};
                    const int first=dp.pos0-28;
                    if (requested>7 || result.size()!=7 || first<1 || first>2 ||
                        dp.id_last!=ids[first-1] || (dp.result_q && !dp.result_q->empty())) std::_Exit(79);
                    for (int i=0;i<7;++i) result[i]=i==requested ? 4 : ids[first+i];
                    fprintf(stderr,"ZAYA_INJECT %d %d\n",requested++,int(dp.pos0));
                }
            }
"""+anchor)
sf='            out->assign(draft_out.begin() + s * K, draft_out.begin() + s * K + (size_t) n_keep);'
if code.count(sf)!=1:
    raise ValueError('single-forward hook changed')
code=code.replace(sf,sf+r"""
            // Single-forward obtains proposals in post_verify, after output token 2.
            if (getenv("ZAYA_INJECT_AT") && reqs[s].prev_token==236828 && n_keep==7) {
                static int requested=0;
                if (requested>7) std::_Exit(79);
                constexpr int ids[]={236764,236743,236819,236764,236743,236770,236771};
                for (int i=0;i<7;++i) (*out)[i]=i==requested ? 4 : ids[i];
                fprintf(stderr,"ZAYA_INJECT %d 30\n",requested++);
            }
""")
(out/'speculative.cpp').write_text(code)
flags=[f for line in (obj/'flags.make').read_text().splitlines() if line.startswith('CXX_')
       for f in shlex.split(line.split('=',1)[1])]
subprocess.run(['c++',*flags,'-O1','-I'+str(src.parent),'-c',str(out/'speculative.cpp'),
                '-o',str(out/'speculative.o')],check=True)
cmd=[s for s in shlex.split((obj/'link.txt').read_text()) if not s.startswith('-Wl,--dependency-file')]
cmd[cmd.index('-o')+1]=str(out/'common.so')
cmd[cmd.index('CMakeFiles/llama-common.dir/sampling.cpp.o')]=str(Path('local/npu/lib/sampling.o').resolve())
cmd[cmd.index('CMakeFiles/llama-common.dir/speculative.cpp.o')]=str(out/'speculative.o')
subprocess.run(cmd,cwd='build/common',check=True)
(out/'common.so').replace(out/'libllama-common.so.1')
