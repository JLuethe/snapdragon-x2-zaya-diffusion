"""Guard one fixed-input ZAYA trial. Raw server logs and tensor dumps stay local."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT.parent / 'snapdragon-x2-hexengine-lab/scripts/guard.py'
CORES = {'little': ('0-3', 4), 'big': ('6-17', 12), 'all': ('0-17', 18)}
MODEL = 'models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf'


def sample(pid):
    base = Path('/proc') / str(pid)
    ticks = (base / 'stat').read_text().split()
    high = next(int(s.split()[1]) for s in (base / 'status').read_text().splitlines() if s.startswith('VmHWM:'))
    return (int(ticks[13]) + int(ticks[14])) / os.sysconf('SC_CLK_TCK'), high


def request(url, pid, ids, limit):
    body = dict(prompt=ids, n_predict=limit, temperature=0, seed=17, repeat_penalty=1.0,
                stream=True, cache_prompt=False, return_tokens=True)
    req = urllib.request.Request(url+'/completion', json.dumps(body).encode(), {'Content-Type':'application/json'})
    cpu0, _ = sample(pid)
    start = time.monotonic()
    first = None
    tokens = []
    timing = None
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            event = json.loads(line[6:])
            if event.get('tokens'):
                if first is None:
                    first = time.monotonic()
                tokens.extend(event['tokens'])
            if event.get('stop'):
                timing = event['timings']
                stop = event['stop_type']
                if len(tokens) != event['tokens_predicted'] or event['truncated']:
                    raise RuntimeError('incomplete stream')
    elapsed = time.monotonic() - start
    cpu, high = sample(pid)
    if not timing or not first or timing.get('cache_n', 0):
        raise RuntimeError('missing timing, empty or cached response')
    return dict(tokens=tokens, stop=stop, prompt=timing['prompt_n'], limit=limit,
                ttft_ms=round(1000*(first-start),2), total_ms=round(1000*elapsed,2),
                cpu_cores=round((cpu-cpu0)/elapsed,2), rss_peak_kib=high,
                timing=timing)


def check_device_access():
    for path in ('/dev/fastrpc-cdsp', '/dev/dri/renderD128'):
        if not os.access(path, os.R_OK | os.W_OK):
            raise PermissionError(f'Read/write access required for {path}. Check device permissions after reboot.')


def trial(args, out):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(('LLAMA_ARG_', 'GGML_HEXAGON_', 'ZAYA_')) or k == 'LD_PRELOAD':
            del env[k]
    for k in ('GGML_BACKEND_PATH','GGML_SCHED_DEBUG','GGML_HEXAGON_PROFILE','ZAYA_TRACE','ZAYA_DUMP','ZAYA_CONSISTENT','ZAYA_STRICT'):
        env.pop(k, None)
    device = args.target != 'cpu'
    if device:
        check_device_access()
        htp = ROOT/'local/hexagon'
        rpc = Path(env.get('FASTRPC_LIB', ROOT.parent/'X2-NVIDIA-Nemotron-Labs-Dory2.0/.local/v04/rpc-lib')).resolve()
        variant = 'experts' if args.experts else ('queue' if args.queue else 'standard')
        if args.vector:
            variant='vector'
        if args.vocab:
            variant='vocab'
        if args.qkv:
            variant='qkv'
        plugin = ROOT/'local/npu/safe'/variant/'libggml-hexagon.so'
        for lib in (plugin, htp/'dsp/libggml-htp-v81.so',rpc/'libcdsprpc.so'):
            if not lib.is_file():
                raise FileNotFoundError(lib)
        if b'ZAYA single-attempt buffer mapping failed' not in plugin.read_bytes():
            raise RuntimeError('Rebuild the single-attempt FastRPC plugin before using HTP0')
        env.update(GGML_BACKEND_PATH=str(plugin), ADSP_LIBRARY_PATH=str(htp/'dsp'),
                   GGML_HEXAGON_HOSTBUF='0', LD_LIBRARY_PATH=f"{htp}/dsp:{rpc}:{ROOT}/build/bin")
    for key in ('MM_SELECT','MM_FWHT','OPLOWER','OPFUSION','FA_SELECT'):
        env.pop('GGML_HEXAGON_'+key,None)
    if args.blocking:
        env['GGML_HEXAGON_OPPOLL']='0'
    if args.math == 'fp16':
        env['GGML_HEXAGON_MM_SELECT']='2'
    if args.math == 'hvx':
        env['GGML_HEXAGON_MM_SELECT']='1'
    if args.math == 'nofwht':
        env['GGML_HEXAGON_MM_FWHT']='0'
    if args.no_lower:
        env['GGML_HEXAGON_OPLOWER']='0'
    if args.no_fuse:
        env['GGML_HEXAGON_OPFUSION']='0'
    opts = []
    layers = 0
    if device:
        opts += ['--device','HTP0','--no-host','--no-op-offload']
        if args.target == 'head':
            opts += ['-ot','^tidar_output[.]weight$=HTP0']
        elif args.target == 'block':
            layers = args.blocks+1
            opts += ['-ot','^(token_embd|output|tidar_output|markov_w[12])[.]weight$=CPU']
        elif args.target == 'resident':
            layers = 41
            opts += ['-ot','^(token_embd|res_scale_in|tidar_output|markov_w[12])[.](weight|bias)$=HTP0']
        elif args.target == 'custom':
            opts += ['-ot', args.pattern+'=HTP0']
    if args.sampling:
        opts += ['--backend-sampling','--samplers','temperature','--temp','0']
    if args.checkpoints_off and not (args.trace or args.strict):
        opts += ['--ctx-checkpoints','0']
    if args.trace or args.strict:
        opts += ['--ctx-checkpoints','0']
        lib = ROOT/'local/npu/lib'
        if not (lib/'libggml-base.so.1').exists():
            raise RuntimeError('Build the trace library first')
        env['LD_LIBRARY_PATH']=f"{lib}:"+env.get('LD_LIBRARY_PATH',str(ROOT/'build/bin'))
        if args.trace:
            env.update(GGML_SCHED_DEBUG='2', GGML_HEXAGON_PROFILE='1', ZAYA_TRACE=str(out/'ops.tsv'))
            opts += ['--verbose']
        if args.maps:
            env['GGML_HEXAGON_VERBOSE']='1'
        if args.routes or args.state:
            routes=ROOT/'local/npu/routes-lib'
            env['LD_LIBRARY_PATH']=str(routes)+':'+env['LD_LIBRARY_PATH']
            if args.state:
                env['ZAYA_STATE']='ar' if args.mode=='none' else 'tf'
            else:
                env['ZAYA_ROUTE_GRAPH']='12' if args.mode=='none' else '7'
            env['ZAYA_DUMP']=str(out)
        if args.capture:
            env['ZAYA_DUMP'] = str(out)
    if args.layout:
        # The model library is shadowed for this process only.
        layout = ROOT/"local/npu"/("legacy" if args.legacy else ("cca" if args.cca else "layout"))
        if args.cca_shaped:
            layout=ROOT/'local/npu/cca-shaped'
        if args.top1:
            layout=ROOT/'local/npu/top1'
        if not (layout/"libllama.so.1").is_file():
            raise FileNotFoundError(layout)
        env["LD_LIBRARY_PATH"] = str(layout)+":"+env.get("LD_LIBRARY_PATH",str(ROOT/"build/bin"))
    if args.strict:
        env['ZAYA_STRICT']='1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = 'http://127.0.0.1:'+str(port)
    n = str(CORES[args.cores][1])
    cmd = ['build/bin/llama-server','-m',MODEL,'-t',n,'-tb',n,'-c','4096','-np','1','--fit','off',
           '--no-warmup','-ub',str(args.ub),'-ngl',str(layers),'--spec-type',args.mode,
           '--spec-draft-n-max',str(args.draft_max),'--host','127.0.0.1','--port',str(port),*opts]
    if args.serve:
        cmd[cmd.index('--port')+1] = '8080'
    if args.strict:
        required = {(routes if (args.routes or args.state) else lib)/'libggml-base.so.1': b'ZAYA_STATE' if args.state else b'ZAYA_ROUTE_GRAPH' if args.routes else b'NPU-only rejected direct'}
        if args.layout:
            required[layout/'libllama.so.1'] = None
        if args.sampling:
            env['ZAYA_DEVICE_SAMPLE']='1'
            required[lib/'libllama-common.so.1'] = b'NPU-only rejected CPU token'
        links = subprocess.check_output(['ldd',cmd[0]],env=env,text=True)
        for path, marker in required.items():
            if f'=> {path} (' not in links or (marker and marker not in path.read_bytes()):
                raise RuntimeError(f'NPU-only requires isolated library {path}')
    if args.serve:
        print('NPU-only experimental HTP0 graph guard active. Greedy requests only. CPU sampling aborts the server.',flush=True)
        os.execve(cmd[0],cmd,env)
    inputs = json.loads(Path('results/chat/inputs.json').read_text())
    cases=[(key,args.tokens) for key in args.cases]
    if args.raw_sequence:
        from scripts.compare import CASES
        inputs=CASES
        cases=[('sequence',args.tokens)]
    if args.raw:
        from scripts.compare import CASES, requests
        inputs=CASES
        cases=requests(True)
    with (out/'server.log').open('x') as log:
        proc = subprocess.Popen(cmd,env=env,stderr=log,stdout=log)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f'server exit {proc.returncode}')
                try:
                    with urllib.request.urlopen(url+'/health',timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError('server startup')
            if (args.trace or args.strict) and str((routes if (args.routes or args.state) else lib)/'libggml-base.so.1') not in Path(f'/proc/{proc.pid}/maps').read_text():
                raise RuntimeError('missing instrumentation')
            if args.layout and str(layout/'libllama.so.1') not in Path(f'/proc/{proc.pid}/maps').read_text():
                raise RuntimeError('missing layout build')
            if args.incremental:
                from scripts.npu.margins import incremental
                incremental(url,out)
                cases=[]
            if args.margins:
                from scripts.npu.margins import replay
                replay(url,out)
                cases=[]
            with (out/'samples.jsonl').open('x') as f:
                for rep in range(args.repeat):
                    for case,limit in cases:
                        ids = inputs[case][:args.width]
                        row = request(url,proc.pid,ids,limit)
                        row.update(case=case,rep=rep)
                        print(json.dumps(row), file=f, flush=True)
                        print(case, row['ttft_ms'], row['total_ms'], round(row['timing']['predicted_per_second'],2),flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode not in (0,-15):
        raise RuntimeError(f'abnormal exit {proc.returncode}')


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--cores',choices=CORES,default='little')
    p.add_argument('--target',choices=['cpu','head','block','custom','resident'],default='cpu')
    p.add_argument('--pattern')
    p.add_argument('--blocks',type=int,default=1,choices=range(1,41))
    p.add_argument('--mode',choices=['none','draft-tidar','draft-tidar-sf'],default='none')
    p.add_argument('--math',choices=['auto','hvx','fp16','nofwht'],default='auto')
    p.add_argument('--no-lower',action='store_true')
    p.add_argument('--no-fuse',action='store_true')
    p.add_argument('--ub' ,type=int,default=128)
    p.add_argument('--cases',nargs='+',choices=['sequence','python','json'],default=['sequence','python','json'])
    p.add_argument('--width',type=int,choices=[1,7,8,16,24])
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--capture',action='store_true')
    p.add_argument("--layout",action="store_true")
    p.add_argument('--sampling',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--legacy',action='store_true')
    p.add_argument('--queue',action='store_true')
    p.add_argument('--experts',action='store_true')
    p.add_argument('--blocking',action='store_true')
    p.add_argument('--serve',action='store_true')
    p.add_argument('--checkpoints-off',action='store_true')
    p.add_argument('--raw',action='store_true',help='run all 14 raw cases from compare.py')
    p.add_argument('--margins',action='store_true',help='diagnostic host top-5 at forced raw prefixes')
    p.add_argument('--cca',action='store_true',help='diagnostic single-step CCA variant')
    p.add_argument('--incremental',action='store_true',help='read host top-5 from actual generation steps')
    p.add_argument('--vector',action='store_true',help='prefer HVX for short Q4_K and Q6_K batches')
    p.add_argument('--vocab',action='store_true',help='prefer HVX only for the tied Q6_K output projection')
    p.add_argument('--raw-sequence',action='store_true',help='raw sequence prompt only, with optional DSP profiling')
    p.add_argument('--draft-max',type=int,choices=range(1,8),default=7)
    p.add_argument('--routes',action='store_true',help='capture the pinned raw sequence token 11 routing graph')
    p.add_argument('--state',action='store_true',help='read persistent KV and recurrent buffers after completed graphs')
    p.add_argument('--qkv',action='store_true',help='short HVX Q/K/V input projections only')
    p.add_argument('--maps',action='store_true',help='collect private mapping events with a trace')
    p.add_argument('--top1',action='store_true',help='experimental direct expert argmax')
    p.add_argument('--cca-shaped',action='store_true',help='preserve CCA add ranks in the paired graph')
    a=p.parse_args()
    if a.cca_shaped and (a.cca or a.top1 or a.legacy or not a.layout or a.serve):
        p.error('shaped CCA needs a standalone layout trial')
    if a.top1 and (a.legacy or a.cca or not a.layout or a.serve or a.routes):
        p.error('top1 requires its own experimental layout')
    if a.maps and (not a.trace or a.target=='cpu' or a.serve):
        p.error('mapping diagnostics require a traced device trial')
    if a.state and a.routes:
        p.error('select one diagnostic')
    if (a.state or a.routes) and not (a.raw_sequence and a.tokens==15 and a.target=='resident' and a.strict and
                         a.sampling and a.layout and a.math=='fp16' and a.mode!='draft-tidar-sf' and
                         a.draft_max==7 and a.repeat==1 and a.ub==128 and a.trace):
        p.error('routes requires the pinned 15-token strict device sequence probe with tracing')
    if a.draft_max!=7 and (a.mode=='none' or a.serve):
        p.error('draft size experiments require a standalone TiDAR trial')
    if a.raw_sequence and (a.width or a.incremental or a.raw or a.serve or a.margins or a.capture):
        p.error('raw sequence needs a standalone full-prompt trial')
    if sum((a.vector,a.vocab,a.qkv))>1:
        p.error('select one dispatch experiment')
    if (a.vector or a.vocab or a.qkv) and (a.target!='resident' or a.experts or a.queue or a.serve or not a.strict or a.math!='fp16'):
        p.error('vector experiments need strict resident FP16 policy and a dedicated plugin')
    if a.incremental and (a.sampling or a.raw or a.serve or a.margins or a.capture or a.width):
        p.error('incremental diagnostics require host probabilities and full prompts')
    if a.cca and (not a.layout or a.legacy or a.serve):
        p.error('--cca needs --layout and a standalone trial')
    if a.margins and (a.sampling or a.raw or a.serve or a.mode!='none'):
        p.error('margin replay needs ordinary mode and host probability diagnostics')
    if a.raw and (a.width or a.capture or a.trace or a.serve):
        p.error('raw suite requires uninstrumented full prompts')
    if a.experts and (a.target=='cpu' or a.queue):
        p.error('expert plugin requires device and excludes queue timing')
    if a.queue and (not a.trace or a.target=='cpu'):
        p.error('--queue requires device tracing')
    if a.legacy and not a.layout:
        p.error('--legacy requires --layout')
    if a.serve and (a.target!='resident' or not a.layout or a.legacy or not a.strict or
                    not a.sampling or a.math!='fp16' or a.trace or a.capture or a.cores!='little'):
        p.error('Use ./run-zaya --npu-only')
    if not a.name.replace('-','').isalnum() or a.tokens<1 or a.repeat<1 or (a.target=='custom' and not a.pattern):
        p.error('invalid trial parameters')
    if a.capture:
        a.trace=True
    if a.serve:
        os.execv(sys.executable,[sys.executable,str(GUARD),'--monitor-memory','--stop-c','75','--growth-gib','1',
             '--seconds','7200','--','taskset','-c','0-3',sys.executable,'-c',
             'from scripts.npu.run import *; trial(argparse.Namespace(**json.loads(sys.argv[1])),None)',json.dumps(vars(a))])
    refs=Path('/sys/module/fastrpc/refcnt')
    if a.target!='cpu' and int(refs.read_text())!=0:
        raise RuntimeError('FastRPC in use before trial')
    out=ROOT/'local/npu'/a.name
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    # Only the guarded child runs the model.
    cmd=[sys.executable,str(GUARD),'--monitor-memory','--stop-c','75','--growth-gib','3','--seconds','120' if (a.state or a.maps or a.cca or a.top1 or a.cca_shaped) else '1800',
         '--','taskset','-c',CORES[a.cores][0],sys.executable,'-c',
         'from scripts.npu.run import *; d=Path(sys.argv[1]); trial(argparse.Namespace(**json.loads((d/"config.json").read_text())),d)',str(out)]
    with (out/'guard.log').open('x') as log:
        result=subprocess.run(cmd,stderr=log)
    print((out/'guard.log').read_text()[-700:])
    if result.returncode and (out/'server.log').exists():
        with (out/'server.log').open() as f:
            for line in f:
                if 'NPU-only rejected' in line:
                    print(line.strip(),file=sys.stderr)
                    break
    if a.target!='cpu':
        remaining=int(refs.read_text())
        (out/'refs.json').write_text(json.dumps(dict(before=0,after=remaining,exit_code=result.returncode)))
        if remaining:
            raise RuntimeError('FastRPC reference count changed. Stop device testing.')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
