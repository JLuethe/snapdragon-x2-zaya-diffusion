"""Exercise the public guarded launcher, then stop only its own process."""
import argparse
import json
import http.client
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from run import ROOT, request

os.chdir(ROOT)
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',choices=['none','draft-tidar','draft-tidar-sf'])
p.add_argument('--reject-sampling',action='store_true',help='ask for pre-sampling logits and expect refusal')
args=p.parse_args()
mode=args.mode
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind(('127.0.0.1',8080))
url='http://127.0.0.1:8080'
ids=json.loads(Path('results/chat/inputs.json').read_text())['sequence'][:8]
expected=json.loads(Path('results/npu/profiles.json').read_text())['queue-none']['tokens']
refs=Path('/sys/module/fastrpc/refcnt')
if int(refs.read_text()):
    raise RuntimeError('FastRPC in use')
proc=subprocess.Popen(['./run-zaya','--npu-only',mode])
try:
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError('guard or server exited')
        children=Path(f'/proc/{proc.pid}/task/{proc.pid}/children').read_text().split()
        if len(children)==1:
            pid=int(children[0])
            try:
                if Path(f'/proc/{pid}/exe').resolve()==(ROOT/'build/bin/llama-server').resolve():
                    with urllib.request.urlopen(url+'/health',timeout=1):
                        break
            except OSError:
                pass
        time.sleep(.2)
    else:
        raise TimeoutError('server startup')
    if args.reject_sampling:
        payload=dict(prompt=ids,n_predict=1,n_probs=3,post_sampling_probs=False,temperature=0)
        req=urllib.request.Request(url+'/completion',json.dumps(payload).encode(),{'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=30) as response:
                response.read()
        except (http.client.RemoteDisconnected, ConnectionResetError):
            pass
        else:
            raise RuntimeError('unexpected response to host probability request')
        if proc.wait(timeout=20)!=78:
            raise RuntimeError('expected sampler refusal with status 78')
        print('Host sampler refused')
    else:
        result=request(url,pid,ids,len(expected))
        if result['tokens']!=expected:
            raise ValueError(result['tokens'])
        print(mode,'matched',len(expected),'tokens')
        if proc.poll() is None:
            os.kill(pid,15)
            if proc.wait(timeout=20) != 0:
                raise RuntimeError("server shutdown")
finally:
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=30)
if int(refs.read_text()):
    raise RuntimeError('FastRPC reference count changed')
