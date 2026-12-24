"""Teacher-force the shared history at the five observed disagreement boundaries."""
import json
from pathlib import Path
from urllib.request import Request, urlopen
from scripts.compare import CASES

POSITIONS={'sequence':11,'json':4,'prose':1,'repeat':6,'long':5}


def replay(url,out):
    def post(endpoint,body):
        req=Request(url+endpoint,json.dumps(body).encode(),{'Content-Type':'application/json'})
        with urlopen(req,timeout=180) as response:
            return json.load(response)

    refs={}
    for line in Path('local/npu/raw-cpu/samples.jsonl').read_text().splitlines():
        row=json.loads(line)
        refs.setdefault(row['case'],row)
    with (out/'margins.jsonl').open('x') as f:
        for key,n in POSITIONS.items():
            ref=refs[key]
            ids=post('/tokenize',dict(content=CASES[key],add_special=True))['tokens']
            if len(ids)!=ref['prompt'] or len(ref['tokens'])<n:
                raise ValueError('wrong reference shape')
            prompt=ids+ref['tokens'][:n-1]
            res=post('/completion',dict(prompt=prompt,n_predict=1,temperature=0,seed=17,
                       repeat_penalty=1.0,cache_prompt=False,return_tokens=True,
                       n_probs=5,post_sampling_probs=False,stream=False))
            if res['timings']['prompt_n']!=len(prompt) or res['timings'].get('cache_n') or res['truncated']:
                raise ValueError('invalid prefix replay')
            top=res['completion_probabilities'][0]['top_logprobs']
            record=dict(case=key,position=n,width=len(prompt),reference=ref['tokens'][n-1],
                        selected=res['tokens'][0],gap=top[0]['logprob']-top[1]['logprob'],
                        top=[[p['id'],p['logprob']] for p in top])
            print(json.dumps(record),file=f,flush=True)
            print(key,n,record['selected'],round(record['gap'],5),flush=True)
