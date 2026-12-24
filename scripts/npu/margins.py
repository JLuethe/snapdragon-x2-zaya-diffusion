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


def incremental(url, out):
    """Read the sampled row from the actual decode or verification step."""
    positions = {'sequence': 11, 'json': 4, 'prose': 1, 'repeat': 6, 'long': 2}
    with (out/'incremental.jsonl').open('x') as f:
        for key, n in positions.items():
            limit = 32 if key in ('sequence', 'json') else 48
            body = dict(prompt=CASES[key], n_predict=limit, temperature=0, seed=17,
                        repeat_penalty=1.0, cache_prompt=False, return_tokens=True,
                        n_probs=5, post_sampling_probs=False, stream=False)
            req = Request(url+'/completion', json.dumps(body).encode(), {'Content-Type':'application/json'})
            with urlopen(req, timeout=180) as response:
                res=json.load(response)
            if res['timings'].get('cache_n') or res['truncated']:
                raise ValueError('invalid incremental request')
            scores=res['completion_probabilities'][n-1]
            top=scores['top_logprobs']
            if res['tokens'][n-1]!=scores['id'] or scores['id']!=top[0]['id']:
                raise ValueError('probability and output rows disagree')
            row=dict(case=key,position=n,prompt=res['timings']['prompt_n'],tokens=res['tokens'],
                     stop=res['stop_type'],drafted=res['timings'].get('draft_n',0),
                     top=[[p['id'],p['logprob']] for p in top])
            print(json.dumps(row),file=f,flush=True)
            print(key,n,scores['id'],round(top[0]['logprob']-top[1]['logprob'],5),flush=True)
