"""Greedy multi-turn terminal chat with the local guarded ZAYA server."""
import json
import urllib.error
import urllib.request


def answer(url,messages):
    body=dict(messages=messages,temperature=0,seed=17,repeat_penalty=1.0,
              samplers=['temperature'],max_tokens=512,stream=True,cache_prompt=False,
              chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request(url+'/v1/chat/completions',json.dumps(body).encode(),
                               {'Content-Type':'application/json'})
    local=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    parts=[]
    finish=None
    with local.open(req,timeout=180) as stream:
        for line in stream:
            if not line.startswith(b'data:'):
                continue
            data=line[5:].strip()
            if data==b'[DONE]':
                break
            event=json.loads(data)
            if 'error' in event:
                raise RuntimeError('Server rejected chat generation')
            if not event.get('choices'):
                continue
            choice=event['choices'][0]
            text=choice.get('delta',{}).get('content') or ''
            text=''.join(c for c in text if c.isprintable() or c in '\n\t')
            if text:
                print(text,end='',flush=True)
                parts.append(text)
            finish=choice.get('finish_reason') or finish
    print()
    if not finish or not parts:
        raise RuntimeError('No complete chat response. Stop and inspect the server state.')
    if finish=='length':
        print('[Reply reached the 512-token limit.]')
    return ''.join(parts)


def chat(url):
    history=[]
    print('ZAYA · four-layer HVX · two-forward TiDAR\n/new clears history · /quit exits')
    while True:
        try:
            prompt=input('\nYou > ').strip()
        except EOFError:
            break
        if not prompt:
            continue
        if prompt in ('/exit','/quit'):
            break
        if prompt=='/new':
            history.clear()
            print('History cleared.')
            continue
        turn=history+[dict(role='user',content=prompt)]
        print('ZAYA > ',end='',flush=True)
        try:
            text=answer(url,turn)
        except urllib.error.HTTPError as error:
            if error.code not in (400,413):
                raise
            print('Request rejected. Use /new or try a shorter message.')
            continue
        history=turn+[dict(role='assistant',content=text)]
