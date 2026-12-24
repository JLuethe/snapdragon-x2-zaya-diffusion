"""Compare accepted-row routing at raw sequence token 11. Private dumps stay local."""
import re
import struct
from evidence import BASE, OUT, rows, write


def capture(name, graph, row, width):
    path=BASE/name
    trial,=rows(name)
    mode='draft-tidar' if name=='routing-draft-tidar' else 'none'
    control=next(r for r in rows('standard-'+mode) if r['case']=='sequence' and r['limit']==15)
    if trial['tokens']!=control['tokens'] or trial['stop']!=control['stop']:
        raise ValueError('capture changed tokens or stop reason')
    if name=='routing-draft-tidar':
        accepts=re.findall(r'accepted (\d+)/7 draft tokens, new n_tokens = (\d+)',(path/'server.log').read_text())
        if accepts[:2]!=[('5','35'),('3','39')]:
            raise ValueError('verification alignment changed')
    data={'STEP':[], 'ARGSORT':[]}
    for line in (path/'ops.tsv').read_text().splitlines():
        r=line.split('\t')
        if r[0]!='N' or int(r[1])!=graph:
            continue
        if r[7]=='result_output' and width==8:
            # The eight-row tensor exceeds the diagnostic cap by 96 bytes.
            continue
        file=path/f'{graph}-{r[3]}.bin'
        if not file.exists():
            continue
        n,w,_,_=map(int,r[9].split(','))
        stride,offset,_,_=map(int,r[10].split(','))
        if w!=width or r[4]!='HTP0' or stride!=4:
            raise ValueError((r[7],r[9]))
        fmt={'i32':'i','f32':'f'}[r[8]]
        with file.open('rb') as f:
            f.seek(row*offset)
            values=struct.unpack('<'+str(n)+fmt,f.read(n*4))
        if r[7]=='result_output':
            if max(range(n),key=values.__getitem__)!=trial['tokens'][10]:
                raise ValueError('wrong prediction row')
            data['logits']=values[3729]-values[236743]
        else:
            data[r[6]].append(values)
    if any(len(data[k])!=40 for k in ('ARGSORT','STEP')):
        raise ValueError('missing layer outputs')
    if width==1 and 'logits' not in data:
        raise ValueError('missing ordinary logit check')
    for permutation,skip in zip(data['ARGSORT'],data['STEP']):
        if sorted(permutation)!=list(range(16)) or skip not in [(0.0,), (1.0,)]:
            raise ValueError('invalid expert ranking or skip value')
    print(name,trial['tokens'][10])
    return data


def main():
    a=capture('routing-none',12,0,1)
    b=capture('routing-draft-tidar',7,3,8)
    if rows('routing-none')[0]['tokens'][:10]!=rows('routing-draft-tidar')[0]['tokens'][:10]:
        raise ValueError('different prefix')
    records=[]
    for i in range(40):
        ids=[d['ARGSORT'][i][0] for d in (a,b)]
        skips=[int(d['STEP'][i][0]) for d in (a,b)]
        records.append([i,*ids,*skips])
        if ids[0]!=ids[1] or skips[0]!=skips[1] or i in (0,39):
            print(*records[-1])
    write('routes.csv','layer ordinary_expert verify_expert ordinary_skip verify_skip'.split(),records)


if __name__=='__main__':
    main()
