"""Compare like-for-like saved tensor shapes. No implicit flattening of strided views."""
import argparse
import csv
from pathlib import Path
import numpy as np

def read(folder, graph):
    data={}
    for line in (folder/'ops.tsv').read_text().splitlines():
        r=line.split('\t')
        if r[0]!='N' or int(r[1])!=graph or r[5]!='1':
            continue
        file=folder/f'{graph}-{r[3]}.bin'
        if not file.exists():
            continue
        typ={'f16':'<f2','f32':'<f4','i32':'<i4','i64':'<i8'}[r[8]]
        values=np.ndarray(tuple(map(int,r[9].split(','))), dtype=typ, buffer=file.read_bytes(),
                          strides=tuple(map(int,r[10].split(','))))
        # Fixed eight-token prefix and one incremental step. Ignore unwritten slots.
        if r[6]=='SET_ROWS' and r[7].startswith('cache_'):
            values=values[:,:{2:8,3:9}[graph]]
        key=tuple(r[6:10])
        ordinal=0
        while (key,ordinal) in data:
            ordinal+=1
        data[key,ordinal]=(r,values.astype('float64').flatten())
    return data

def compare(a,b,graph):
    x,y=read(a,graph),read(b,graph)
    if not x or x.keys()!=y.keys():
        raise ValueError('capture sets differ or empty')
    for idx,(r,u) in x.items():
        s,v=y[idx]
        if r[6:10]!=s[6:10]:
            raise ValueError((r,s))
        delta=np.abs(u-v)
        norm=np.linalg.norm(u)
        rel=np.linalg.norm(delta)/max(norm,1e-20)
        yield [graph,int(s[3]),r[6],r[7],s[4],r[8],r[9],r[10],s[10],r[11],s[11],len(u),
               int(np.count_nonzero(~np.isfinite(v))),float(delta.max()),float(rel),
               int(u.argmax()),int(v.argmax())]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cpu',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with args.out.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('graph,index,op,name,device,type,shape,cpu_stride,other_stride,cpu_offset_mod128,other_offset_mod128,elements,nonfinite,max_abs,rel_l2,cpu_max_index,other_max_index'.split(','))
        for g in (2,3):
            rows=list(compare(args.cpu,args.candidate,g))
            w.writerows(rows)
            for r in rows:
                if r[13] and (r[14]>.05 or r[12] or r[3] in ('l_out-38','norm-39','result_output') or r[2]=='MUL_MAT'):
                    print(g,r[1],r[2],r[3],r[12],round(r[13],5),round(r[14],4))
