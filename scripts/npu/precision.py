"""Reduce short precision controls to first disagreements without generated text."""
from scripts.npu.evidence import BASE,rows,write,profile
from scripts.npu.short_report import check,compare


def report():
    cpu=rows('raw-cpu')
    if len(cpu)!=14:
        raise ValueError('CPU fixture incomplete')
    variants=[rows('standard-none'),check('protect-ar'),check('native-ar')]
    for group in variants:
        compare(cpu,group)
    records=[]
    for ref,*others in zip(cpu,*variants,strict=True):
        offsets=[]
        for row in others:
            left,right=ref['tokens'],row['tokens']
            first=next((i for i,(x,y) in enumerate(zip(left,right),1) if x!=y),None)
            if first is None:
                first=min(len(left),len(right))+1 if left!=right else 0 if row['stop']==ref['stop'] else 'stop'
            offsets.append(first)
        records.append([ref['case'],ref['limit'],*offsets])
    write('precision.csv','case limit standard keep_embedding no_lower'.split(),records)
    result=check('hvx-attn-tf')
    c,k,_=profile(BASE/'hvx-attn-tf')
    print('HVX attention',c['FLASH_ATTN_EXT'],[(kernel,v['calls']) for (op,kernel,_),v in k.items()
          if op=='FLASH_ATTN_EXT'],'changed',compare(result,check('timeline-draft-tidar')))


if __name__=='__main__':
    report()
