"""Reduce completed post-boot runs without opening a device."""
import json
import re
from evidence import BASE, MODES, OUT, profile, rows, trace

def main():
    baseline=json.loads((OUT/'profiles.json').read_text())['queue-none']['tokens']
    report={}
    for variant,mode in [('standard',m) for m in MODES]+[('queue',MODES[-1]),('experts',MODES[-1])]:
        name='postboot-'+('' if variant=='standard' else variant+'-')+mode
        path=BASE/name
        cfg=json.loads((path/'config.json').read_text())
        guard=(path/'guard.log').read_text()
        if ('Stopped' in guard or 'Traceback' in guard or cfg['mode']!=mode or
            cfg['queue']!=(variant=='queue') or cfg['experts']!=(variant=='experts') or
            not all(cfg[k] for k in ('strict','sampling','trace','layout'))):
            raise ValueError(name)
        counts,ops=trace(path)
        device,kernels,blocks=profile(path)
        sample,=rows(name)
        if (sample['tokens']!=baseline or sample['prompt']!=8 or
            any(role not in ('HTP0','metadata_or_inactive') for _,role in ops) or
            device['complete_weight_sets']!=40 or device['backend_samples']!=9 or
            not device['ARGMAX'] or (mode!='none' and not all(device[k] for k in
            ('tidar_output_MUL_MAT','markov_w1_GET_ROWS','markov_w2_GET_ROWS','CUMSUM')))):
            raise ValueError(name)
        entry=dict(tokens=sample['tokens'],cpu_nodes=counts['CPU'],htp_nodes=counts['HTP0'],
                   sampled_peak_c=float(re.search(r'Sampled peak ([0-9.]+)',guard)[1]),
                   timed_blocks=device['complete_weight_sets'],backend_samples=device['backend_samples'],
                   dsp_batches=device['batches'],argmax_events=device['ARGMAX'],
                   expert_hvx_calls=sum(v['calls'] for (op,k,_),v in kernels.items()
                                        if op=='MUL_MAT_ID' and k.startswith('hvx')))
        if variant=='queue':
            if not device['write'] or device['write']!=device['read']:
                raise ValueError('queue count mismatch')
            entry['queue_pairs']=device['read']
        report[name]=entry
        print(name,entry['htp_nodes'],entry['expert_hvx_calls'],entry.get('queue_pairs'))
    (OUT/'postboot.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
