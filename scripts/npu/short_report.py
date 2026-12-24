"""Publish aggregate evidence only. Input logs stay private."""
import json
import re
from collections import Counter
from pathlib import Path
from scripts.npu.evidence import BASE, OUT, rows, trace


def fixture(log):
    if not re.search(r'^matched 8 boundaries, 134 nodes, 2701696 bytes$', log, re.M):
        raise ValueError('missing fixture result')
    counts = Counter(re.findall(r'HTP0 profile-op ([^|\n]+)\|.*?cycles [1-9]', log))
    expected = dict(ARGMAX=64, CONCAT=48, CPY=96, CUMSUM=16, GET_ROWS=128,
                    MUL_MAT=8, OPBATCH=8, SCALE=16, SQR=16, STEP=16, SUB=16,
                    SUM_ROWS=16, TOP_K=8)
    expected['MUL_MAT+ADD'] = 56
    if counts != expected:
        raise ValueError(f'unexpected HTP0 coverage {counts}')
    return dict(nodes=134, buffer_bytes=2701696, boundaries=8, timed_events=dict(counts))


def compare(a, b):
    if [(r['case'], r['limit'], r['prompt']) for r in a] != [
            (r['case'], r['limit'], r['prompt']) for r in b] or not a:
        raise ValueError('unmatched requests')
    return [r['case'] for r, s in zip(a, b)
            if (r['tokens'], r['stop']) != (s['tokens'], s['stop'])]


def check(name):
    path = BASE/name
    if json.loads((path/'refs.json').read_text()) != dict(before=0, after=0, exit_code=0):
        raise ValueError(name)
    return rows(name)


def events(name):
    path = BASE/name
    counts, _ = trace(path, 29)
    if not counts['HTP0'] or counts.keys() - {'HTP0','metadata_or_inactive','splits',
                                            'logical_bytes','prepare_us','submit_us','sync_us'}:
        raise ValueError('unexpected placement')
    ops = Counter()
    ready = False
    with (path/'server.log').open() as f:
        for line in f:
            if 'server_run_i: model loaded' in line:
                ready = True
            if not ready or 'HTP0 profile-op ' not in line:
                continue
            op, io, dims, types, _, label, timing = line.split('HTP0 profile-op ')[1].split('|',6)
            if not re.search(r'cycles [1-9]', timing):
                continue
            if op == 'ARGMAX' and dims.startswith('16:'):
                ops['expert_argmax'] += 1
            if op == 'MUL_MAT' and 'cca_conv_grp.weight' in io and dims.startswith('128:128:20:'):
                ops['paired_cca '+types] += 1
            if op.startswith('MUL_MAT'):
                ops[' '.join((op,label.split()[0],types.split()[0]))] += 1
    if not ops:
        raise ValueError('missing DSP evidence')
    return dict(ops)


def report(log):
    suite = check('cca-shaped-suite')
    if len(suite) != 14:
        raise ValueError('incomplete raw suite')
    ar = [r for r in suite if r['case']=='sequence' and r['limit']==15]
    results = dict(suite_size=len(suite), vs_cpu=compare(suite,rows('raw-cpu')),
                   vs_standard=compare(suite,rows('standard-none')), fixture=fixture(log))
    top = check("top1-suite")
    results["top1_suite"] = dict(size=len(top), vs_cpu=compare(top,rows("raw-cpu")),
                                 vs_standard=compare(top,rows("standard-draft-tidar")))
    for name in ('top1-check','cca-raw-check','cca-shaped-check'):
        ref = rows('seq-standard') if name=='top1-check' else ar
        results[name] = dict(differences_vs_control=compare(check(name),ref), events=events(name))
    return results


if __name__ == '__main__':
    import sys
    result = report(Path(sys.argv[1]).read_text())
    (OUT/'short-checks.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
