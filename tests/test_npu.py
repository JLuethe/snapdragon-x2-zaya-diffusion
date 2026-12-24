"""Offline regression checks. No device, user logs or external SDK required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.npu.evidence import LAYERS, MODES, trace

BASE=Path(__file__).resolve().parents[1]/'results/npu'


def table(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


class NpuEvidence(unittest.TestCase):
    def test_setup_detection(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            for width,expected in ((2,0),(8,1)):
                (path/'ops.tsv').write_text(
                    f'N\t1\t0\t0\tCPU\t1\tGET_ROWS\tembd\tf32\t2048,{width},1,1\n'
                    'N\t2\t0\t0\tHTP0\t1\tMUL_MAT\tresult\n'
                    'S\t2\t0\tHTP0\t40\t1\t2\t3\n')
                counts,_=trace(path)
                self.assertEqual(counts['CPU'],expected)
                self.assertEqual(counts['HTP0'],1)
                self.assertEqual(counts['logical_bytes'],40)

    def test_profiles(self):
        data=json.loads((BASE/'profiles.json').read_text())
        layers=table('layers.csv')
        for key in ['queue-'+m for m in MODES]+['expert-probe']:
            d=data[key]
            self.assertEqual(d['scheduler'].get('CPU',0),0)
            self.assertEqual(d['device']['backend_samples'],9)
            self.assertEqual(d['tokens'],[108,11634,5484,236764,32858,532,15943,236764,1441])
            observed=[r for r in layers if r['trial']==key]
            self.assertEqual({int(r['layer']) for r in observed},set(range(40)))
            for row in observed:
                self.assertTrue(all(int(row[k])>0 for k in LAYERS))
            if key!='expert-probe':
                self.assertEqual(d['device']['write'],d['device']['read'])
            if key!='queue-none':
                for op in ('CUMSUM','tidar_output_MUL_MAT','markov_w1_GET_ROWS','markov_w2_GET_ROWS'):
                    self.assertGreater(d['device'][op],0)
        for n in (4,10,20,40):
            d=data[f'scale-{n}']
            self.assertEqual(d['device']['complete_weight_sets'],n)
            self.assertEqual(d['tokens'],[108,11634])
        self.assertEqual(data['scale-40']['scheduler']['CPU'],4)
        self.assertEqual(data['res-draft-tidar']['scheduler']['CPU'],1280)

    def test_accuracy_controls(self):
        for r in json.loads((BASE/'widths.json').read_text()).values():
            self.assertEqual(r['cpu'],r['block'])
        for policy in ('auto','fp16'):
            records=table(policy+'.csv')
            self.assertEqual(len(records),202)
            self.assertTrue(all(int(r['nonfinite'])==0 for r in records))
            v=next(r for r in records if r['graph']=='2' and r['name']=='cca_v_raw-39')
            if policy=='fp16':
                self.assertLess(float(v['rel_l2']),.005)
            else:
                self.assertGreater(float(v['rel_l2']),.3)

    def test_short_reference(self):
        samples=json.loads((BASE/'samples.json').read_text())
        ref={r['case']:r['tokens'] for r in samples['cpu4']}
        for record in table('benchmarks.csv'):
            trial=samples[record['trial']]
            self.assertEqual(len(trial),int(record['requests']))
            self.assertEqual(sum(r['tokens']==ref[r['case']] for r in trial),int(record['matches']))
            self.assertTrue(all(r['timing']['cache_n']==0 for r in trial))


    def test_raw_gate(self):
        records=table('raw.csv')
        self.assertEqual(len(records),84)
        for prefix,expected in [('standard',[11,6,6]),('raw',[10,5,5])]:
            for mode,count in zip(MODES,expected):
                rs=[r for r in records if r['trial']==prefix+'-'+mode]
                self.assertEqual(len(rs),14)
                self.assertEqual(sum(r['first_delta_cpu']=='0' for r in rs),count)
                if mode!='none':
                    self.assertEqual(sum(r['first_delta_ordinary']=='0' for r in rs),6)
                    self.assertEqual(sum(r['case']=='sequence' and r['first_delta_ordinary']=='11' for r in rs),5)

    def test_prefix_measurements(self):
        data=json.loads((BASE/'margins.json').read_text())
        self.assertEqual(len(data),4)
        for rows in data.values():
            self.assertEqual(len(rows),5)
            for row in rows:
                self.assertEqual(row['selected'],row['top'][0][0])
                self.assertAlmostEqual(row['gap'],row['top'][0][1]-row['top'][1][1])
                self.assertGreaterEqual(row['gap'],0)
        self.assertEqual(data['prefix-cpu'][0]['selected'],3729)
        self.assertEqual(data['prefix-standard'][0]['selected'],236743)

    def test_single_attempt_plugin_generation(self):
        import subprocess
        import sys
        script=BASE.parents[1]/'scripts/npu/plugin.py'
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            source=root/'local/llama/ggml/src/ggml-hexagon/ggml-hexagon.cpp'
            source.parent.mkdir(parents=True)
            out=root/'local/npu/lib'
            out.mkdir(parents=True)
            source.write_text('''        int err = fastrpc_mmap(first);
        if (err != 0) {
            // retrying in 100ms
            err = fastrpc_mmap(second);
        }
        if (err != 0) {
            log("buffer mapping failed :");
            throw error;
        }
        err = dspqueue_write(first);
        err = dspqueue_write(second);
        err = dspqueue_read(response);
''')
            subprocess.run([sys.executable,str(script)],cwd=root,check=True)
            for file in ('standard.cpp','queue.cpp'):
                code=(out/file).read_text()
                self.assertEqual(code.count('fastrpc_mmap('),1)
                self.assertIn('fastrpc_mmap(first)',code)
                self.assertIn('throw error',code)
                self.assertIn('ZAYA single-attempt buffer mapping failed',code)
                self.assertNotIn('retrying',code)

    def test_access_before_device_init(self):
        from unittest.mock import patch
        from scripts.npu.run import check_device_access
        for missing in ('/dev/fastrpc-cdsp', '/dev/dri/renderD128'):
            with patch('scripts.npu.run.os.access', side_effect=lambda path, mode: path != missing):
                with self.assertRaisesRegex(PermissionError, missing):
                    check_device_access()
        with patch('scripts.npu.run.os.access', return_value=True):
            check_device_access()

    def test_postboot_evidence(self):
        probes=json.loads((BASE/'postboot.json').read_text())
        reference=json.loads((BASE/'profiles.json').read_text())['queue-none']['tokens']
        self.assertEqual(len(probes),5)
        for trial in probes.values():
            self.assertEqual(trial['tokens'],reference)
            self.assertEqual(trial['cpu_nodes'],0)
            self.assertEqual(trial['timed_blocks'],40)
            self.assertEqual(trial['backend_samples'],9)
        self.assertEqual(probes['postboot-experts-draft-tidar-sf']['expert_hvx_calls'],480)
        self.assertEqual(probes['postboot-queue-draft-tidar-sf']['queue_pairs'],22)

    def test_incremental_controls(self):
        report=json.loads((BASE/'incremental.json').read_text())
        for label, cases in report.items():
            self.assertEqual(set(cases), {'sequence','prose','repeat','long','json'})
            for key, row in cases.items():
                self.assertEqual(len(row['top']),5)
                self.assertAlmostEqual(row['gap'],row['top'][0][1]-row['top'][1][1])
                if label.startswith('step-'):
                    self.assertTrue(row['matches_control'])
                    self.assertTrue(row['shared_history'])
                if 'draft-tidar' in label:
                    self.assertGreater(row['drafted'],0)
        self.assertEqual(report['step-none']['sequence']['top'][0][0],3729)
        self.assertEqual(report['step-draft-tidar']['sequence']['top'][0][0],236743)
        self.assertFalse(report['vector-none']['long']['shared_history'])

    def test_output_projection_control(self):
        report=json.loads((BASE/'vocab-dispatch.json').read_text())
        a,b=report['seq-standard'],report['seq-vocab']
        self.assertEqual(a['tokens'],b['tokens'])
        for probe in (a,b):
            self.assertEqual(probe['blocks'],40)
            self.assertEqual(probe['cpu_nodes'],0)
            self.assertEqual(probe['samples'],15)
        self.assertTrue(any(h['kernel'].startswith('hmx') for h in a['heads']))
        self.assertTrue(all(h['kernel'].startswith('hvx') for h in b['heads']))
        for mode in ('draft-tidar','draft-tidar-sf'):
            small=report['three-'+mode]
            self.assertEqual(small['draft_max'],3)
            self.assertEqual(small['mode'],mode)
            self.assertEqual(small['tokens'],a['tokens'])
            self.assertEqual(small['cpu_nodes'],0)

    def test_accepted_prefix_routing(self):
        records=table('routes.csv')
        self.assertEqual([int(r['layer']) for r in records], list(range(40)))
        for row in records:
            self.assertEqual(row['ordinary_expert'], row['verify_expert'])
            self.assertIn(int(row['ordinary_expert']),range(16))
            self.assertEqual((row['ordinary_skip'],row['verify_skip']),('0','0'))

    def test_persistent_state(self):
        for filename in ('states.csv','states-qkv.csv'):
            data=table(filename)
            self.assertEqual(len(data),480)
            self.assertEqual(len({(r['positions'],r['layer'],r['buffer']) for r in data}),480)
            for r in data:
                self.assertEqual(int(r['differing_elements'])==0,r['positions']=='29')
                if r['buffer'] in ('r','s'):
                    self.assertEqual(int(r['rollback']),{'29':0,'35':2,'39':4}[r['positions']])

    def test_mapped_buffers(self):
        data=json.loads((BASE/'mapping.json').read_text())
        self.assertEqual((data['maps'],data['unmaps']),(11,10))
        self.assertIn(1042284544,data['sizes_bytes'])
        self.assertEqual(data['unmatched_pinned_bytes'],8347648)
        self.assertFalse(any(data['refs'].values()))
