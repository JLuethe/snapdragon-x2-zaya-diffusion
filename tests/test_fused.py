import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.npu import fused_report as report


class FusedTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)

    def event(self,role='q',cycles=5):
        size=report.ROLES[role]
        dtype,stride=('q6_K','210:1680') if role=='v' else ('q4_K','144:1152')
        return (f'HTP0 profile-op MUL_MAT|blk.0.attn_{role}.weight x x -> y|'
                f'2048:{size} x 2048:1 -> {size}:1|{dtype} x f32 -> f32|'
                f'{stride} x 4:8192 -> 4:{size*4}|{report.LABEL}|usec 1 cycles {cycles}\n')

    def graph(self):
        return ''.join(f'N\t2\t0\t0\tHTP0\t1\tMUL_MAT\ty\tf32\t{s},1,1,1\t4,{s*4},0,0\t0\tblk.{i}.attn_{r}.weight\tx\n'
                       for i in range(40) for r,s in report.ROLES.items())

    def test_graph(self):
        path=self.path/'ops.tsv'
        path.write_text(self.graph())
        for layers in (1,4,10,20,40):
            self.assertEqual(len(report.schedule(self.path,layers,'none')),3*layers)
        for bad in (self.graph().replace('HTP0','CPU',1),self.graph().split('\n',1)[1],
                    self.graph().replace('4,4096','4,2048',1)):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                report.schedule(self.path,1,'none')

    def test_invalid_event(self):
        for bad in (self.event(cycles=0),self.event().replace('4:8192','4:4096'),
                    self.event().replace('1024:1','1024:2')):
            (self.path/'run.log').write_text(bad)
            with self.assertRaises(ValueError):
                report.calls(self.path)

    def test_projection_coverage(self):
        (self.path/'ops.tsv').write_text(self.graph())
        cfg=dict(fused_probe=True,fused_layers=1,mode='none',small_buffers=False)
        (self.path/'config.json').write_text(json.dumps(cfg))
        run=[dict(case=k,limit=n,prompt=[1],tokens=[2]*n,stop='limit',timing=dict(cache_n=0))
             for k,n in report.CASES]
        log=self.path/'server.log'
        events='server_run_i: model loaded\n'+''.join(self.event(r) for r in 'qkv')
        with patch.object(report,'BASE',self.path),patch.object(report,'check',return_value=run),patch.object(report,'rows',return_value=run):
            log.write_text(events)
            self.assertEqual(report.probe('.')['profiled_calls'],3)
            for bad in (events+self.event(),events.replace(self.event('v'),'')):
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    report.probe('.')

            cfg.update(fused_roles='qk',fused_probe=False,raw_sequence=True)
            (self.path/'config.json').write_text(json.dumps(cfg))
            run[:]=run[:1]
            log.write_text(events.replace(self.event('v'),''))
            self.assertEqual(report.probe('.')['profiled_calls'],2)
            log.write_text(events)
            with self.assertRaises(ValueError):
                report.probe('.')

    def test_prefix(self):
        ref=dict(prompt=[1],limit=5,stop='eos',tokens=[2,3,4],timing=dict(cache_n=0))
        probe=dict(ref,limit=2,tokens=[2,3],stop='limit')
        self.assertEqual(report.mismatch(probe,ref),0)
        self.assertEqual(report.mismatch(dict(probe,stop='eos'),ref),'stop')
        self.assertEqual(report.mismatch(dict(probe,tokens=[2,4]),ref),2)
        with self.assertRaises(ValueError):
            report.mismatch(dict(probe,timing=dict(cache_n=1)),ref)
        with self.assertRaises(ValueError):
            report.regression([ref],[ref])

    def test_full_suite_identity(self):
        run=[dict(case=k,limit=n,prompt=1,tokens=[2]*n,stop='limit',timing=dict(cache_n=0))
             for k,n in report.requests(True)]
        self.assertEqual(report.regression(run,run)['matches'],14)
        duplicate=[run[0]]*14
        with self.assertRaises(ValueError):
            report.regression(duplicate,duplicate)
        with self.assertRaises(ValueError):
            report.regression(run,[dict(run[0],timing=dict(cache_n=1)),*run[1:]])

    def test_equal_score_can_hide_regression(self):
        before={'json-32':4,'repeat-48':6}
        after={'sequence-15':11,'repeat-48':3}
        changes=report.transitions(before,after)
        self.assertEqual(changes,dict(recovered=['json-32'],regressed=['sequence-15'],
                                     unresolved=['repeat-48'],earlier=['repeat-48']))

    def test_known_failures(self):
        self.assertEqual([len(report.historical(m)) for m in report.MODES],[3,8,8])
        for mode in report.MODES[1:]:
            self.assertEqual({k for k in report.historical(mode) if k.startswith('sequence-')},
                             {f'sequence-{n}' for n in (15,16,17,32,128)})

    def test_control_requires_matching_mode_and_packing(self):
        base=dict(mode='none',small_buffers=True,profiled_calls=None,layers=0,first_delta={'json-32':4})
        candidate=dict(base,layers=1,first_delta={})
        for wrong in (dict(base,small_buffers=False),dict(base,mode='draft-tidar'),
                      dict(base,profiled_calls=0)):
            with self.assertRaises(ValueError):
                report.compare_controls([wrong,candidate])
        report.compare_controls([candidate,base])
        self.assertEqual(candidate['vs_control']['recovered'],['json-32'])

    def test_draft_evidence(self):
        trial=[dict(timing={}),dict(timing=dict(draft_n=7,draft_n_accepted=2))]
        self.assertEqual(report.drafts(trial,'draft-tidar'),dict(proposed=7,accepted=2))
        with self.assertRaises(ValueError):
            report.drafts(trial[:1],'draft-tidar-sf')
        with self.assertRaises(ValueError):
            report.drafts(trial,'none')
        trial[1]['timing']['draft_n_accepted']=8
        with self.assertRaises(ValueError):
            report.drafts(trial,'draft-tidar')
