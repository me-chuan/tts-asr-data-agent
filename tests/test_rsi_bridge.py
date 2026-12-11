"""Tests for the RSI eval/train subprocess adapters and Tier 1 orchestration."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tts_asr_agent import (
    BackendInfraError, BatchExportBundle, CellDeliverySummary, DeliveryReport,
    DeterministicRuleScheduler, DiagnosticSliceSummary, DiagnosticSnapshot, ExperimentLedger,
    GlobalSplitRegistry, Qwen3ASRExporter, SQLiteCommitLedger,
    ExperimentOrchestrator, OpenASREvalReport, OpenASREvalRunner, Qwen3TrainRunner,
    SplitLeakageError, TrainRunResult, assert_eval_manifest_allowed, score_openasr_predictions,
)

PYTHON='/usr/bin/python3'
DECODER='''import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('checkpoint','manifest','output-jsonl'): p.add_argument('--'+k,required=True)
a=p.parse_args()
assert a.checkpoint==os.environ['EVAL_CHECKPOINT'] and a.manifest==os.environ['EVAL_MANIFEST']
with open(a.output_jsonl,'w') as f:
 for line in Path(a.manifest).read_text().splitlines():
  r=json.loads(line); r['hypothesis']='wrong' if a.checkpoint=='base' and r['domain']=='finance' else r['text']; print(json.dumps(r), file=f)
'''
TRAINER='''import json,sys
from pathlib import Path
base,manifest,out,rid=sys.argv[1:]
assert Path(base).exists() and Path(manifest).exists()
p=Path(out); (p/'weights').mkdir(parents=True)
(p/'TRAINING_COMPLETE.json').write_text(json.dumps({'checkpoint_path':'weights','gpu_hours':2.5}))
'''

class RSIBridgeTests(unittest.TestCase):
 def setUp(self):
  t=TemporaryDirectory(); self.addCleanup(t.cleanup); self.d=Path(t.name)
  self.manifest=self.d/'exp10_dev.jsonl'
  self.manifest.write_text(''.join(json.dumps({'id':i,'domain':d,'text':'hello'})+'\n' for i,d in enumerate(['finance','finance','general'])))
  self.base=self.d/'base'; self.base.mkdir()
  self.trainjson=self.d/'train.jsonl'; self.trainjson.write_text('{"id":1}\n')
  self.receipt=self.trainjson.with_suffix('.export_receipt.json'); self.write_receipt()
  self.dec=self.d/'decode.py'; self.dec.write_text(DECODER)
  self.trn=self.d/'train.py'; self.trn.write_text(TRAINER)
  self.eval=OpenASREvalRunner([PYTHON,str(self.dec)],allow_unverified_split=True)
  self.trainer=Qwen3TrainRunner([PYTHON,str(self.trn),'{base_checkpoint}','{train_jsonl}','{output_dir}','{run_id}'],num_gpus=2)
 def write_receipt(self,n=1,digest=None):
  self.receipt.write_text(json.dumps({'split':'train','mode':'production','split_checked':True,
                                       'total_rows':n,'manifest_sha256':digest or hashlib.sha256(self.trainjson.read_bytes()).hexdigest()}))
 def test_manifest_policy_and_symlinks(self):
  for purpose in ('diag','dev_select'):
   self.assertEqual(assert_eval_manifest_allowed(self.manifest,purpose=purpose,allow_unverified_split=True),self.manifest)
   for name in ('dev.jsonl','dev_small.jsonl','test_all.jsonl','audit_manifest.jsonl','audit_small.jsonl','DEV.JSONL','Test_All.jsonl'):
    with self.assertRaises(SplitLeakageError): assert_eval_manifest_allowed(self.d/name,purpose=purpose,allow_unverified_split=True)
  test=self.d/'test_all.jsonl'; test.touch()
  with self.assertRaises(SplitLeakageError): assert_eval_manifest_allowed(test,purpose='final_sealed_report')
  self.assertEqual(assert_eval_manifest_allowed(test,purpose='final_sealed_report',confirm_sealed_final_report=True),test)
  for name in ('dev.jsonl','dev_small.jsonl','audit_manifest.jsonl','audit_small.jsonl'):
   with self.assertRaises(SplitLeakageError): assert_eval_manifest_allowed(self.d/name,purpose='final_sealed_report',confirm_sealed_final_report=True)
  for target in ('DEV.JSONL','Test_All.jsonl'):
   (self.d/target).touch(); alias=self.d/('alias-'+target); alias.symlink_to(self.d/target)
   for purpose in ('diag','dev_select'):
    with self.assertRaises(SplitLeakageError): assert_eval_manifest_allowed(alias,purpose=purpose,allow_unverified_split=True)
 def test_explicit_dev_pin(self):
  dev = self.d / 'dev.jsonl'
  content = self.manifest.read_bytes()
  dev.write_bytes(content)
  pin = hashlib.sha256(content).hexdigest().upper()
  runner = OpenASREvalRunner(self.eval.command, approved_dev_manifest_sha256=pin)
  for purpose in ('diag', 'dev_select'):
   with self.subTest(purpose=purpose):
    self.assertEqual(assert_eval_manifest_allowed(dev, purpose=purpose, approved_dev_manifest_sha256=pin), dev)
    report = runner.evaluate(checkpoint='base', manifest_path=dev, purpose=purpose)
    self.assertEqual(report.purpose, purpose)
    for name in ('audit_manifest.jsonl', 'test_all.jsonl', 'dev_small.jsonl', 'audit_small.jsonl'):
     other = self.d / name
     other.write_bytes(content)
     with self.subTest(name=name), self.assertRaises(SplitLeakageError):
      runner.evaluate(checkpoint='base', manifest_path=other, purpose=purpose, allow_unverified_split=True)
  with self.assertRaises(SplitLeakageError):
   runner.evaluate(checkpoint='base', manifest_path=dev, purpose='final_sealed_report', confirm_sealed_final_report=True)
  with self.assertRaises(SplitLeakageError):
   runner.evaluate(checkpoint='base', manifest_path=dev, approved_dev_manifest_sha256='0' * 64)
  alias = self.d / 'alias.jsonl'
  alias.symlink_to(dev)
  with self.assertRaises(SplitLeakageError):
   runner.evaluate(checkpoint='base', manifest_path=alias, allow_unverified_split=True)
  dev.write_bytes(content + b'\n')
  with self.assertRaises(SplitLeakageError):
   runner.evaluate(checkpoint='base', manifest_path=dev, allow_unverified_split=True)
  dev.unlink()
  with self.assertRaises(SplitLeakageError):
   assert_eval_manifest_allowed(dev, purpose='diag', approved_dev_manifest_sha256=pin)
 def test_invalid_dev_pin(self):
  for pin in ('x' * 64, 'f' * 63, True, 42):
   with self.subTest(pin=pin):
    with self.assertRaises(ValueError):
     OpenASREvalRunner(self.eval.command, approved_dev_manifest_sha256=pin)
    with self.assertRaises(ValueError):
     assert_eval_manifest_allowed(self.manifest, purpose='diag', approved_dev_manifest_sha256=pin,
                                  allow_unverified_split=True)
    with self.assertRaises(ValueError):
     self.eval.evaluate(checkpoint='base', manifest_path=self.manifest, approved_dev_manifest_sha256=pin)
 def test_scoring_normalization_compounds_empty(self):
  p='language English<asr_text>'
  r=score_openasr_predictions([{'domain':'d','id':'a','reference':p+'Colour white paper!','hypothesis':p+'COLOR whitepaper'},
   {'domain':'d','id':'b','reference':'','hypothesis':'one cat'}])
  self.assertEqual(r.per_domain['d']['edits'],2); self.assertEqual(r.micro_wer,2/3)
  self.assertEqual(r.empty_reference_unit_count,1); self.assertEqual(len(r.bootstrap_records()),1)
 def test_earnings_chunks_concatenated_sorted(self):
  d='earnings22_cleaned_aa_chunked'
  rows=[{'domain':d,'id':'late','parent_id':'p','chunk_index':10,'reference':'paper','hypothesis':''},
        {'domain':d,'id':'early','parent_id':'p','chunk_index':2,'reference':'white','hypothesis':'whitepaper'}]
  r=score_openasr_predictions(rows); self.assertEqual((r.per_domain[d]['items'],r.per_domain[d]['units']),(2,1))
  self.assertEqual(r.per_domain[d]['edits'],0)
 def test_eval_adapter_and_constructor_safety(self):
  r=self.eval.evaluate(checkpoint='base',manifest_path=self.manifest)
  self.assertIsInstance(r,OpenASREvalReport); self.assertEqual(r.per_domain['finance']['wer'],1)
  for options in ({'is_mock':True},{'timeout_sec':True},{'timeout_sec':0},{'timeout_sec':-1},
                  {'approved_eval_digests':['wrong']}):
   with self.assertRaises(ValueError): OpenASREvalRunner([PYTHON,str(self.dec)],**options)
  with self.assertRaises(ValueError): OpenASREvalRunner([PYTHON,'-c','pass'])
 def test_missing_split_registry_blocks_decode(self):
  runner = OpenASREvalRunner(self.eval.command, split_registry=None, allow_unverified_split=False)
  with patch('tts_asr_agent.rsi_bridge.subprocess.run') as decode:
   for purpose in ('diag', 'dev_select'):
    with self.subTest(purpose=purpose), self.assertRaises(SplitLeakageError):
     runner.evaluate(checkpoint='base', manifest_path=self.manifest, purpose=purpose)
   decode.assert_not_called()
 def test_eval_timeout_nonzero_bad_output(self):
  for code,timeout in [('import time;time.sleep(2)',.05),('raise SystemExit(3)',5)]:
   self.dec.write_text(code)
   with self.assertRaises(BackendInfraError): OpenASREvalRunner([PYTHON,str(self.dec)],timeout_sec=timeout,allow_unverified_split=True).evaluate(checkpoint='x',manifest_path=self.manifest)
 def test_train_receipt_and_success(self):
  result=self.trainer.train(run_id='r',base_checkpoint=self.base,train_jsonl_path=self.trainjson,output_dir=self.d/'out')
  self.assertIsInstance(result,TrainRunResult); self.assertEqual(result.gpu_hours,2.5)
  for proof in (None,(2,None),(1,'bad')):
   if proof is None: self.receipt.unlink()
   else: self.write_receipt(*proof)
   with self.assertRaises(BackendInfraError): self.trainer.train(run_id='x',base_checkpoint=self.base,train_jsonl_path=self.trainjson,output_dir=self.d/('out'+str(proof)))
   self.write_receipt()
 def test_train_forbidden_scripts_and_missing_marker(self):
  for name in ('run_qwen3_full_gt_8dcu.sh','qwen3_full_gt_sft.py','qwen3_full_gt_eval.py'):
   f=self.d/name; f.touch()
   with self.assertRaises(ValueError): Qwen3TrainRunner([PYTHON,str(self.trn),str(f)])
  self.trn.write_text('pass')
  with self.assertRaises(BackendInfraError): self.trainer.train(run_id='r',base_checkpoint=self.base,train_jsonl_path=self.trainjson,output_dir=self.d/'no-marker')
 def _round(self,mode):
  old=os.getcwd(); os.chdir(self.d); self.addCleanup(os.chdir,old)
  ledger=ExperimentLedger(self.d/(mode+'.db'),initial_checkpoint='base'); self.addCleanup(ledger.close)
  sl=DiagnosticSliceSummary('slice','finance','dry',None,12,4,6,100,15,400,25,20,10,80,5,'minimal_pair_or_numeric',())
  snap=DiagnosticSnapshot('base','diag','v1','v2',(sl,))
  bundle=BatchExportBundle(DeliveryReport('d','plan',{},CellDeliverySummary(),[]),self.trainjson,self.receipt,.5,2,.9 if mode=='rollback' else .01)
  def deliver(*_): return bundle
  trainer=self.trainer
  if mode=='abort':
   class Broken:
    def train(self,**kw): raise BackendInfraError('training broke')
   trainer=Broken()
  o=ExperimentOrchestrator(ledger,DeterministicRuleScheduler(),deliver,trainer,self.eval)
  result=o.run_round(round_id='r',snapshot=snap,dev_manifest_path=self.manifest,output_dir=self.d/mode,n_bootstrap=20)
  return result,ledger.get_state()
 def test_orchestrator_promote_rollback_abort(self):
  promoted,state=self._round('promote'); self.assertEqual(promoted.round_record.decision,'promoted')
  self.assertEqual(state['active_promoted_checkpoint'],str(self.d/'promote'/'weights'))
  rollback,state=self._round('rollback'); self.assertEqual(rollback.round_record.decision,'rolled_back')
  self.assertEqual(state['active_promoted_checkpoint'],'base'); self.assertEqual(state['consecutive_non_promotions'],1)
  aborted,state=self._round('abort'); self.assertEqual(aborted.round_record.decision,'round_aborted')
  self.assertEqual(state['active_promoted_checkpoint'],'base')
  self.assertEqual(aborted.round_record.state,'round_closed')

 def test_registry_blocks_renamed_holdouts_before_decode(self):
  registry = GlobalSplitRegistry(self.d/'registry.db')
  sealed = self.d/'Test_All.jsonl'
  sealed.write_text(json.dumps(dict(id='private', audio_path='sealed.wav', pcm_sha256='sealed-hash')))
  registry.import_holdout_manifest(sealed, split='test')
  copy = self.d/'my_dev_copy.jsonl'
  copy.write_bytes(sealed.read_bytes())
  with self.assertRaises(SplitLeakageError):
   assert_eval_manifest_allowed(copy, purpose='diag', split_registry=registry)
  runner = OpenASREvalRunner(self.eval.command, split_registry=registry)
  for field, value in [('id','private'), ('audio_path','sealed.wav'), ('pcm_sha256','sealed-hash')]:
   copy.write_text(json.dumps(dict(id='safe')) + '\n' + json.dumps({field:value}))
   for adapter, options in [(runner, {}), (self.eval, {'split_registry': registry})]:
    with self.subTest(field=field), self.assertRaises(SplitLeakageError):
     adapter.evaluate(checkpoint='base', manifest_path=copy, **options)

 def test_exporter_emits_split_and_ledger_mode(self):
  for mock, mode in [(True, 'test_mock'), (False, 'production')]:
   ledger = SQLiteCommitLedger(self.d/(mode+'.sqlite'), allow_mock_commit=mock)
   Qwen3ASRExporter().export(ledger, self.trainjson, allow_mock_export=mock)
   proof = json.loads(self.receipt.read_text())
   self.assertEqual((proof['split'], proof['mode'], proof['split_checked']), ('train', mode, not mock))

 def train_options(self):
  return dict(run_id='r', base_checkpoint=self.base, train_jsonl_path=self.trainjson, output_dir=self.d/'out')

 def test_reject_unverified_receipt_provenance(self):
  valid = json.loads(self.receipt.read_text())
  for key, value in [('split', None), ('split', 'audit'), ('split_checked', None), ('split_checked', False),
                     ('split_checked', 1), ('mode', None), ('mode', 'test_mock')]:
   proof = dict(valid)
   if value is None: del proof[key]
   else: proof[key] = value
   self.receipt.write_text(json.dumps(proof))
   with self.subTest(key=key, value=value), self.assertRaisesRegex(BackendInfraError, 'invalid training inputs'):
    self.trainer.train(**self.train_options())

 def test_approval_binds_command_and_environment(self):
  for adapter, option in [(self.eval, 'approved_eval_digests'), (self.trainer, 'approved_trainer_digests')]:
   cls = type(adapter)
   env = {'MODE':'local', 'VER':'1'}
   digest = cls(adapter.command, extra_env=env)._identity()[1]
   approved = {option: [digest]}
   pinned = cls(adapter.command, extra_env=dict(reversed(env.items())), **approved)
   with self.assertRaisesRegex(ValueError, 'not approved'):
    cls(adapter.command, extra_env=dict(env, VER='2'), **approved)
   if adapter is self.trainer:
    with self.assertRaisesRegex(ValueError, 'extra_args'):
     pinned.train(**self.train_options(), extra_args=['--other'])
   for command in [('{checkpoint}',), (PYTHON, '{train_jsonl}'), (PYTHON, '-u', '{checkpoint}')]:
    with self.assertRaisesRegex(ValueError, 'placeholder'):
     cls(command)

 def test_symlinked_launcher_requires_pinned_script_at_construction(self):
  for alias, target in [('node', 'node-v20'), ('uv', 'tool-v2'), ('tool', 'lua5.4')]:
   executable = self.d/target
   executable.touch(); executable.chmod(0o755)
   (self.d/alias).symlink_to(executable)
   for cls, arg in [(OpenASREvalRunner, '{manifest}'), (Qwen3TrainRunner, '{train_jsonl}')]:
    with self.subTest(cls=cls, alias=alias), self.assertRaisesRegex(ValueError, 'pinned direct script'):
     cls([alias, arg], extra_env={'PATH': str(self.d)})

 def test_child_env_strips_ambient_startup_options_unless_explicit(self):
  ambient = {'BASH_ENV': 'ambient', 'NODE_OPTIONS': 'ambient', 'LD_AUDIT': 'ambient', 'KEEP_ME': 'keep'}
  with patch.dict(os.environ, ambient), patch('tts_asr_agent.rsi_bridge.subprocess.run') as launch:
   for overrides in [{}, {'NODE_OPTIONS': 'explicit'}]:
    runner = OpenASREvalRunner(self.eval.command, extra_env=overrides)
    runner._run({'manifest': str(self.manifest)}, {})
    child = launch.call_args.kwargs['env']
    self.assertEqual({k: child[k] for k in ambient if k in child}, {'KEEP_ME': 'keep', **overrides})

 def test_runtime_probe_arguments_and_environment(self):
  for name in Qwen3TrainRunner.forbidden:
   probe = self.d/name
   probe.touch()
   alias = self.d/('alias-'+name)
   alias.symlink_to(probe)
   for value in [str(probe), '--flag='+str(alias)]:
    with self.assertRaisesRegex(ValueError, 'forbidden in-sample probe'):
     self.trainer.train(**self.train_options(), extra_args=[value])
    runner = Qwen3TrainRunner(self.trainer.command, extra_env={'SCRIPT':value})
    with self.assertRaisesRegex(ValueError, 'forbidden in-sample probe'):
     runner.train(**self.train_options())

 def test_checkpoint_must_be_strictly_inside_output(self):
  for i, escape in enumerate(['../base', str(self.base), '.', 'alias']):
   output = self.d/str(i)
   output.mkdir()
   (output/'alias').symlink_to(self.base)
   self.trn.write_text(TRAINER.replace("'checkpoint_path':'weights'", "'checkpoint_path':" + repr(escape)))
   with self.assertRaisesRegex(BackendInfraError, 'checkpoint outside'):
    self.trainer.train(**(self.train_options() | {'output_dir':output}))

 def test_earnings_repeated_parent_reference(self):
  base = dict(domain='earnings22_cleaned_aa_chunked', parent_id='p', reference='our revenue rose today')
  report = score_openasr_predictions([dict(base, id='late', chunk_index=10, hypothesis='rose'),
                                      dict(base, id='early', chunk_index=2, hypothesis='our revenue')])
  self.assertEqual(report.per_domain[base['domain']], dict(items=2, units=1, reference_words=4, edits=1, wer=.25))

 def test_invalid_earnings_chunk_indices(self):
  row = dict(domain='earnings22_cleaned_aa_chunked', parent_id='p', id='first', reference='hello', hypothesis='hello')
  for index in [{}, {'chunk_index':0}, {'chunk_index':None}, {'chunk_index':False}, {'chunk_index':'2'},
                {'chunk_index':1.5}, {'chunk_index':-1}]:
   with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'chunk_index'):
    score_openasr_predictions([dict(row, chunk_index=0), dict(row, id='second', **index)])

if __name__=='__main__': unittest.main()
