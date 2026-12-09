import json,subprocess,sys
from tier2_unified.contracts import ROOT


def run(*args):
    return subprocess.run([sys.executable,'-m','tier2_unified',*args],capture_output=True,text=True,cwd=ROOT)


def test_status_no_go():
    r=run('status');assert r.returncode==0
    obj=json.loads(r.stdout);assert obj['g3']=='NO_GO' and obj['production']=='NO_GO'


def test_cli_refuses_transformer_missing_weights(tmp_path):
    inp=tmp_path/'input.jsonl';inp.write_text(json.dumps({'source':'demo','sent_id':1,'text':'APT28'})+'\n')
    r=run('predict','--backend','transformer-e0','--input',str(inp),'--output',str(tmp_path/'out.jsonl'))
    assert r.returncode!=0 and 'No trained P2 model shipped' in r.stderr


def test_runb_frozen_snapshot_diagnostic_only():
    r=run('inspect-runb');assert r.returncode==0,r.stderr
    a=json.loads(r.stdout)
    assert a['status']=='DIAGNOSTIC_ONLY_NOT_FOR_SELECTION'
    assert a['models']['predictions_person3_crf_E1.jsonl']['tp']==96
    assert a['models']['predictions_person3_crf_E1.jsonl']['fp']==105
    assert a['models']['predictions_person3_crf_E1.jsonl']['fn']==89
