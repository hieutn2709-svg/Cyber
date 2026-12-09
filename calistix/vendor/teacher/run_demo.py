"""CaliSTIX: điều phối bản research demo, không huấn luyện lại."""
import argparse, importlib.metadata as im, subprocess, sys, os, tempfile, shutil, json, hashlib, csv
from pathlib import Path
from archive_utils import *
from document_io import read_text, split_for_pilot
ROOT = Path(__file__).resolve().parent

def prepare(work):
    # Mỗi lần dùng thư mục mới, không ghi đè mã nguồn hoặc checkpoint gốc.
    originals = {name: ROOT/'originals'/name for name in EXPECTED}
    for name, path in originals.items():
        verify_original(path, EXPECTED[name])
        print('SHA OK:', name, flush=True)
    p2_tree = safe_extract(originals[P2_NAME], work/'p2')
    p3_tree = safe_extract(originals[P3_NAME], work/'p3')
    p2 = locate(p2_tree, 'transformer_ner.py', lambda p:(p.parent/'model'/'model.safetensors').is_file()).parent
    p3 = locate(p3_tree, 'fusion.py', lambda p:p.parent.name=='p3_integration').parents[1]
    verify_original(p2/'model/model.safetensors', WEIGHTS)
    print('P2:', p2, '\nP3:', p3, flush=True)
    p1_zip = ROOT/'originals'/P1_NAME
    if p1_zip.is_file():
        safe_extract(p1_zip, work/'p1_supplementary')
        print('P1 supplemental source (no reference SHA):', sha(p1_zip))
    return p2,p3

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Chỉ kiểm SHA, giải nén để đọc code; không import model')
    parser.add_argument('--input', type=Path, help='TXT, DOCX, PDF có text')
    args=parser.parse_args()
    if not args.prepare_only and not args.input: parser.error('Cần --input hoặc --prepare-only')
    work=Path(tempfile.mkdtemp(prefix='review_',dir=ROOT))
    print('Working directory:',work,flush=True)
    p2,p3=prepare(work)
    if args.prepare_only: return
    import torch
    input_path=args.input.resolve()
    text=read_text(input_path)
    doc_id='demo:'+hashlib.sha256(text.encode('utf-8')).hexdigest()[:20]
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    subprocess.check_call([sys.executable,'verify.py'],cwd=p3)
    subprocess.check_call([sys.executable,'-m','pytest','-q'],cwd=p3)
    sys.path[:0]=[str(p2),str(p3)]
    from transformer_ner import Predictor
    from common import LABELS as P2_LABELS, BIO as P2_BIO, decode
    from p3_integration import fuse_predictions, model_output, BIO as P3_BIO
    from p3_integration.spacy_adapter import SpacyAdapter
    require(tuple(P2_BIO)==tuple(P3_BIO),'BIO order mismatch')
    require(len(P2_LABELS)==21 and len(P2_BIO)==43,'Unexpected taxonomy')
    p1_model=SpacyAdapter()
    p2_model=Predictor(model_dir=p2/'model',verify=True)
    fingerprint=hashlib.sha256(p2_model.tok.backend_tokenizer.to_str().encode('utf-8')).hexdigest()
    require(fingerprint==TOKENIZER,'Recovered tokenizer fingerprint mismatch; stop, do not bypass')
    print('Model loads and original P3 tests completed. G3 remains NO_GO.')
    def token_count(s):
        return len(p2_model.tok(s,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
    segments=split_for_pilot(text,token_count)
    p1_env=p1_model.predict(doc_id,text)
    p2_rows=[]; seg_info=[]
    for idx,(a,b) in enumerate(segments):
        piece=text[a:b]; em=p2_model.emissions(piece,doc_id)
        require(not em['truncated'],'Unexpected truncation')
        tags=[max(range(len(row)),key=row.__getitem__) for row in em['emission_logits']]
        rows=decode(piece,em,tags,doc_id,p2_model.model_id)
        for row in rows:
            r=dict(row); r['start']+=a; r['end']+=a
            require(r['text']==text[r['start']:r['end']],'Global offset mismatch')
            r['segment_id']=idx; p2_rows.append(r)
        seg_info.append({'segment_id':idx,'start':a,'end':b,'token_count':em['full_token_count']})
    p2_env=model_output(doc_id,text,'person2_transformer',p2_rows,model_family='transformer:roberta',checkpoint_id=WEIGHTS,origin='REAL_INFERENCE',provenance={'encoder':'roberta','model_id':p2_model.model_id,'training_step':250,'target_steps':3526,'model_status':'PILOT_PARTIAL_TRAINING','tokenizer_fingerprint':fingerprint,'segments':seg_info,'segmentation':'demo_nonoverlap_no_truncation'})
    envelopes=[p1_env,p2_env]
    results={m:fuse_predictions(envelopes,text,method=m) for m in ['union','comparison','conflict_reporting','majority']}
    for mid in ('person1_spacy','person2_transformer'):
        results['single_'+mid]=fuse_predictions(envelopes,text,method='single',single_model=mid)
    require(results['union']['status']=='OK_RESEARCH_ONLY','Union not ready')
    require(results['majority']['status']=='BLOCKED','Majority incorrectly enabled')
    for result in results.values():
        for e in result['entities']:
            require(e['text']==text[e['start']:e['end']],'Fused offset mismatch')
    print({k:{'status':v['status'],'entities':len(v['entities'])} for k,v in results.items()})
    export=work/'output'; export.mkdir(exist_ok=True)
    def write_json(path,obj):
        Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    write_json(export/'RESULTS.json',{'input_file':input_path.name,'input_file_sha256':sha(input_path),'text':text,'doc_id':doc_id,'raw_predictions':envelopes,'fusion':results,'G3':'NO_GO','production_eligible':False})
    fields=['doc_id','start','end','label','text','source_models','vote_count','conflict_status','fusion_method','confidence_status']
    with (export/'ENTITIES_UNION.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for e in results['union']['entities']:
            row={k:e[k] for k in fields}; row['source_models']=';'.join(row['source_models']); w.writerow(row)
    write_json(export/'RUN_RECEIPT.json',{'status':'REAL_DEMO_INFERENCE_COMPLETED','python':sys.version,'torch':im.version('torch'),'transformers':im.version('transformers'),'tokenizers':im.version('tokenizers'),'spacy':im.version('spacy'),'cuda':torch.cuda.is_available(),'zip_sha256':EXPECTED,'weights_sha256':WEIGHTS,'tokenizer_fingerprint':fingerprint,'P3_tests':'PASS_THIS_RUN','G3':'NO_GO','training':'NOT_RUN','official_E0':'NOT_RUN'})
    result_zip=shutil.make_archive(str(work/'CALISTIX_DEMO_RESULTS'),'zip',export)
    print("Kết quả:", result_zip, flush=True)

if __name__ == "__main__":
    main()
