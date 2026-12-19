"""Approved isolated demo pilot. Never invokes official E0 or production."""
import argparse, math, time, shutil, tempfile, platform, subprocess, os, json, random, uuid, sys, zipfile
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from common import *
from evaluator.tier2_eval_independent import score

def utc():return datetime.now(timezone.utc).isoformat()
def sync_copy(src,dst):
    dst=Path(dst);tmp=dst.with_name(dst.name+'.partial-'+uuid.uuid4().hex);shutil.copyfile(src,tmp)
    if sha(src)!=sha(tmp):raise RuntimeError('Copy SHA mismatch')
    os.replace(tmp,dst)
def environment(torch):
    return {'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'gpu_bytes':torch.cuda.get_device_properties(0).total_memory,'pip_freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()}
def prep(tok,rows,split,out):
    prepared=[];counts=Counter();details=[]
    for r in rows:
        full=encode(tok,r['text'],False);short=encode(tok,r['text']);tags,c,ds=alignment(r['text'],r['entities'],full,short);counts.update(c)
        details.extend({'doc_id':r['doc_id'],**x} for x in ds)
        if split=='train':prepared.append((short['input_ids'],short['attention_mask'],tags))
    with (out/f'{split}_gold_coverage.jsonl').open('w',encoding='utf-8') as f:
        for x in details:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    summary={'documents':len(rows),'gold':sum(len(r['entities']) for r in rows),'reasons':dict(counts),'gold_truncated':counts['TRUNCATED_BY_MAX_LENGTH'],'gold_nonrepresentable_total':sum(counts.values())-counts['REPRESENTABLE']}
    write_json(out/f'{split}_coverage.json',summary);print(split,summary,flush=True);return prepared,summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--decision',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.decision!=CFG['decision_id']:raise RuntimeError('Pilot authorization ID mismatch')
    import torch
    from transformers import AutoTokenizer,AutoModelForTokenClassification
    from huggingface_hub import snapshot_download
    import numpy as np
    if not torch.cuda.is_available():raise RuntimeError('GPU required; select T4 in Colab')
    verify_manifest(ROOT);verify_frozen();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    result=out/'STATUS.json';history=out/'history';history.mkdir(exist_ok=True)
    if (out/'P2_TRANSFORMER_NER_INTEGRATION_READY.zip').exists():raise RuntimeError('Final ZIP already exists. Do not overwrite; use a different run directory.')
    source_hash=sha(ROOT/'MANIFEST_SHA256.csv');cfg_hash=sha(ROOT/'pilot_config.json');ident={'experiment_id':CFG['experiment_id'],'config_sha256':cfg_hash,'source_manifest_sha256':source_hash}
    runfile=out/'RUN_IDENTITY.json'
    if runfile.exists():
        if not a.resume:raise RuntimeError('Existing run; use --resume for this exact run only')
        run=json.loads(runfile.read_text());assert all(run[k]==v for k,v in ident.items()),'Resume source/config mismatch'
    else:
        if a.resume:raise RuntimeError('No existing run to resume')
        run={**ident,'run_id':uuid.uuid4().hex,'created_utc':utc()};write_json(runfile,run)
    env=environment(torch);write_json(history/('env_'+uuid.uuid4().hex+'.json'),env)
    status={**run,'decision_id':CFG['decision_id'],'G3':'NO_GO','official_E0':'NOT_RUN','status':'IN_PROGRESS'};write_json(result,status)
    try:
        random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.cuda.manual_seed_all(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
        snapshot=Path(snapshot_download(CFG['model_repo'],revision=CFG['revision'],allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','dict.txt','special_tokens_map.json','model.safetensors']))
        if snapshot.name!=CFG['revision']:raise RuntimeError('Resolved model revision mismatch')
        if not (snapshot/'model.safetensors').is_file():raise RuntimeError('Pinned safetensors unavailable; no unsafe fallback')
        hist=json.loads((ROOT/'TOKENIZER_PROVENANCE_HISTORICAL.json').read_text())
        for name,h in hist['assets'].items():
            if not (snapshot/name).is_file() or sha(snapshot/name)!=h:raise RuntimeError('Pinned tokenizer/base asset mismatch: '+name)
        tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True,trust_remote_code=False)
        if not tok.is_fast or tok.truncation_side!='right' or tok.padding_side!='right':raise RuntimeError('Tokenizer policy mismatch')
        write_json(out/'BASE_PROVENANCE.json',{'repo':CFG['model_repo'],'revision':CFG['revision'],'assets':{x.name:sha(x) for x in snapshot.iterdir() if x.is_file()},'backend_sha256':hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()})
        train=read_rows('train');dev=read_rows('dev');data,train_cov=prep(tok,train,'train',out);_,dev_cov=prep(tok,dev,'dev',out)
        model,info=AutoModelForTokenClassification.from_pretrained(snapshot,local_files_only=True,use_safetensors=True,trust_remote_code=False,num_labels=len(BIO),id2label=ID2,label2id=L2,output_loading_info=True)
        if info.get('mismatched_keys') or info.get('error_msgs') or any(not k.startswith('classifier.') for k in info.get('missing_keys',[])):raise RuntimeError('Base load mismatch '+str(info))
        write_json(out/'BASE_LOAD_INFO.json',info)
        model.to('cuda').train();optim=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay']);n=math.ceil(len(data)/CFG['batch_size']);total=n*CFG['epochs'];warm=max(1,int(total*CFG['warmup_ratio']))
        sched=torch.optim.lr_scheduler.LambdaLR(optim,lambda s:s/warm if s<warm else max(0.,(total-s)/max(1,total-warm)))
        step=0;elapsed=0.;updates=0;skipped=0;latest=out/'LATEST.json'
        if a.resume and latest.is_file():
            rec=json.loads(latest.read_text());ck=out/rec['file']
            if sha(ck)!=rec['sha256'] or rec['run_id']!=run['run_id']:raise RuntimeError('Resume checkpoint integrity error')
            state=torch.load(ck,map_location='cpu',weights_only=True)
            if state['run_id']!=run['run_id'] or state['source_manifest_sha256']!=source_hash or state['config_sha256']!=cfg_hash:raise RuntimeError('Resume identity mismatch')
            model.load_state_dict(state['model'],strict=True);optim.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);step=state['step'];elapsed=state['training_seconds'];updates=state['updates'];skipped=state['skipped'];del state
        elif a.resume: print('No completed intermediate checkpoint; restarting from pinned base in same run.',flush=True)
        def save(step,seconds):
            old=json.loads(latest.read_text()) if latest.exists() else None
            dest=out/f'checkpoint-{step:06d}-{uuid.uuid4().hex[:8]}.pt'
            with tempfile.TemporaryDirectory(dir='/content' if Path('/content').is_dir() else None) as tmp:
                local=Path(tmp)/'state.pt';torch.save({**ident,'run_id':run['run_id'],'step':step,'updates':updates,'skipped':skipped,'training_seconds':seconds,'model':model.state_dict(),'optimizer':optim.state_dict(),'scheduler':sched.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},local);sync_copy(local,dest)
            write_json(latest,{'file':dest.name,'sha256':sha(dest),'step':step,'run_id':run['run_id']});print('SAVED',dest.name,flush=True)
            if old and old['file']!=dest.name and (out/old['file']).is_file() and old['file'].startswith('checkpoint-'):(out/old['file']).unlink()
        start=time.perf_counter();model.train();torch.cuda.reset_peak_memory_stats()
        while step<total:
            epoch,batch=divmod(step,n);g=torch.Generator().manual_seed(1+epoch);order=torch.randperm(len(data),generator=g).tolist();idx=order[batch*CFG['batch_size']:(batch+1)*CFG['batch_size']];items=[data[i] for i in idx];length=max(len(x[0]) for x in items)
            ids=torch.tensor([x[0]+[tok.pad_token_id]*(length-len(x[0])) for x in items],device='cuda');att=torch.tensor([x[1]+[0]*(length-len(x[1])) for x in items],device='cuda');labels=torch.tensor([x[2]+[-100]*(length-len(x[2])) for x in items],device='cuda')
            if (labels!=-100).any():
                optim.zero_grad(set_to_none=True);logits=model(input_ids=ids,attention_mask=att).logits.float();loss=torch.nn.functional.cross_entropy(logits.reshape(-1,len(BIO)),labels.reshape(-1),ignore_index=-100)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['gradient_clip'],error_if_nonfinite=True);optim.step();updates+=1;lossval=float(loss.detach())
            else:skipped+=1;lossval=None
            sched.step();step+=1
            if step%50==0 or step==total:print(f'{step}/{total} loss={lossval} updates={updates} skipped={skipped}',flush=True)
            if step%CFG['save_every_steps']==0 or step==total:save(step,elapsed+time.perf_counter()-start)
        elapsed+=time.perf_counter()-start
        if updates==0 or step!=total:raise RuntimeError('No completed training')
        peak=torch.cuda.max_memory_allocated();stage=out/('EXPORT_'+uuid.uuid4().hex);stage.mkdir();mdir=stage/'model';mdir.mkdir();model.save_pretrained(mdir,safe_serialization=True);tok.save_pretrained(mdir)
        weight=sha(mdir/'model.safetensors');model_id=CFG['experiment_id']+'-'+weight[:12];write_json(mdir/'pilot_model.json',{**run,'decision_id':CFG['decision_id'],'status':'PILOT_RESEARCH_ONLY','production_eligible':False,'revision':CFG['revision'],'max_length':256,'epochs_completed':2,'optimizer_updates':updates,'weights_sha256':weight,'model_id':model_id});write_json(mdir/'bio_mapping.json',{'id2label':ID2,'label2id':L2});write_manifest(mdir)
        del model,optim,sched;torch.cuda.empty_cache()
        from transformer_ner import Predictor
        pred=Predictor(mdir,'cuda');results=[];docs=[];start=time.perf_counter()
        for i,r in enumerate(dev):
            rows=pred.predict(r['text'],r['doc_id']);spans=[(x['start'],x['end'],x['label']) for x in rows];docs.append((r['doc_id'],r['entities'],spans));results.append({'doc_id':r['doc_id'],'entities':r['entities'],'predictions':spans})
            if (i+1)%200==0:print('DEV',i+1,'/',len(dev),flush=True)
        torch.cuda.synchronize();inference_seconds=time.perf_counter()-start;metrics=score(docs)
        if metrics['tp']+metrics['fn']!=5359 or metrics['duplicate_gold_ignored']!=0:raise RuntimeError('Dev denominator mismatch')
        metrics.update({'model_id':model_id,'status':'PILOT_RESEARCH_ONLY','dev_documents':len(dev),'dev_gold':5359,'gold_truncated':dev_cov['gold_truncated'],'training_seconds':elapsed,'dev_inference_seconds':inference_seconds,'dev_inference_ms_per_document':1000*inference_seconds/len(dev),'peak_train_cuda_allocated_bytes':peak,'updates':updates,'skipped_batches':skipped,'timing_note':'training wall time includes intermediate checkpoint writes, excludes preprocessing; resumed time sums saved segments; dev includes tokenization and decode'})
        write_json(stage/'DEV_METRICS.json',metrics)
        with (stage/'DEV_PREDICTIONS.jsonl').open('w',encoding='utf-8') as f:
            for r in results:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        examples=['APT28 deployed a custom backdoor against a government agency in Poland.','The malware contacted example.org and downloaded payload.exe.','Analysts observed CVE-2024-3400 exploitation and the use of PowerShell.','A phishing message from analyst@example.org contained https://example.org/login.','The incident response team blocked 192.0.2.45 and isolated the affected workstation.','A researcher described the café-themed lure and the 🛡️ symbol in a sample report.']
        outputs=[]
        for i,t in enumerate(examples,1):
            k=f'DEMO-{i:02d}';rows=pred.predict(t,k);validate_predictions(t,k,rows,model_id);outputs.append({'text':t,'doc_id':k,'predictions':rows,'emissions':pred.emissions(t,k)})
        write_json(stage/'INFERENCE_EXAMPLES.json',outputs)
        # CPU reload also validates deployment without GPU, one example only.
        del pred;torch.cuda.empty_cache();cpu=Predictor(mdir,'cpu');cpurows=cpu.predict(examples[0],'DEMO-01');validate_predictions(examples[0],'DEMO-01',cpurows,model_id);write_json(stage/'CPU_RELOAD_SMOKE.json',{'status':'PASS','predictions':cpurows,'note':'CPU schema/offset smoke; not a numerical parity claim'});del cpu
        for name in ['pilot_config.json','common.py','transformer_ner.py','train_pilot.py','requirements.txt','README.md','TOKENIZER_PROVENANCE_HISTORICAL.json','P2_DEMO_PILOT_COLAB.ipynb','test_pilot.py','DECISION.txt']:
            shutil.copy2(ROOT/name,stage/name)
        # Frozen data and evaluator retained for internal reproducibility.
        for name in ('data','configs','scripts','evaluator'):shutil.copytree(ROOT/name,stage/name,ignore=shutil.ignore_patterns('__pycache__'))
        for name in ('RUN_IDENTITY.json','BASE_PROVENANCE.json','BASE_LOAD_INFO.json','train_coverage.json','dev_coverage.json','train_gold_coverage.jsonl','dev_gold_coverage.jsonl'):shutil.copy2(out/name,stage/name)
        shutil.copytree(history,stage/'environment');write_json(stage/'RELEASE_STATUS.json',{'status':'PILOT_RESEARCH_ONLY','G3':'NO_GO','official_E0':'NOT_RUN','production_eligible':False,'confidence_status':'UNCALIBRATED','demo_examples':len(outputs),'reload_gpu':'PASS','reload_cpu':'PASS','independent_review':'PENDING','personal_backup':'PENDING_USER_COPY'})
        write_manifest(stage);verify_manifest(stage)
        target=out/'P2_TRANSFORMER_NER_INTEGRATION_READY.zip';temp=out/(target.name+'.partial')
        with zipfile.ZipFile(temp,'w',allowZip64=True) as z:
            for x in sorted(stage.rglob('*')):
                if x.is_file() and '__pycache__' not in x.parts:z.write(x,x.relative_to(stage).as_posix(),compress_type=zipfile.ZIP_STORED if x.suffix=='.safetensors' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:raise RuntimeError('ZIP CRC fail')
            for row in manifest(stage):
                with z.open(row['path']) as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:raise RuntimeError('ZIP SHA mismatch')
        os.replace(temp,target);status.update({'status':'PILOT_INTEGRATION_READY_FOR_REVIEW','model_id':model_id,'weights_sha256':weight,'zip':str(target),'zip_bytes':target.stat().st_size,'zip_sha256':sha(target),'metrics':metrics,'examples':len(outputs),'completed_utc':utc()});write_json(result,status);print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)
    except BaseException as e:
        status.update({'status':'BLOCKED_OR_INTERRUPTED','error':repr(e),'at_utc':utc()});write_json(result,status);raise
if __name__=='__main__':main()
