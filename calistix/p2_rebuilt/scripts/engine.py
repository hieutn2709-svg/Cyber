"""R1 CUDA backend. G0 and E0 use exactly the same pinned HF model class."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import platform
import random
from pathlib import Path
from common import SPECS, E0, check, sha


class Engine:
    def __init__(self, pipe, seed, steps, warmup):
        import torch
        import transformers
        import tokenizers
        import numpy as np
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForTokenClassification
        check(torch.cuda.is_available() and torch.cuda.device_count()==1,"one CUDA GPU required")
        check(transformers.__version__=="4.57.3" and tokenizers.__version__=="0.22.1","dependency drift")
        self.t, self.p = torch, pipe
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True,warn_only=True)
        spec = SPECS[pipe.name]
        root = Path(snapshot_download(repo_id=spec["model_id"], revision=spec["revision"],
            allow_patterns=["config.json","model.safetensors","model-*.safetensors",
                            "model.safetensors.index.json"]))
        check(root.name==spec["revision"] and list(root.glob("*.safetensors")), "snapshot")
        args = {"reference_compile":False} if pipe.name=="securebert" else {}
        model, info = AutoModelForTokenClassification.from_pretrained(
            str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32, num_labels=43, id2label=dict(enumerate(pipe.tags)),
            label2id=pipe.bio, output_loading_info=True, attn_implementation="eager", **args)
        check(not info.get("mismatched_keys") and not info.get("error_msgs") and
              all(k.startswith(("classifier.","head.")) for k in info.get("missing_keys",[])), info)
        check(model.config.pad_token_id==pipe.pad and model.config.max_position_embeddings>=512
              and all(v.dtype==torch.float32 for v in model.parameters()), "model config")
        self.meta = dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
            cuda=torch.version.cuda,python=platform.python_version(),transformers=transformers.__version__,
            tokenizers=tokenizers.__version__,revision=root.name,precision="fp32",fingerprint=pipe.fp,
            initial_files={f.name:sha(f) for f in sorted(root.iterdir())
                           if f.name=="config.json" or f.suffix==".safetensors"},
            missing_keys=sorted(info.get("missing_keys",[])),unexpected_keys=sorted(info.get("unexpected_keys",[])))
        self.model = model.cuda()
        self.opt = torch.optim.AdamW(model.parameters(),lr=E0["learning_rate"],weight_decay=E0["weight_decay"])
        def factor(k):
            if k < warmup:
                return k/warmup
            return max(0., (steps-k)/max(1,steps-warmup))
        self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt,factor)

    def batch(self, ids, width=None):
        n = width or max(map(len,ids))
        check(max(map(len,ids))<=n<=512,"width")
        tensor = lambda a:self.t.tensor(a,device="cuda",dtype=self.t.long)
        return dict(input_ids=tensor([x+[self.p.pad]*(n-len(x)) for x in ids]),
                    attention_mask=tensor([[1]*len(x)+[0]*(n-len(x)) for x in ids]))

    def update(self, examples, width=None):
        t = self.t
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        ids, tags = zip(*examples)
        batch = self.batch(ids,width)
        n = batch["input_ids"].shape[1]
        check(all(len(x)==len(y) and y[0]==y[-1]==-100 for x,y in examples),"special mask")
        y = t.tensor([v+[-100]*(n-len(v)) for v in tags],device="cuda")
        check((y!=-100).any().item() and (y[batch["attention_mask"]==0]==-100).all().item(),"mask")
        logits = self.model(**batch).logits
        check(logits.dtype==t.float32 and logits.shape==(*y.shape,43),"classifier")
        loss = t.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
        check(t.isfinite(loss).item(),"loss")
        loss.backward()
        norm = t.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        self.sch.step()
        return loss.item(), norm.item()

    def logits(self, ids, width=None):
        self.model.eval()
        with self.t.inference_mode():
            out = self.model(**self.batch(ids,width)).logits
            check(self.t.isfinite(out).all().item(),"logits")
            return out.cpu()

    def predict(self, ids):
        tags = self.logits(ids).argmax(-1).tolist()
        return [row[:len(src)] for row,src in zip(tags,ids,strict=True)]
