"""One tokenizer/offset path for auditing, training and label-blind inference."""
from common import (KIT, ARCHIVE, CONF, POLICY, validate_inputs, check, read, E0)
from reconcile_backup import (verify, encode, align, DECODERS, lines, key, projection,
                              prove_dual, TRIM, RAW)
from window_dev import plan, stitch


def dataset(split):
    data = list(lines(KIT/"data"/(split+".jsonl")))
    cfg = CONF["data"]
    check(len({key(r) for r in data}) == len(data) == cfg[split+"_records"], "record keys")
    check(sum(len(r["entities"]) for r in data) == cfg[split+"_spans"], "mention count")
    return data


class Pipeline:
    def __init__(self, name):
        self.name = name
        self.tags = validate_inputs()
        self.bio = {v:i for i,v in enumerate(self.tags)}
        self.decode = DECODERS[name].decode_bio_spans
        self.tokenizer, self.fp, _ = verify(ARCHIVE, name)
        self.pad = read(ARCHIVE/("ck"+name[0])/"config.json")["pad_token_id"]
        self.policy = POLICY[name]

    def windows(self, text, limit=512):
        trim = self.name == "securebert"
        ref, ws = encode(self.tokenizer, text, limit, trim, self.fp)
        if len(ws) > 1 and limit == 512:
            prove_dual(text, ws, ref, TRIM if trim else RAW, 512, 128)
        offsets = ref["offset_mapping"]
        if self.name == "bert":
            offsets = projection(text, offsets)
        elif trim:
            offsets = [(b,b) if text[a:b].isspace() else (a,b) for a,b in offsets]
        bounds, owners = plan(len(offsets)-2, limit-2, E0["stride_overlap"])
        for w, (a,b) in zip(ws, bounds, strict=True):
            check(w["special_tokens_mask"] == [1]+[0]*(b-a)+[1], "unexpected specials")
            w["offset_mapping"] = [(0,0), *offsets[1+a:1+b], (0,0)]
        ref["offset_mapping"] = offsets
        return ref, ws, bounds, owners

    def training(self, rows):
        samples = []
        for row in rows:
            _, ws, _, _ = self.windows(row["text"])
            items, ledger, clashes = align.assign_labels(ws, row["entities"], self.bio,
                source_text=row["text"], decoder=self.decode)
            check(not clashes and len(ledger) == len(row["entities"]) and
                  all(v["roundtrip_pass"] for v in ledger), "training alignment")
            samples.extend((w["input_ids"], w["labels"]) for w in items)
        return samples

    def infer(self, sentences, predict):
        # Only text and keys cross this boundary. Use ordinal, not offset, identity.
        pending, outputs = [], []
        def flush():
            flat = [w["input_ids"] for _,_,_,ws,_,_ in pending for w in ws]
            tags = []
            for i in range(0,len(flat),8):
                tags.extend(predict(flat[i:i+8]))
            check(len(tags) == len(flat), "missing batch")
            pos = 0
            for doc, text, ref, ws, bounds, owners in pending:
                seqs = [s[1:-1] for s in tags[pos:pos+len(ws)]]
                pos += len(ws)
                full = [-100]+stitch(bounds, owners, seqs)+[-100]
                for j,(a,b) in enumerate(ref["offset_mapping"]):
                    if a == b:
                        full[j] = -100
                spans = self.decode(ref["offset_mapping"], full, ref["attention_mask"],
                    ref["special_tokens_mask"], id2label=dict(enumerate(self.tags)),
                    source_text=text, require_source_text=True)
                outputs.append(dict(doc_id=doc, predictions=[list(t) for t in spans]))
            pending.clear()
        for doc, text in sentences:
            pending.append((doc, text, *self.windows(text)))
            if len(pending) >= 64:
                flush()
        if pending:
            flush()
        return outputs

    def evaluate(self, dev, predict):
        from tier2_eval_independent import score
        preds = self.infer(((key(r), r["text"]) for r in dev), predict)
        check(all(key(r) == p["doc_id"] for r,p in zip(dev, preds, strict=True)), "order")
        return score((key(r),r["entities"],p["predictions"]) for r,p in zip(dev,preds)), preds
