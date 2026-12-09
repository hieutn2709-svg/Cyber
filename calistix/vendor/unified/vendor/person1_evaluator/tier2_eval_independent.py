"""Evaluator doc lap (Nguoi 1) — exact match tren (doc_id, start, end, label). Offset zero-based, end-exclusive.
KHONG sua evaluator goc; day la ban viet lai de doi chieu. Quy tac:
 - moi ben la TAP HOP (doc_id, start, end, label): thuc the lap lai chi tinh mot lan (duplicate_ignored duoc dem rieng).
 - TP = |G & P|, FP = |P - G|, FN = |G - P|; per-label cong lai thanh micro.
 - Macro F1 = trung binh F1 cac nhan co gold > 0 trong tap dang do. Khong gop nhan.
 - doc_id khac nhau => khong khop (khong khop theo vi tri neu khac doc).
CLI: python tier2_eval_independent.py <gold_and_pred.jsonl> [--pred-field predictions]   (moi dong: doc_id, entities (gold), predictions)"""
import collections, json, sys
def norm(doc_id, ents):
    raw = [(doc_id, int(s), int(e), str(l)) for s, e, l in ents]; return set(raw), len(raw) - len(set(raw))
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return 100 * p, 100 * r, 100 * (2 * p * r / (p + r) if p + r else 0.0)
def score(docs):
    """docs: iterable of (doc_id, gold_entities, pred_entities). Returns dict with micro/macro/per_label/duplicates."""
    c = collections.defaultdict(lambda: [0, 0, 0]); dup_g = dup_p = 0; seen = set()
    for doc_id, g, p in docs:
        if doc_id in seen: raise ValueError(f"doc_id lap: {doc_id}")
        seen.add(doc_id); G, dg = norm(doc_id, g); P, dp = norm(doc_id, p); dup_g += dg; dup_p += dp
        for t in G & P: c[t[3]][0] += 1
        for t in P - G: c[t[3]][1] += 1
        for t in G - P: c[t[3]][2] += 1
    tp, fp, fn = (sum(v[i] for v in c.values()) for i in range(3))
    per = {l: dict(zip(("P", "R", "F1"), map(lambda x: round(x, 2), prf(*v))), tp=v[0], fp=v[1], fn=v[2], support=v[0] + v[2]) for l, v in c.items()}
    sup = [v["F1"] for v in per.values() if v["support"] > 0]
    P_, R_, F_ = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "P": round(P_, 2), "R": round(R_, 2), "micro_F1": round(F_, 2), "macro_F1": round(sum(sup) / len(sup), 2) if sup else 0.0,
            "per_label": per, "duplicate_gold_ignored": dup_g, "duplicate_pred_ignored": dup_p}
def main():
    path = sys.argv[1]; field = sys.argv[sys.argv.index("--pred-field") + 1] if "--pred-field" in sys.argv else "predictions"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    r = score((x["doc_id"], x["entities"], x[field]) for x in rows); print(json.dumps({k: v for k, v in r.items() if k != "per_label"}, indent=1))
if __name__ == "__main__": main()
