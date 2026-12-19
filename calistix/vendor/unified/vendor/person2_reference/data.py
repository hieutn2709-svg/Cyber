"""Dataset loading and span normalization for document-level CTI NER.

Canonical JSONL format (one document per line):
{"doc_id":"d1","text":"APT28 used XAgent.","entities":[{"start":0,"end":5,"label":"THREAT_ACTOR"}]}
Offsets are zero-based, half-open Python character offsets: text[start:end].
Also accepts common Doccano-style label/labels arrays and token/BIO JSONL or CoNLL.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json

@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    label: str
    text: Optional[str] = None

    def as_dict(self, source_text: Optional[str] = None) -> Dict[str, Any]:
        mention = self.text
        if mention is None and source_text is not None and 0 <= self.start <= self.end <= len(source_text):
            mention = source_text[self.start:self.end]
        return {"start": self.start, "end": self.end, "label": self.label, "text": mention}

@dataclass
class Document:
    doc_id: str
    text: str
    entities: List[Entity]
    source_line: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {"doc_id": self.doc_id, "text": self.text,
                "entities": [e.as_dict(self.text) for e in self.entities]}

class DatasetFormatError(ValueError):
    pass


def _normalize_label(value: Any, label_map: Optional[Dict[str, str]] = None) -> str:
    if isinstance(value, int):
        if label_map is None or str(value) not in label_map:
            raise DatasetFormatError(f"Numeric entity label {value!r} has no label map. Supply label_map.json.")
        value = label_map[str(value)]
    label = str(value).strip()
    if not label:
        raise DatasetFormatError("Encountered an empty entity label.")
    # For span annotations, strip a BIO prefix if one was mistakenly retained.
    if len(label) > 2 and label[1] == "-" and label[0] in "BIESUL":
        label = label[2:]
    return label


def _span_from_item(item: Any, label_map: Optional[Dict[str, str]]) -> Optional[Entity]:
    if isinstance(item, dict):
        start = item.get("start", item.get("start_char", item.get("begin", item.get("char_start_index"))))
        end = item.get("end", item.get("end_char", item.get("stop", item.get("char_end_index"))))
        label = item.get("label", item.get("type", item.get("entity_type", item.get("entity_group", item.get("tag", item.get("category"))))))
        if start is None or end is None or label is None:
            # Some exports wrap span data under a nested "value" object.
            nested = item.get("value")
            if isinstance(nested, dict):
                return _span_from_item(nested, label_map)
            return None
        mention = item.get("text", item.get("mention", item.get("span")))
        return Entity(int(start), int(end), _normalize_label(label, label_map), str(mention) if mention is not None else None)
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        # Common span conventions are [start, end, label] and [label, start, end].
        if isinstance(item[0], (int, float)) and isinstance(item[1], (int, float)):
            start, end, label = item[0], item[1], item[2]
        elif isinstance(item[1], (int, float)) and isinstance(item[2], (int, float)):
            label, start, end = item[0], item[1], item[2]
        else:
            return None
        return Entity(int(start), int(end), _normalize_label(label, label_map))
    return None


def bio_tags_to_entities(tokens: Sequence[str], tags: Sequence[Any], label_map: Optional[Dict[str, str]] = None) -> Tuple[str, List[Entity]]:
    if len(tokens) != len(tags):
        raise DatasetFormatError(f"tokens length ({len(tokens)}) != tags length ({len(tags)}).")
    # Reconstruct only for token-tag-only sources; offsets refer to this reconstructed text.
    pieces, offsets = [], []
    cursor = 0
    for tok in tokens:
        tok = str(tok)
        if pieces:
            pieces.append(" ")
            cursor += 1
        start = cursor
        pieces.append(tok)
        cursor += len(tok)
        offsets.append((start, cursor))
    text = "".join(pieces)
    spans: List[Entity] = []
    active_label: Optional[str] = None
    active_start: Optional[int] = None
    active_end: Optional[int] = None

    def close():
        nonlocal active_label, active_start, active_end
        if active_label is not None and active_start is not None and active_end is not None:
            spans.append(Entity(active_start, active_end, active_label, text[active_start:active_end]))
        active_label, active_start, active_end = None, None, None

    for (tok_start, tok_end), raw_tag in zip(offsets, tags):
        if isinstance(raw_tag, int):
            if label_map is None or str(raw_tag) not in label_map:
                raise DatasetFormatError(f"Numeric token tag {raw_tag!r} has no label map.")
            raw_tag = label_map[str(raw_tag)]
        tag = str(raw_tag).strip()
        if tag in {"", "O", "0", "None", "null"}:
            close(); continue
        prefix, label = (tag[0], tag[2:]) if len(tag) > 2 and tag[1] == "-" and tag[0] in "BIESUL" else ("B", tag)
        label = _normalize_label(label, label_map)
        if prefix in {"B", "S", "U"}:
            close()
            active_label, active_start, active_end = label, tok_start, tok_end
            if prefix in {"S", "U"}:
                close()
        elif prefix in {"I", "E", "L"}:
            if active_label != label:
                close()
                active_label, active_start, active_end = label, tok_start, tok_end
            else:
                active_end = tok_end
            if prefix in {"E", "L"}:
                close()
        else:
            close()
            active_label, active_start, active_end = label, tok_start, tok_end
            close()
    close()
    return text, spans


def _extract_text(row: Dict[str, Any]) -> Optional[str]:
    for key in ("text", "content", "document", "raw_text", "sentence"):
        if isinstance(row.get(key), str):
            return row[key]
    if isinstance(row.get("data"), str):
        return row["data"]
    return None


def _row_document_id(row: Dict[str, Any], line_no: int) -> str:
    """Choose a stable row/document key without confusing line numbers across splits.

    The merged CTI Pentad corpus identifies rows by (source, sent_id). Preserve that
    key so train/dev diagnostics do not falsely report overlapping IDs 1..N just
    because both JSONL files start at line 1.
    """
    for key in ("doc_id", "id", "document_id", "report_id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    source, sent_id = row.get("source"), row.get("sent_id")
    if source is not None and sent_id is not None:
        return f"{source}:{sent_id}"
    return f"line:{line_no}"


def parse_json_row(row: Dict[str, Any], line_no: int, label_map: Optional[Dict[str, str]] = None) -> Document:
    text = _extract_text(row)
    if text is None and isinstance(row.get("tokens"), list) and isinstance(row.get("ner_tags", row.get("tags")), list):
        tokens = row["tokens"]
        tags = row.get("ner_tags", row.get("tags"))
        local_map = label_map
        if local_map is None and isinstance(row.get("label_map"), dict):
            local_map = {str(k): str(v) for k, v in row["label_map"].items()}
        if local_map is None and isinstance(row.get("label_names"), list):
            local_map = {str(i): str(v) for i, v in enumerate(row["label_names"])}
        text, ents = bio_tags_to_entities(tokens, tags, local_map)
        return Document(_row_document_id(row, line_no), text, ents, line_no)
    if text is None:
        raise DatasetFormatError(f"Line {line_no}: cannot find text field (expected text/content/document/data).")

    items = None
    for key in ("entities", "entity_spans", "gold_entities", "mentions", "spans", "annotations", "label", "labels", "ner"):
        value = row.get(key)
        if isinstance(value, list):
            items = value
            break
    entities: List[Entity] = []
    if items:
        for item in items:
            # Doccano project exports sometimes wrap annotations in {"result": [...].
            if isinstance(item, dict) and isinstance(item.get("result"), list):
                for nested in item["result"]:
                    span = _span_from_item(nested, label_map)
                    if span: entities.append(span)
                continue
            span = _span_from_item(item, label_map)
            if span: entities.append(span)
    # A `labels` key may be token-level BIO tags, not span records.
    if not entities and isinstance(row.get("tokens"), list):
        tags = row.get("ner_tags", row.get("tags"))
        if tags is None and isinstance(row.get("labels"), list) and len(row["labels"]) == len(row["tokens"]):
            tags = row["labels"]
        if isinstance(tags, list) and len(tags) == len(row["tokens"]):
            local_map = label_map or row.get("label_map")
            if isinstance(local_map, dict): local_map = {str(k): str(v) for k,v in local_map.items()}
            if local_map is None and isinstance(row.get("label_names"), list):
                local_map = {str(i): str(v) for i,v in enumerate(row["label_names"])}
            if text != " ".join(str(t) for t in row["tokens"]):
                raise DatasetFormatError(f"Line {line_no}: token-level tags cannot be aligned to the original text without offsets; provide span annotations or use tokens-only data.")
            text, entities = bio_tags_to_entities(row["tokens"], tags, local_map)
    entities.sort(key=lambda e: (e.start, e.end, e.label))
    return Document(_row_document_id(row, line_no), text, entities, line_no)


def load_jsonl(path: str | Path, label_map_path: str | Path | None = None) -> List[Document]:
    path = Path(path)
    label_map = None
    if label_map_path:
        obj = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
        label_map = {str(k): str(v) for k, v in obj.items()}
    docs: List[Document] = []
    seen_ids = set()
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip(): continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetFormatError(f"{path}:{i}: invalid JSON: {e}") from e
            if not isinstance(row, dict):
                raise DatasetFormatError(f"{path}:{i}: each JSONL record must be an object.")
            doc = parse_json_row(row, i, label_map)
            # If there is no source-native ID, scope fallback IDs to the file stem.
            # Otherwise train/dev will both contain line:1, line:2, ... and the
            # leakage checker will report false ID overlap.
            has_native_id = any(row.get(k) is not None for k in ("doc_id", "id", "document_id", "report_id"))
            has_source_sentence_key = row.get("source") is not None and row.get("sent_id") is not None
            if not has_native_id and not has_source_sentence_key:
                doc.doc_id = f"{path.stem}:{i}"
            validate_document(doc, strict=True)
            if doc.doc_id in seen_ids:
                raise DatasetFormatError(f"{path}:{i}: duplicate doc_id={doc.doc_id!r}. Use one full document per JSONL row or make row IDs unique; sentence rows that share a document_id need conversion before document-level training.")
            seen_ids.add(doc.doc_id)
            docs.append(doc)
    if not docs:
        raise DatasetFormatError(f"No documents found in {path}.")
    return docs


def load_conll(path: str | Path) -> List[Document]:
    path = Path(path)
    docs: List[Document] = []
    tokens: List[str] = []
    tags: List[str] = []
    def flush():
        nonlocal tokens, tags
        if tokens:
            text, entities = bio_tags_to_entities(tokens, tags)
            docs.append(Document(f"{path.stem}_{len(docs)+1}", text, entities))
        tokens, tags = [], []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                flush(); continue
            if line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) < 2:
                raise DatasetFormatError(f"{path}: expected at least token and tag columns, got {line!r}.")
            tokens.append(cols[0]); tags.append(cols[-1])
    flush()
    if not docs: raise DatasetFormatError(f"No CoNLL sequences found in {path}.")
    return docs


def load_documents(path: str | Path, label_map_path: str | Path | None = None) -> List[Document]:
    path = Path(path)
    if path.suffix.lower() in {".conll", ".iob", ".bio", ".tsv"}:
        return load_conll(path)
    if path.suffix.lower() == ".txt":
        # Only treat TXT as CoNLL if rows look like token + tag columns.
        sample = path.read_text(encoding="utf-8-sig").splitlines()[:20]
        if any(len(line.split()) >= 2 for line in sample if line.strip()):
            return load_conll(path)
        raise DatasetFormatError(f"{path} is plain text, not an annotated JSONL/CoNLL file.")
    return load_jsonl(path, label_map_path)


def validate_document(doc: Document, strict: bool = True) -> List[str]:
    problems = []
    for e in doc.entities:
        if e.start < 0 or e.end <= e.start or e.end > len(doc.text):
            problems.append(f"invalid span {e.start}:{e.end} (text length {len(doc.text)}) label={e.label}")
        elif e.text is not None and e.text != doc.text[e.start:e.end]:
            problems.append(f"mention mismatch at {e.start}:{e.end}: metadata={e.text!r}, sliced={doc.text[e.start:e.end]!r}")
    if problems and strict:
        raise DatasetFormatError(f"Document {doc.doc_id}: " + "; ".join(problems[:5]))
    return problems


def entity_overlap_stats(docs: Sequence[Document]) -> Dict[str, int]:
    entity_count = sum(len(d.entities) for d in docs)
    overlaps = 0
    nested = 0
    for d in docs:
        ents = sorted(d.entities, key=lambda x: (x.start, x.end))
        for i, a in enumerate(ents):
            for b in ents[i+1:]:
                if b.start >= a.end: break
                overlaps += 1
                if (a.start <= b.start and b.end <= a.end) or (b.start <= a.start and a.end <= b.end):
                    nested += 1
    return {"documents": len(docs), "entities": entity_count, "overlap_pairs": overlaps, "nested_pairs": nested}


def write_jsonl(docs: Sequence[Document], path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d.as_dict(), ensure_ascii=False) + "\n")
