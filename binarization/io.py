"""Checksum and JSONL utilities for external tree resources."""
import hashlib, json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def records(folder,split):
    seen=set()
    path=Path(folder)/(split+'.binary.jsonl')
    if not path.exists():path=Path(folder)/(split+'.trees.jsonl')
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            if r['sent_id'] in seen:raise ValueError('Duplicate sentence ID')
            seen.add(r['sent_id']);yield r
