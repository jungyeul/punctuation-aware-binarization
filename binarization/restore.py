"""Restore original n-ary JSONL trees by removing explicitly marked auxiliaries."""
import argparse
import json
from pathlib import Path

from .trees import Tree, nary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding='utf-8') as source, args.output.open('x', encoding='utf-8') as out:
        for line in source:
            record = json.loads(line)
            record['tree'] = nary(Tree.load(record['tree'])).record()
            out.write(json.dumps(record, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
