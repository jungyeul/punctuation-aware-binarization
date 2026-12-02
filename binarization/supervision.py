"""Unique dependency-exit supervision for constituent head-child learning."""
import argparse, hashlib, json, tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

COLUMNS = "ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC CONST:OPEN CONST:CLOSE".split()
ARTIFICIAL_PREFIX = "@BIN@"

@dataclass
class Node:
    label: str
    children: list
    head: int = 0
    head_child: int = 0
    source: str = ""
    artificial: bool = False

    @property
    def preterminal(self):
        return len(self.children) == 1 and isinstance(self.children[0], int)

    def nodes(self):
        yield self
        if not self.preterminal:
            for child in self.children:
                yield from child.nodes()

    def leaves(self):
        if self.preterminal:
            return tuple(self.children)
        return tuple(index for child in self.children for index in child.leaves())

    def record(self):
        return dict(label=self.label, children=self.children if self.preterminal else
                    [child.record() for child in self.children], head=self.head,
                    head_child=self.head_child, head_source=self.source, artificial=self.artificial)


def sentences(path):
    """Retain comments and complete CoNLL-U Plus token rows, including dependencies."""
    columns, comments, rows = None, [], []
    with path.open(encoding="utf-8") as source:
        for line in source:
            line = line.rstrip("\r\n")
            if line.startswith("# global.columns = "):
                columns = line.split(" = ", 1)[1].split()
                if columns != COLUMNS:
                    raise ValueError(f"Unexpected schema in {path}: {columns}")
            elif line.startswith("#"):
                comments.append(line)
            elif line:
                row = line.split("\t")
                if columns is None or len(row) != len(columns) or row[0] != str(len(rows) + 1):
                    raise ValueError(f"Invalid token row in {path}: {line[:120]}")
                rows.append(row)
            elif rows:
                yield sentence_record(comments, rows)
                comments, rows = [], []
        if rows:
            yield sentence_record(comments, rows)


def sentence_record(comments, rows):
    ids = [line.split(" = ", 1)[1] for line in comments if line.startswith("# sent_id = ")]
    if len(ids) != 1:
        raise ValueError("Expected exactly one sent_id")
    return dict(sent_id=ids[0], comments=comments, rows=rows)


def constituency(sentence):
    stack, tree = [], None
    for index, row in enumerate(sentence["rows"], 1):
        opens, closes = row[10].split(), row[11]
        if tree is not None or not opens or any(not part.startswith("(") or len(part) < 2 for part in opens):
            raise ValueError(f"Invalid opening brackets in {sentence['sent_id']}")
        if not closes or set(closes) != {")"}:
            raise ValueError(f"Invalid closing brackets in {sentence['sent_id']}")
        stack.extend((part[1:], []) for part in opens)
        stack[-1][1].append(index)
        for _ in closes:
            if not stack:
                raise ValueError(f"Unbalanced brackets in {sentence['sent_id']}")
            label, children = stack.pop()
            if label.startswith(ARTIFICIAL_PREFIX):
                raise ValueError(f"Reserved artificial label prefix in source: {label}")
            node = Node(label, children)
            if not children or (any(isinstance(x, int) for x in children) and not node.preterminal):
                raise ValueError(f"Invalid constituent in {sentence['sent_id']}")
            if stack:
                stack[-1][1].append(node)
            elif tree is None:
                tree = node
            else:
                raise ValueError("Multiple roots")
    if stack or tree is None or tree.leaves() != tuple(range(1, len(sentence["rows"]) + 1)):
        raise ValueError(f"Invalid constituency yield in {sentence['sent_id']}")
    return tree


def dependency_info(sentence):
    heads = [0] + [int(row[6]) for row in sentence["rows"]]
    n = len(heads) - 1
    if heads[1:].count(0) < 1 or any(head < 0 or head > n for head in heads):
        raise ValueError(f"Invalid dependency heads in {sentence['sent_id']}")
    ancestors = [set() for _ in heads]
    for index in range(1, n + 1):
        node = heads[index]
        while node:
            if node == index or node in ancestors[index]:
                raise ValueError(f"Dependency cycle in {sentence['sent_id']}")
            ancestors[index].add(node)
            node = heads[node]
    nonprojective = sum(any(head not in ancestors[k] for k in range(min(i, head) + 1, max(i, head)))
                        for i, head in enumerate(heads) if head)
    return heads, nonprojective


def targets(tree, heads):
    """H(v) = {i in Y(v): HEAD(i) not in Y(v)}, using full yields."""
    records = []
    def visit(node, address):
        if node.preterminal:
            return
        coverage = set(node.leaves())
        exits = [index for index in sorted(coverage) if heads[index] not in coverage]
        position = None
        if len(exits) == 1:
            position = next(i for i, child in enumerate(node.children, 1) if exits[0] in child.leaves())
        records.append(dict(path=address, parent=node.label,
                            children=[child.label for child in node.children],
                            head_position=position, head_token=exits[0] if len(exits) == 1 else None,
                            outgoing_tokens=exits))
        for i, child in enumerate(node.children):
            visit(child, address + [i])
    visit(tree, [])
    return records


def feature_key(parent, children):
    return json.dumps([parent, children], ensure_ascii=False, separators=(",", ":"))


def plain_brackets(node, words):
    if node.preterminal:
        word = words[node.children[0] - 1].replace("(", "-LRB-").replace(")", "-RRB-")
        return f"({node.label} {word})"
    return f"({node.label} {' '.join(plain_brackets(child, words) for child in node.children)})"


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_paths(language):
    train = "train" if (language / "train.conllup").exists() else "train5k"
    return {split: language / (name + ".conllup")
            for split, name in (("train", train), ("dev", "dev"), ("test", "test"))}


def prepare_language(language, target):
    paths = split_paths(language)
    summary = {}
    for split, path in paths.items():
        stats = Counter()
        mrg_path = path.with_suffix(".mrg")
        mrg_lines = iter(mrg_path.read_text(encoding="utf-8").splitlines()) if mrg_path.exists() else None
        with (target / (split + ".heads.jsonl")).open("w", encoding="utf-8") as out:
            for sentence in sentences(path):
                tree = constituency(sentence)
                if mrg_lines is not None:
                    expected = next(mrg_lines, None)
                    if expected != plain_brackets(tree, [row[1] for row in sentence["rows"]]):
                        raise ValueError(f"MRG/CoNLL-U Plus mismatch: {sentence['sent_id']}")
                heads, nonprojective = dependency_info(sentence)
                records = targets(tree, heads)
                strict = all(record["head_position"] is not None for record in records)
                for record in records:
                    record["sent_id"] = sentence["sent_id"]
                    record["strict_sentence"] = strict
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if len(record["children"]) > 1:
                        stats["branching_nodes"] += 1
                        stats["unique_head_nodes"] += record["head_position"] is not None
                stats.update(sentences=1, tokens=len(sentence["rows"]), strict_sentences=strict,
                             sentences_with_nonprojective_arcs=bool(nonprojective), nonprojective_arcs=nonprojective)
        if mrg_lines is not None and next(mrg_lines, None) is not None:
            raise ValueError(f"Extra MRG sentences in {mrg_path}")
        summary[split] = dict(stats, source_file=path.name, source_sha256=fingerprint(path))
        print(language.name, split, dict(stats), flush=True)
    (target / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new supervision directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.head-supervision-', dir=args.output.parent) as tmp:
        staging = Path(tmp) / 'data'
        staging.mkdir()
        report = prepare_language(args.source, staging)
        staging.rename(args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
