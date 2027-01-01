# Punctuation-aware binarization

Materials accompanying *Better Heads Do Not Guarantee Better Binarized
Constituency Parsing*.

Reproduction code for three reversible constituency target constructions and
the current test results on PTB, CTB, and eight SPMRL languages.

| Resources | Target constructions |
| --- | --- |
| PTB and CTB | BERT-head + punctuation-aware; native CoreNLP binary; NLTK right-branching |
| Basque, French, German, Hebrew, Hungarian, Korean, Polish, Swedish | BERT-head + punctuation-aware; NLTK right-branching |

This repository contains binarization and head-learning preparation code,
portable method settings, tests, and aggregate results. Parser implementations,
parser models, predictions, datasets, shared POS models, and execution records
are stored separately and are not included here.

## Methods

- **BERT-head + punctuation-aware:** learn the head-child position from aligned
  constituency/dependency training annotations. Predict from the parent and
  ordered child categories using BERT + MLP. Apply punctuation grouping
  before head-driven binary construction. The supplied functions in
  `binarization/punctuation.py` are retained unchanged; unary collapse is disabled.
- **Native CoreNLP binary:** PTB uses `CollinsHeadFinder`; CTB uses
  `ChineseHeadFinder`. Both use CoreNLP 4.6.0's native `TreeBinarizer` with
  `insideFactor=true` and `markovFactor=false`. This control applies no punctuation-grouping pass. The
  constructor options and exact jar hash are pinned in `configs/binarization.json`.
- **Right-branching:** NLTK 3.9.2, `factor='right'`, no head classifier and no
  punctuation grouping. Directions in the serialized binary targets are right.

The punctuation-aware and native CoreNLP constructions can differ even with
the same head choices: a final period can yield `S(@S(NP, VP), .)` in the first
and `S(NP, @S(VP, .))` in the second. The pinned CoreNLP inside factorizer is
important: its default outside factorizer has a separate punctuation heuristic.

The English, Chinese, and French punctuation inventories are the supplied
ones. Other SPMRL languages use the same supplied grouping algorithm with an
English/Unicode punctuation-inventory extension; German quote conventions are
explicit in `binarization/targets.py`. Frequency-learned head-rule tables are
excluded from these comparisons and from this repository.

## Tree example

![Original tree and punctuation-aware, native CoreNLP, and right-branching binary trees for The little boy likes red tomatoes.](docs/binary-trees.svg)

The constructed example uses fixed illustrative heads (`boy`, `likes`, and
`tomatoes`) for the punctuation-aware panel. The CoreNLP and right-branching
panels have the same tree shape here; their reduction-direction annotations
can still differ. Blue `@S` and `@NP` labels mark removable auxiliary nodes
(serialized as `@BIN@S` and `@BIN@NP`). POS labels are omitted for readability.
All three binary trees restore the same original n-ary tree.

## Input and output

Use your licensed/aligned resources in an external directory. No dataset is
downloaded by this code. Native files are `train.conllup`, `dev.conllup`, and
`test.conllup`, using the exact aligned CoNLL-U Plus columns
`ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC CONST:OPEN CONST:CLOSE`.
Each sentence has one `# sent_id = ...` comment. The native schema and token
alignment are checked. For a resource providing only `train5k.conllup`, its
declared training file is used without changing the split.

Imported JSONL records contain `sent_id`, `words`, `pos`, and `tree`. A tree
node has `label`, `children`, `artificial`, and optional `reduce_direction`.
Terminals are indexed from one; a POS preterminal has one integer child.
The imported `pos` values are reference preterminal labels for target
preparation. Parser training and decoding use the separately supplied, shared
Stanza predicted-POS inputs described below.
The `@BIN@` prefix is reserved for artificial nodes, which also have an explicit
flag. Labels, literal plus signs, repeated unary nodes, sentence order, token
order, sentence IDs, and split membership are preserved. Every generated target
must debinarize to exactly its original n-ary tree. No sentence is dropped.

## Binarization commands

Use Python 3.12. Pure right branching requires only the small base requirements.
Head learning additionally requires `requirements-head.txt`. CoreNLP requires
Java/Javac and your external copy of the pinned jar.

```sh
python3 -m pip install -r requirements.txt
python3 -m binarization.import_source \
  --source /path/to/aligned/french --output /path/to/source/french

python3 -m binarization.targets \
  --source /path/to/source/french --output /path/to/binary/french/right-branching \
  --language french --method right-branching
```

To prepare BERT head supervision, learn/freeze the classifier, and create
punctuation-aware binary targets:

```sh
python3 -m pip install -r requirements-head.txt
python3 -m binarization.supervision \
  --source /path/to/aligned/french --output /path/to/head-supervision/french
python3 -m binarization.bert_head \
  --prepared /path/to/head-supervision/french --output /path/to/head-model/french \
  --backbone bert-base-uncased --device cuda --seed 1111 --epochs 10 \
  --batch-size 16 --lr 2e-5 --max-length 64
python3 -m binarization.targets \
  --source /path/to/source/french --output /path/to/binary/french/bert-head \
  --language french --method bert-head \
  --checkpoint /path/to/head-model/french/bert.pt --device cuda
```

Head supervision uses a constituent's unique token whose dependency governor
lies outside its full yield. Zero or multiple exits give no supervised
head-child instance at that node; its sentence remains available for parsing.
Unary heads are deterministic and excluded from classifier training. The
classifier's inputs are categories, not words or held-out dependency heads.
The fixed output capacity and tokenization policy in the historical learner
inspect arities and label structures across splits; only training head labels
update model parameters, and development loss selects the checkpoint. Recorded
head configurations and checkpoint hashes are in `configs/frozen-heads.json`.

Native CoreNLP preparation is separate:

```sh
python3 -m binarization.native_corenlp \
  --source /path/to/source/ptb --output /path/to/binary/ptb/corenlp-head \
  --language ptb --jar /path/to/stanford-corenlp-4.6.0.jar
```

Use `--language ctb` for CTB. The Java adapter only serializes the native
result and marks auxiliary nodes; it does not change native binary branching.
Each preparation writes `READY.json` with its settings, counts, and available
source/checkpoint hashes. Existing output directories are never overwritten.

Restore any prepared binary file without importing a parser:

```sh
python3 -m binarization.restore \
  --input /path/to/binary/french/bert-head/test.binary.jsonl \
  --output /path/to/restored/french/test.trees.jsonl
python3 -m unittest discover -s tests -v
CORENLP_JAR=/path/to/stanford-corenlp-4.6.0.jar \
  python3 -m unittest discover -s tests -v
```

## Current results

See [the result summary](results/README.md), machine-readable
[test scores](results/seed-1111-test.json), and the two LaTeX result tables.
These are the completed seed-1111, ten-epoch comparison using shared frozen
Stanza predicted-POS inputs. Predictions are debinarized before scoring.
The reported greedy binary bottom-up parsers use multilingual BERT, a one-layer
BiLSTM, and an MLP action scorer, with no explicit lexical-head features.
Checkpoints are selected by lowest development action negative log-likelihood.
EVALB excludes punctuation; native jp-evalb retains it. CTB uses
`COLLINS_ch.prm`; SPMRL uses documented punctuation-excluding per-language
parameters and restored terminal deletion, rather than the unmodified
punctuation-including shared-task scorer. Evaluators also differ in root
conventions, so their gap is not a punctuation-only ablation.

Aggregate operator counts, punctuation-bearing span scores, and Berkeley
structural-error summaries are included as results. They contain no individual
prediction trees. No parser training, decoding, or model-loading entry point is
included in this repository.

The combined dependency-supervised, punctuation-aware configuration does not
lead on any of the ten treebanks. This is a result for the complete target
construction under the reported parser and budget; it does not isolate a
causal effect of punctuation grouping or establish an intrinsic head ranking.

`PROVENANCE.json` records content checksums for the unchanged supplied functions
and result files. Source files use neutral module names; the GitHub account
and commit history identify the repository owner. Reviewers should use the
anonymous link supplied in the manuscript. `MANIFEST.sha256` records the
distributed files.
