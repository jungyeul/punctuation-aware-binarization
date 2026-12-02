# Current results

Test labeled F1 (%). Each cell is EVALB / native jp-evalb.
Seed 1111, ten complete epochs, shared frozen Stanza predicted POS,
with predictions debinarized before scoring.

| Corpus | Punct-aware binary | Native CoreNLP binary | Right-branching |
| --- | ---: | ---: | ---: |
| PTB | 94.46 / 93.79 | 94.57 / 93.89 | 94.39 / 93.88 |
| CTB | 89.34 / 89.29 | 90.51 / 90.49 | 89.76 / 89.74 |
| Basque | 90.48 / 90.04 | — | 90.97 / 90.64 |
| French | 88.56 / 86.98 | — | 88.59 / 87.04 |
| German | 88.72 / 89.90 | — | 89.51 / 90.62 |
| Hebrew | 92.45 / 92.72 | — | 92.74 / 93.06 |
| Hungarian | 94.42 / 94.55 | — | 94.52 / 94.67 |
| Korean | 88.45 / 88.42 | — | 88.63 / 88.61 |
| Polish | 95.68 / 95.73 | — | 95.70 / 95.80 |
| Swedish | 88.48 / 87.65 | — | 89.23 / 88.18 |

The dash means the native CoreNLP condition was not run for SPMRL.

`seed-1111-test.json` contains all 22 conditions, full precision/recall,
sentence counts, checkpoint epochs, scorer/parameter provenance, and hashes.
`penn-results.tex` and `spmrl-results.tex` are ready-to-use result tables.

Additional aggregate results:

- `operator-counts.json` and `.tex`: full PTB/CTB training-oracle operator distributions.
- `punctuation-slices.json` and `.tex`: support-aware constituent scores on punctuation-bearing spans.
- `berkeley-errors.json`: structural-error comparisons for all ten corpora, including common-subset coverage and unresolved-attribution counts.

EVALB uses punctuation deletion with a reference-POS mask on both scoring
exports; parser inputs and raw predictions retain predicted POS. PTB uses
`COLLINS.prm`, CTB uses `COLLINS_ch.prm`, and SPMRL uses the documented
punctuation-excluding per-language variants with terminal deletion restored.
The SPMRL scores are not the unmodified shared-task evaluation. Native
jp-evalb retains punctuation and applies its native category/root policy.
Root conventions also differ, so the two score columns do not isolate
punctuation alone. Every test sentence is retained.

These aggregate summaries are a result snapshot. Parser source, model files,
per-sentence predictions, and machine-specific run records are deliberately
outside this binarization repository.
