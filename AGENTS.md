# Repository scope

Keep this repository focused on reversible binarization, dependency-supervised
head learning, exact preparation settings, small validation tests, and aggregate
reported results. Do not add parser implementations, parser checkpoints, raw
predictions, datasets, POS models, or machine-specific execution records.

Only BERT-head uses the supplied Zeyao punctuation-aware process. Preserve its
original functions and source checksums. PTB and CTB rule baselines use native
CoreNLP 4.6.0 head finders and native inside-factor TreeBinarizer. Right branching
uses NLTK without head inference or punctuation grouping. Do not add the unused
frequency-learned rule baseline.

Preserve original labels, unary multiplicities, token order, sentence IDs,
and corpus splits. Require exact recovery of each original n-ary tree.
Use sentence case for headings. Keep datasets and models in external paths.
