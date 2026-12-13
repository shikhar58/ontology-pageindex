# ontology-pageindex

Learn a domain ontology from the section structure of many same-genre documents, then use it as a
prior for [PageIndex](https://github.com/VectifyAI/PageIndex)-style tree search, so retrieval can
jump to the right section and **abstain with calibrated confidence when a clause is absent**.

Proof of concept on public legal contracts only (CUAD and MAUD, CC BY 4.0).

## Status

| Phase | Scope | State |
| --- | --- | --- |
| P0 Setup | repo, config, LLM gateway, data, question sets, evaluator, CI | **done** |
| P1 Indexing | heading normaliser, PageIndex trees, tree checks | **done** (summaries need an API key) |
| P2 Ontology | structural ontology induction + scoring (gate G1) | stub |
| P3 Retrieval | concept mapper, retriever, verifier, abstention (gate G2) | stub |
| P4 Evaluation | vector RAG + vanilla PageIndex baselines, full results | BM25 baseline done |
| P5 Dissemination | demo, posts | not started |

Stages marked *stub* write valid outputs in the final schema so the pipeline runs end to end;
their numbers mean nothing until the phase lands.

## Quick start

```bash
pip install -r requirements.txt
./run_all.sh                       # download data, select docs, build questions, run, evaluate
LIMIT=1 SPLIT=all ./run_all.sh     # smoke run on 1 MAUD + 1 CUAD document (what CI runs)
python -m pytest -q                # unit tests, offline
```

The default LLM provider is `mock` (offline, deterministic). For real runs set `llm.provider` to
`anthropic` or `openai` in `config.yaml` and export `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

## Data

`data/download.sh` clones [CUAD](https://github.com/TheAtticusProject/cuad) and
[MAUD](https://github.com/TheAtticusProject/maud) into `data/raw/` (git-ignored).

| Corpus | Selected | Why |
| --- | --- | --- |
| MAUD merger agreements | 60 of 150 eligible | long, numbered Articles/Sections; deal-point excerpts give gold spans |
| CUAD commercial contracts | 60 of 188 eligible (>= 15k chars, >= 12 heading lines) | 41 clause labels incl. which clauses are **absent** |

Documents are split 60/20/20 by document within each corpus: `induce` (learn the ontology),
`tune` (calibrate recall and the abstention threshold), `test` (report results).

[LegalBench-RAG](https://github.com/zeroentropy-cc/legalbenchrag) is optional: its data is on
Dropbox. The question sets here are built the same way it builds its CUAD and MAUD subsets
(expert annotations traced back to character spans), directly from the source releases.

## Question sets (`questions/`, released)

| File | Count | Built from | Gold |
| --- | --- | --- | --- |
| `answerable.jsonl` | 598 (360 MAUD, 238 CUAD) | MAUD deal-point excerpts; CUAD clause answers | character spans in `data/docs/<doc_id>.txt`, plus MAUD multiple-choice answers |
| `unanswerable.jsonl` | 170 | CUAD clauses labelled absent, limited to clauses present in >= 25% of all CUAD contracts | no span: the right behaviour is to abstain |
| `cross_doc.jsonl` | 20 | "which of these contracts has clause X", over the 12 CUAD test contracts | set of matching contracts |

Checks: every answerable question has at least one gold span; every CUAD span equals the annotated
text exactly; MAUD excerpts are located with whitespace/quote-insensitive alignment
(`ontopi/spans.py`). `absence_audit.md` reviews 20 sampled absence labels: 19 consistent,
1 questionable (a "no right to sublicense" licence labelled as having no transfer restriction).

## Layout

```text
config.yaml          model, prices, paths, seeds, selection, splits (every run logs its hash)
ontopi/              shared library: config, LLM gateway, spans, datasets, schemas, runs
pipeline/            one script per stage, run in order by run_all.sh
  select_docs.py     1   select documents, assign splits
  build_questions.py 1b  question sets + absence audit
  to_markdown.py     2   heading normaliser -> markdown + offsets
  build_trees.py     3   PageIndex trees with character offsets and summaries
  check_trees.py     3b  tree integrity, navigability vs gold spans, spot check
  induce_ontology.py 4   ontology + concept index    (P2, stub)
  retrieve.py        6   ontology-guided retrieval   (P3, stub)
  baselines.py       7   BM25 now; vector RAG + PageIndex in P4
  evaluate.py        8   metrics -> results/
questions/           released question sets
tests/               unit tests
```

## Trees (P1)

PageIndex's markdown mode builds the tree from `#` heading levels, so the work is in
`ontopi/headings.py`: it finds Articles, Sections, numbered clauses, exhibits and recitals in
PDF-converted text, drops table-of-contents copies, splits headings glued mid-line, and keeps the
longest run of increasing section numbers so lists and cross-references are not mistaken for
headings. Every tree node carries character offsets into the original text.

Results on the 120 documents (`results/tree_quality.json`, `results/tree_spot_check.md`):

| Check | MAUD | CUAD |
| --- | --- | --- |
| Median nodes per document | 90.5 | 54.5 |
| Gold spans inside a node covering <= 10% of the contract | 86.1% | 85.6% |
| Median share of the contract covered by that node | 3.1% | 2.8% |
| Integrity errors (offsets, nesting, coverage) | 0 | 0 |

Spot check of 10 sampled documents against their own tables of contents: 9 correct. The miss
(maud_059) is a source-text problem: the conversion dropped most Article heading lines, which
survive only in its table of contents.

Node summaries follow PageIndex: short sections are their own summary, longer ones get an LLM
summary through the gateway. With the offline `mock` provider they fall back to the first 60 words.

## LLM gateway

Every model call goes through `ontopi.llm.LLMGateway`: disk cache keyed by a prompt hash, and one
log line per call in `logs/llm.jsonl` with stage, tokens, cost (from `llm.pricing`), latency and
cache hits. `pipeline/evaluate.py` reports usage per stage, so cost is measured the same way for
every method.

## Metrics

`hit@1`, `hit@3`, `char_recall@3`, `char_precision@3`, `abstain_rate` on answerable questions;
`false_answer_rate` on unanswerable ones; precision / recall / F1 on cross-document questions;
LLM calls, tokens and USD per question.

## Licence and attribution

Code: MIT. CUAD and MAUD are by [The Atticus Project](https://www.atticusprojectai.org/) under
CC BY 4.0; the question sets in `questions/` are derived from them under the same licence.
