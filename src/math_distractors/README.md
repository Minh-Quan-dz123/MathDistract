# Labeling API

The generation side (`call_api_and_prompt/`) is described in
[`docs/generation_design.md`](../../docs/generation_design.md).

## Data contract with the generation side

`models.py` (generation) and `validation.py` / `__main__.py` (result
processing) exchange the record described in
[`docs/data_contract.md`](../../docs/data_contract.md). In short: the generator
returns one flat branch per injected error with `steps`, `correct_step`,
`wrong_step`, `final_answer` and a single `error_id`; the result side rejects
branches whose `final_answer` equals the correct answer or another branch, then
scores and ranks the rest. No error cascading, no threshold beyond the
labeler's own.

`math_distractors.labeling` exposes two local top-1 labelers:

```python
from math_distractors.labeling import label_error, label_problem_type

problem_match = label_problem_type(question)
error_match = label_error(
    incorrect_step,
    context=question,
    problem_type_id=problem_match.label_id,
)
```

Each call returns `LabelMatch(label_id, similarity)`. Problem-type retrieval
indexes a separate field-labeled definition vector and one field-labeled vector
for every catalog example, all mapped to their owning `problem_type_id`. The
default `aggregation="balanced_top_k_mean"` gives the definition a 50% weight
and averages the best three example similarities for the other 50%;
`aggregation="max"` selects the highest cosine similarity among all vectors.
The balanced strategy caps example-count influence across labels and performed
better on the current leave-one-example-out evaluation; rerun the documented
comparison after meaningful catalog changes.
The default labeler returns the best candidate without a reject threshold.
When `problem_type_id` is provided, error candidates are restricted to their
`applicable_problem_type_ids`.

Problem-type reranking is optional and local. Install the same optional
embedding dependencies, explicitly download the pinned multilingual model, and
then opt in per call:

```sh
python scripts/download_cross_encoder.py
```

```python
from math_distractors.labeling import CrossEncoderReranker, label_problem_type

reranker = CrossEncoderReranker(device="auto")
match = label_problem_type(
    question,
    rerank=True,
    candidate_k=15,
    reranker=reranker,
)
print(match.label_id, match.similarity, match.reranker_score)
```

The reranker is `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` pinned to
`1427fd652930e4ba29e8149678df786c240d8825` (Apache-2.0, multilingual mMARCO
including Vietnamese). It only loads weights from the local Hugging Face
cache; ordinary labeler calls and tests do not download or load this second
model. Explicit reranking without cached weights raises an actionable error.
`device="auto"` selects CUDA when available and otherwise CPU. `candidate_k`
must be between 1 and the number of labels. `LabelMatch.similarity` remains
the bi-encoder cosine score; `reranker_score` is the cross-encoder relevance
score and is `None` when reranking is not requested. Candidate ranking ties
remain stable in catalog order.

To compare candidate recall and end-to-end reranking quality without leaking
held-out examples:

```sh
python scripts/evaluate_cross_encoder_reranker.py --device auto
```

The evaluation masks the tested example vector from candidate generation and
removes it from the gold label's cross-encoder candidate text. The candidate
texts of other labels and sibling examples remain available.
In the current experiment, K=15 recalled 89.3% of gold labels, but reranking
scored top-1/top-5/MRR at 0.3333/0.7215/0.5037 versus the bi-encoder's
0.5066/0.7807/0.6280. Therefore reranking remains opt-in and should not be
treated as an improvement for this catalog without further evaluation.

The default artifacts live in `data/embeddings/`: all three NumPy matrices and
`manifest.json` must be present and match the current label catalogs,
preprocessing fingerprint, and pinned model revision. Missing or stale
artifacts are errors; create or refresh them using the instructions in
[`scripts/README.md`](../../scripts/README.md). Query embeddings run locally;
the first use may download the pinned model weights, but query and catalog text
are not sent to an embedding API. A layout or preprocessing version change
makes prior artifacts stale; rebuild explicitly with `--force`. The builder
preserves the existing error-label matrix when its source, model and checksum
still validate.

## Distractor scoring

`math_distractors.scoring.ProbabilityScorer` loads the generated probability
tables once and scores a labeled `error_id` for a `problem_type_id` and
`dataset_id`. Score 1 is the topic-specific
`error_count / wrong_attempt_count` from `topic_error_probabilities.csv`,
looked up by `(dataset_id, problem_type_id, error_id)`. Score 2 is the general
`error_count / wrong_attempt_count` from `general_error_probabilities.csv`,
looked up by `(dataset_id, error_id)`. The two values remain separate; there is
no weighted sum or per-student personalization.

An unseen error receives 0 only when the corresponding dataset and, for score
1, problem-type statistics group exists. A missing group raises
`StatsUnavailableError`. Use `(error_id, distractor)` pairs with
`score_distractors` or `score_and_rank_distractors`; the resulting
`ScoredDistractor` retains the original item and both scores. Ranking is by
score 1 descending, then score 2 descending as a tie-breaker, and exact ties
retain their input order:

```python
from math_distractors.scoring import ProbabilityScorer, score_and_rank_distractors

scorer = ProbabilityScorer()
ranked = score_and_rank_distractors(
    [("LAMTRONSAIHANG", distractor_a), ("LAMTRONSAIQUYTAC", distractor_b)],
    problem_type_id="LAMTRONSOTHAPPHAN",
    dataset_id="THCS_X_GIALAP",
    scorer=scorer,
)
```

The score tables are read from `data/maindata/` at the repository root and are
validated for headers, counts, denominators, duplicate keys, and probability
consistency before scoring.
