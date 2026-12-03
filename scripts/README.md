# Embedding artifacts

From the repository root, install the optional local-embedding dependencies and
build both catalogs:

```sh
python -m pip install -r requirements-embeddings.txt
python scripts/build_embeddings.py --device auto
```

The script uses the pinned local model and writes
`problem_type_definitions.npy`, `problem_type_examples.npy`, `errors.npy`, and
`manifest.json` under `data/embeddings/`; these generated local artifacts are
ignored by Git and can be recreated with the commands above. Each definition
and catalog example has its own row; example rows map to their
`problem_type_id` and keep their catalog order/index in the manifest.
Definition and example text are field labeled and use the `passage: ` prefix;
query text uses `query: `.
`auto` selects CUDA when available and otherwise uses CPU; pass `--device cpu`
to force CPU.
`--local-files-only` prevents model-weight downloads and requires the pinned
model to already be cached.

Existing artifacts are reused only when catalog hashes, preprocessing and model
fingerprints, row mappings, and matrix checksums all validate. Missing,
inconsistent, or stale artifacts fail with an explanation instead of being
silently replaced. After intentionally changing a catalog or the pinned
preprocessing/model version, rebuild with:

```sh
python scripts/build_embeddings.py --force
```

Problem-type artifacts from the earlier combined-document layout are rejected
as stale. The builder keeps the previous `errors.npy` bytes when its model,
source catalog, row mapping, and checksum validate. After rebuilding, check the
leave-one-example-out comparison on the pinned model:

```sh
python scripts/evaluate_problem_type_retrieval.py --device auto
```

The evaluation masks the tested example vector for its own query and removes
that example from the baseline target-label document. It reports top-1,
top-k, MRR and frequent confusion pairs for the old combined-label baseline,
max aggregation, and a balanced definition/top-3-example mean. The balanced
mean is the current default because it won on the present catalog evaluation;
re-evaluate after changing the catalog.
The old `problem_types.npy` may remain in an existing artifact directory as an
untouched legacy file; version-2 readers ignore it and use the manifest's
definition/example matrices.

## Optional problem-type cross-encoder

The local reranker
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` is pinned to revision
`1427fd652930e4ba29e8149678df786c240d8825` (Apache-2.0; Vietnamese is among
its tagged languages). Its safetensors weights are about 471 MB. Ordinary
labeling and unit tests never load or download this model. Download it
explicitly to the Hugging Face cache before requesting reranking:

```sh
python scripts/download_cross_encoder.py
```

`label_problem_type(question)` continues to use only the bi-encoder. Opt in
with `rerank=True` and a candidate count, preferably reusing one
`CrossEncoderReranker` instance:

```python
from math_distractors.labeling import CrossEncoderReranker, label_problem_type

reranker = CrossEncoderReranker(device="auto")
match = label_problem_type(
    question,
    rerank=True,
    candidate_k=15,
    reranker=reranker,
)
```

The default 15-candidate budget recalls about 89% of held-out catalog examples
in the current experiment; the exact candidate-recall/end-to-end metrics are
reported by the evaluator. `similarity` remains the bi-encoder cosine score
and `reranker_score` is separately returned. Inference is cache-only; if
weights are missing, the error points to the explicit download command. Auto
device selection falls back to CPU when CUDA is unavailable.

Run the end-to-end leakage-safe candidate and reranker evaluation after
downloading the model:

```sh
python scripts/evaluate_cross_encoder_reranker.py --device auto
```

The held-out query's exact example is masked from its bi-encoder candidate
scores and removed from the gold label's reranker text, while sibling examples
remain indexed.

On the current 456-example/198-label Vietnamese catalog (local CUDA model,
leave-one-example-out), reranking did not improve the bi-encoder, so it remains
opt-in:

| Candidate K | Recall@K | Reranked top-1 | Reranked top-5 | Reranked MRR |
|---:|---:|---:|---:|---:|
| Bi-encoder only | — | 0.5066 | 0.7807 | 0.6280 |
| 5 | 0.7807 | 0.3794 | 0.7807 | 0.5374 |
| 7 | 0.8180 | 0.3509 | 0.7851 | 0.5202 |
| 10 | 0.8487 | 0.3399 | 0.7412 | 0.5102 |
| 15 | 0.8925 | 0.3333 | 0.7215 | 0.5037 |
| 20 | 0.9101 | 0.3268 | 0.7105 | 0.4944 |
