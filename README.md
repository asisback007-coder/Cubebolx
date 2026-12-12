# Cubebolx

**An experimental, original Python/NumPy language-model engine—not a capable assistant.**

Python owns the architecture, manual forward/backpropagation, tokenizer, data
contracts, training, evaluation, generation and checkpointing. NumPy supplies the
CPU array operations. No neural framework, pretrained model/vocabulary, external
inference API or Rust backend is used.

This public source delivery contains **code, tests, configurations and reviewed
documentation**. It does **not** publish the local pilot dataset, trained
checkpoints, learned tokenizer state, per-example results or compressed run logs.
Those artifacts have not been cleared for public redistribution.

## Install and test

Verified environment: CPython 3.11.2, NumPy 2.4.6, pytest 9.2.0.

```bash
python -m venv .venv
.venv/bin/python -m pip install --index-url https://pypi.org/simple -e '.[dev]' 'numpy==2.4.6' 'pytest==9.2.0'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m pytest -q -p no:cacheprovider
```

The default **portable profile** runs without private data. It explicitly reports
20 local-pilot integration tests as **deselected**, not passed or silently skipped.
Those unchanged integration assertions can also be run by an owner who already
has the preserved, approved local artifacts:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --local-pilot
```

`--local-pilot` fails before collection when its inventory is absent. It does not
download or fabricate data and does not authorize training. The portable tests use
original software fixtures, including their own deterministic test tokenizer.
See [test profiles and release verification](docs/public/TESTING.md).

## What is implemented

- Validated float32/float64 numerical operations and explicit neural derivatives.
- Owned parameters, state/lifecycle checks, embeddings, LayerNorm, causal attention
  and a small pre-LN decoder Transformer.
- Own UTF-8 bytes and deterministic byte-BPE tokenization; no pretrained vocabulary.
- Record-bounded windows, assistant-only target masks and token-weighted
  microbatch accumulation.
- SGD/Adam, global gradient clipping, constant/warmup-cosine schedules and
  token-weighted likelihood evaluation.
- Immutable JSON+NPY checkpoints with checked identities, optimizer/RNG state and
  exact same-environment resume tests; no pickle loading.
- Bounded greedy/temperature/top-k/top-p generation with explicit stopping,
  context-cropping and byte-decoding behavior.

Runtime code is under `python/ai_engine/`. `tools/improvement/` holds the bounded
study harness; `tools/data_prep/` holds the local data-processing tools. A wheel
installs the `ai_engine` library; repository tools/configurations require a checkout.

The following command only displays the fixed experiment plan:

```bash
.venv/bin/python -m tools.improvement.study
```

Actual corpus runs require unavailable local artifacts, explicit authorization
and a new ignored runtime directory. Do not run collection or training merely
because a configuration is included. The study coordinator writes fixed report
paths: preserve prior evidence before any separately approved reproduction.

## What the results do—and do not—show

Earlier bounded local experiments demonstrated numerical learning and checkpoint
recovery, **not useful answers**. The all-token context-32 control beat the tested
assistant-only and cosine interventions. Longer context reduced cropping without
producing coherent responses. Neither selected seed exactly matched any of its
12 test references; exact match is not a certified semantic-accuracy score.

Unicode round trips do not establish Hindi/Kannada proficiency. There is no
independent native-language/domain benchmark or supported competitor superiority
claim. See [development status and limits](docs/public/STATUS.md).

## Documentation

- [Implementation contracts](docs/public/IMPLEMENTATION.md)
- [Test profiles and release verification](docs/public/TESTING.md)
- [Development status and limits](docs/public/STATUS.md)
- [Executed verification evidence](docs/public/verification.json)

## Preservation and publication boundary

The owner workspace retains its original local data, held drafts, snapshots and
historical reports separately from this public commit. These may remain visible
as **untracked files**; never stage the entire workspace with `git add .`. Use an
explicit code/documentation allowlist and inspect the staged diff before pushing.

No blanket dataset/model license or new public software license is invented here.
Public repository visibility alone is not an open-source reuse license. New data
collection, major architecture/backend changes, expanded training and artifact
publication still require their respective review and approval.
