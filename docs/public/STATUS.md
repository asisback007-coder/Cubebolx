# Development status and limitations

## Implemented and tested

An original Python/NumPy numerical/neural engine, small causal Transformer, bytes/BPE tokenizer, role-aware assistant targets, record-weighted microbatch updates, SGD/Adam/clipping, resumable schedules, mask-aware likelihood, checked checkpoints and bounded decoding exist. The public tests now have an explicit portable/local integration boundary; see [TESTING.md](TESTING.md).

No general `Engine` facade or optional native backend is advertised as implemented. Python remains the controller. No neural framework, pretrained weights/vocabulary or external inference substitute is used.

## Earlier local study — aggregate findings, not a public benchmark

A prior bounded development study used the unchanged local synthetic pilot: 101 train, 15 validation and 12 already-observed test records. Six arms × two seeds × 200 updates compared all-token context 32 against assistant-only contexts 32/64/128/256 and one warmup-cosine context-128 arm. Own random common weights/position prefixes and record schedules controlled the comparison; compute and total supervision were not identical.

- The all-token context-32 control won mean assistant-validation NLL: **4.117520**.
- Assistant-only masking and the tested cosine schedule were correctly implemented but did **not** improve that selection metric.
- Longer assistant context reduced initial validation cropping from 14/15 cases at 32 to 0/15 at 256, without yielding coherent answers.
- Both selected seeds had **0/12 exact greedy test-reference matches**. Exact textual matching is not semantic accuracy, and these are observed regression cases, not a fresh independent exam.
- The entire study took **146.098 seconds** in its measured two-CPU environment. This is historical evidence, not a new speed measurement or a projection to larger models.

The corpus, fitted tokenizer state, checkpoints, per-case outputs and complete logs are withheld from this public commit. These aggregate findings are therefore **not fully independently reproducible from the public checkout alone**. No new corpus training, model selection or test-set tuning was performed to prepare the PR.

The earlier empty short-prompt outputs stopped on EOS ID 2, not EOT ID 6 as older prose said. The decoder selected the permitted argmax correctly. Changing output length or sampling statistics did not demonstrate understanding.

## Not established

Useful assistant behavior; expert factual/technical reasoning; native Hindi/Kannada comprehension, writing, grammar or translation; independent domain/native benchmarks; production robustness; or superiority to any competing model. Unicode encoding/round trips are software properties, not language proficiency.

The tiny English synthetic pilot is not suitable evidence for broad from-scratch pretraining. Genuine pretraining followed by separate-corpus instruction tuning has not occurred. Public packaging and passing tests do not change those limitations.

## Approval-gated next work

New external text acquisition, qualified native/domain authoring and review, new separately versioned pretraining/instruction/evaluation corpora, major architecture/backend changes, larger training budgets, cloud transfers and dataset/weight publication need their respective review and authorization. No such approval is implied by this source-code PR.

Rust/GPU/distributed alternatives require measured feasibility and correct Python-controlled fallback/parity tests. Dense attention memory grows with context squared; small CPU runs cannot justify invented large-model time, memory, cost or quality claims. No larger model is launched merely to increase a step counter.
