# Implementation contracts

This describes the bounded implemented library, not every historical design ambition. Source files are original Python/NumPy; no external model, tokenizer vocabulary or automatic-differentiation framework is substituted.

## Numerical and neural engine

`ai_engine.math.ops` validates native float32/float64 NumPy arrays and implements matrix/vector arithmetic, broadcasting, reductions, stable activation functions and gradient reduction. Owned outputs avoid accidental aliasing. Neural operations require finite inputs/results; extreme stable reductions use float64 work where appropriate. Unsupported dtypes/shapes fail rather than silently changing the contract.

`Parameter` owns values and accumulated gradients. Assignment invalidates derivatives of the old value. Modules allow one pending training-forward cache; evaluation cannot interrupt a pending backward. Failure/reset behavior, stale gradients, ownership and attempted updates with incomplete computation are tested. This is explicit manual differentiation, not a general computation graph; shared/tied weights, reentrant/concurrent forwards and arbitrary graphs are unsupported.

The decoder uses token embeddings, learned absolute positions, pre-LayerNorm causal self-attention, residuals, a ReLU feed-forward block, final normalization and an untied output head. All initialization comes from an owned RNG. Causality, multi-block computation, float32/float64 behavior and finite-difference derivatives are tested. The larger-context fixtures cover 32, 64, 128 and 256 positions.

## Tokenization and targets

The tokenizer starts from 256 UTF-8 byte IDs plus seven structural IDs: PAD=0, BOS=1, EOS=2, SYSTEM=3, USER=4, ASSISTANT=5, EOT=6. BPE fits adjacent-byte merges on explicitly supplied train text only. Plain text never injects roles through marker-looking strings. No Unicode normalization occurs inside the tokenizer; exact Unicode/byte round trips and malformed-state rejection are tested.

A conversation is framed with BOS, explicit role/content/EOT turns and final EOS. The all-token objective remains the default. Assistant-only targets score assistant content and its EOT, excluding user/system text, roles, final EOS and padding. The mask shifts with next-token labels. User context still participates in attention and may receive indirect gradients; a zero loss mask is not an attention or stop-gradient mask.

Windows never cross records. Right padding and causal attention prevent scored positions seeing future padding. Long records still lose earlier-window context. Zero-target windows are omitted, and evaluation counts actual scored mask bits.

## Training, schedules and evaluation

For microbatch j containing n_j scored targets, `Trainer.step_batches` accumulates

`sum_j (n_j / total_targets) * gradient(mean_loss_j)`.

It then clips once and performs one optimizer update. This avoids giving short microbatches excessive weight. A failed later microbatch cannot apply a partial parameter update. SGD and Adam validate proposed values/state before applying updates. Adam is not AdamW; no hidden decay is added.

Schedules map completed optimizer steps to the next rate. The base optimizer configuration remains stable, and schedule configuration participates in checkpoint identity. Interrupted/uninterrupted constant and scheduled fixture runs are tested. Logs expose loss, target counts, norms, clipping, rates and updates; these are diagnostics, not guarantees against every failure.

Likelihood is token-weighted negative log likelihood/perplexity under a specified tokenizer, context and mask. Different objective masks cannot be ranked by incomparable losses. Category likelihood is not subject accuracy. The study harness freezes validation selection before eligible test diagnostics; its configuration is a bounded local protocol, not authorization to repeat a search.

## Persistence and decoding

Checkpoints are immutable local ZIP_STORED containers holding finite JSON plus NPY arrays, never pickle. Model/configuration/data/tokenizer identities, array headers/hashes/shapes/dtypes, optimizer state, progress and PCG64 RNG are checked before restoration. Tests cover corruption, forged headers/object arrays, failed writes, wrong object identity, resume equivalence and protecting the best checkpoint from worse scores.

Checksums detect corruption, not trusted authorship. This is a single-writer local format, not a distributed transaction system or malicious-storage security guarantee. Full runtime directories and local model exports are not included in this public source delivery.

Generation performs a full forward per token, without a KV cache. Temperature and optional top-k/top-p sampling use an explicit RNG. Nucleus filtering includes the threshold-crossing token and has stable token-ID ties; p=1 preserves the prior seeded path. EOS/EOT stopping, maximum lengths and cropping are explicit. Oldest context is cropped and absolute positions restart; this is not durable conversation memory. Arbitrary generated bytes can be invalid UTF-8, so display replacement must be labeled.

## Scope limits

Dense CPU arrays only. No implemented Rust/PyO3 backend, GPU/distributed training, mixed precision, flash attention, weight tying, dropout or production-serving layer. NumPy remains the working implementation; an unavailable native backend is not a passing parity benchmark. Software tests establish bounded contracts, not useful language, verified facts or native-language ability.
