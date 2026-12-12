# Test profiles and public release checks

## Portable profile — available in this checkout

Install the package and development dependencies as shown in the [README](../../README.md), set BLAS/OMP/MKL threads to one, then run:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider
```

This exercises numerical contracts, derivatives, Transformer causality, masking, accumulation, scheduling, checkpoint corruption/resume, generation, tokenization, pure data transformations and mocked collection behavior using original software fixtures. It makes no external corpus download and does not train another corpus model. Small fixture optimizer updates are normal unit tests, not a reported research experiment.

The worker lifecycle fixture now fits its own deterministic alphabet-pair tokenizer instead of reading the private pilot's learned tokenizer report. Six pure adapter checks are independent of the real-source adapter class. No original integration assertion or numerical tolerance was removed or weakened.

The default profile explicitly reports **20 local-pilot tests as deselected**. These were not executed and must not be counted as passed. This is a deliberate coverage boundary, not a claim that the public checkout reproduces private-data integration or model-quality results.

## Owner-local integration profile

Only an owner with the preserved local artifacts can run:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --local-pilot
```

This includes all portable tests and:

| Local integration group | Tests |
|---|---:|
| Real-source adapter/provenance fidelity | 5 |
| Pilot pipeline, caching, quarantine and partition invariants | 12 |
| Pinned loader and tampering checks | 2 |
| Original experiment data preflight | 1 |
| **Total** | **20** |

The explicit option fails before collection if `data/manifests/output_inventory.json` is absent. This initial presence check is only a selection prerequisite: the integration code still validates the actual pinned hashes and policies. Passing an empty or forged inventory is not approval or a bypass. No data is automatically acquired, generated or substituted.

The profile implementation is itself tested in isolated pytest subprocesses: default deselection, absent-artifact rejection, opt-in inclusion, and propagation of a failing opted-in integration check. The public profile does not silently turn a failing integration test into a pass.

## Executed evidence

[verification.json](verification.json) records actual commands, exit codes, stdout, package versions, source identities and the separately executed public-export and full-local outcomes. Historical experiments and this publication verification remain separate. Do not infer unexecuted platforms, performance comparisons, scientific capability or independent language evaluation from these software checks.

The public candidate is exported from the exact Git index and tested in an isolated environment with no data tree, checkpoint archive or private report. Its README links and staged file allowlist are checked. Public data absence must cause the local-only profile to reject, not download a replacement corpus.

## Safe publication

Use an explicit source/test/configuration/documentation allowlist. The owner workspace can also contain untracked local artifacts that must not be staged. Inspect `git diff --cached --name-only` and the complete staged diff; never use broad `git add .` on that workspace.

Do not include the local `data/`, `local_snapshots/`, historical per-example reports, source/log ZIPs, learned tokenizer JSON or private release-preparation evidence. Do not assign a new blanket content/model license. Source-only publication does not clear those artifacts for redistribution.

Build products and test environments belong under ignored `artifacts/` or `.venv/`; keep them out of the commit. The study coordinator writes fixed report paths, so any later authorized reproduction must preserve earlier evidence and use an isolated workspace. A new output directory alone does not protect consolidated summaries.
