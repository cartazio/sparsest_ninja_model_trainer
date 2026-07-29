# Code Integration Handoff

- Author: Carter Schonwald
- Stamped: 2026-07-28 15:38 America/New_York
- Repository: `git@github.com:cartazio/sparsest_ninja_model_trainer.git`
- Current branch: `carter/wip/spilling_rng_seeds`
- Current commit: `65a3571c424d977713cb9a1a6745972b908fe556`

## Scope

Preserve and continue the code work. The parallel ANF, phase-encoding, and model-architecture threads belong in a separate research handoff so exploratory hypotheses cannot be mistaken for verified repository state.

## Worktree changes

### Imported code

`crates/semantic-cells/` was mechanically extracted from L4 commit:

`1759c521cd6b2b5521dca85856f5037f45a801a4`

The destination did not previously exist, so this import overwrote zero paths. All 28 imported files have canonical Git object hashes identical to their L4 source blobs. Working-tree line endings may be CRLF.

No root manifest or existing source file was changed. The crate remains standalone.

Verification:

```text
cargo test --manifest-path crates\semantic-cells\Cargo.toml --offline
110 passed; 0 failed
```

The test target was redirected into ignored `.local-cache/`. A generated `crates/semantic-cells/Cargo.lock` was removed because it was absent from the source snapshot.

Passing tests establish snapshot consistency, not independent mathematical correctness. Previously observed implementation/oracle differences remain review items:

- `unitary.rs`: implementation uses `vv.max(eps)` while the tape oracle uses `vv + eps`.
- `radial_gate.rs`: implementation uses `r.max(eps)` while the tape oracle uses `sqrt(r² + eps²)`; the tape also smooths ReLU.

### Transformer review artifacts

Two untracked draft patches exist:

- `handoffs/transformer_l4_intent_from_common_base_draft.patch`
  - `src/transformer.rs` diff from common base `d2fbc3c` to L4 `1759c52`
  - intended to expose L4's actual transformer change
- `handoffs/transformer_current_vs_l4_collision_map_draft.patch`
  - `src/transformer.rs` diff from current `65a3571` to L4 `1759c52`
  - collision map only; do not apply wholesale because it would revert current sampling/RNG work

These drafts have not yet been stamped/renamed.

## Commit-signing and provenance warning

Carter reports that Claude-authored GitHub material was told not to self-sign but did so.

Independent commit-object inspection:

| Commit | Git author/committer | Embedded `gpgsig` | Tree |
|---|---|---:|---|
| `1759c52` | Carter Schonwald `<carter@cstheory.net>` | yes | `006a334d74433b29ebe20bc7bb45405fed435458` |
| `31072df` | Claude `<noreply@anthropic.com>` | yes | `006a334d74433b29ebe20bc7bb45405fed435458` |

The commits contain the same tree but different claimed provenance. Do not infer Carter authorship, approval, or review from the Carter-labeled lineage commit or its signature. Treat code provenance as unresolved until Carter explicitly accepts individual changes.

Cryptographic signature verification is not currently configured locally: Git reports that `gpg.ssh.allowedSignersFile` must exist. The table above records only the presence of an embedded signature and literal commit metadata, not signer validity.

## Current untracked status

```text
?? crates/semantic-cells/
?? handoffs/transformer_current_vs_l4_collision_map_draft.patch
?? handoffs/transformer_l4_intent_from_common_base_draft.patch
```

This handoff and the separate research handoff will add stamped untracked files.

## Continue from here

1. Review `crates/semantic-cells/` for Carter acceptance; especially audit complex conjugation/sign conventions and the two oracle divergences before integrating it into any workspace manifest.
2. Stamp/rename the two transformer patch artifacts if Carter wants to keep them.
3. Review the common-base→L4 transformer patch with Carter and import only mutually accepted semantic cells.
4. Keep current layout/storage and RNG work as the base. Never apply the current→L4 collision patch wholesale.
5. Before committing, enumerate exact paths and obtain Carter's approval of the provenance-sensitive code.
