# Technical Heritage Threads Corpus — Build and Audit Report

**Author:** Carter Schonwald

**Date:** 2026-07-21 (America/New_York)

**Status:** green local science corpus

## Outcome

The corpus is a byte-level collection of complete sampled discussion threads from
functional-programming, ML/Caml, compiler, and Coq/Rocq communities. The final
corpus contains 99,974,767 bytes, 54,191 messages, and 10,351 distinct thread
lineages. It is 25,252 bytes (0.025252%) below the prime target of 100,000,019
bytes because the builder stops before splitting the next whole message.

The model-visible message surface is deliberately small:

- `From`
- `To` or `Newsgroup`
- `Date`, when present
- `Subject`
- transfer-decoded `text/plain` message bytes

Message IDs, reference chains, archive coordinates, checksums, MIME metadata,
and split assignments remain in the JSONL provenance ledger. Topic renaming is
therefore visible to the model while reply lineage remains available to science
tools. Attachments and non-text MIME parts are excluded. Invalid UTF-8 is not
silently repaired: 277 messages retain their original byte sequences.

## Composition

| Channel | Messages | Threads | Model-visible bytes | Years |
|---|---:|---:|---:|---:|
| `comp.lang.functional` | 17,405 | 1,528 | 29,088,677 | 1990–2012 |
| `fa.caml` | 13,600 | 3,854 | 23,898,107 | 1998–2013 |
| `coq-club` | 10,203 | 2,165 | 20,169,913 | 1998–2022 |
| `comp.lang.ml` | 5,608 | 1,351 | 8,026,983 | 1993–2008 |
| `comp.compilers` | 7,375 | 1,453 | 14,401,616 | 1987–2013 |
| **Total** | **54,191** | **10,351** | **95,585,296** | **1987–2022** |

The remaining 4,389,471 corpus bytes are compact document delimiters.

## Split and Sampling

- Global split seed: `21be3c61563f14620bfd774d56974664`, generated from a
  system CSPRNG and recorded in the manifest.
- Train: 53,117 messages / 93,853,458 model-visible bytes.
- Validation: 538 messages / 819,616 model-visible bytes.
- Test: 536 messages / 912,222 model-visible bytes.
- Split unit: reply lineage, not message. Audit found zero lineages crossing a
  split boundary.
- Each source has a distinct recorded 128-bit CSPRNG sample seed.
- Thread sampling and ordering use separate SHA3-256 domain separators.
- Only threads with at least two retained messages are eligible.

## Integrity Evidence

`python3 scripts/audit_corpus.py data/technical_heritage_threads_v1.bin` returned
`ok: true` and checked:

- contiguous offsets covering the entire corpus;
- every per-message payload and written-chunk SHA-256;
- 54,191 unique document IDs;
- thread-disjoint train/validation/test assignment;
- only the intended model-visible envelope fields;
- all five cached source archive SHA-1 values against pinned metadata;
- zero MHonArc/Sympa archive-interface markers in model-visible bytes;
- ledger and span-index record counts against the corpus.

Nine messages contain HTML signatures. Manual byte inspection established that
all nine are source material: Haskell HTML generation, PHP/HTML examples,
Caml web/GUI discussion, or a quoted HTTP response. They are not archive chrome
and were correctly retained.

### Immutable output hashes

| Artifact | Bytes | SHA3-256 |
|---|---:|---|
| corpus | 99,974,767 | `464a662dc3c3761924027e38708e0aa8e6bfc4c2a4ccf6b6dd130ef25477e2fd` |
| provenance ledger | 89,284,194 | `90abfbeeb004c72398f2097cde9cd1d060f2b02fe0b05204a4e90053092a94ef` |
| span index | 4,809,113 | `d7dbf50c30ff4575bcf5dd5d085c8d342288ab2b0f31c143c38ec179a9667b2f` |

The corpus SHA-256 is
`fb4fe9a9dffcea412707854274e179a97854083be57537f1c44db95039f189ed`.

## Reproduction Check

The current stamped manifest owns the target byte count, split seed, and split
fractions. A manifest-default smoke rebuild, overriding only the size to
1,000,003 bytes, produced 998,530 bytes / 582 messages / 88 threads and passed
the same auditor with zero archive-interface leaks. This confirms that the
recorded build defaults are executable.

Source archives are pinned by Internet Archive item, filename, and SHA-1. The
builder downloads to `.corpus-cache/internet-archive/`, verifies before use,
samples complete lineages, and writes corpus, ledger, and span index atomically.

## Operational Paths

The immutable outputs are individually content-stamped in `data/`. Stable local
symlinks preserve the trainer/dashboard naming contract:

- `data/technical_heritage_threads_v1.bin`
- `data/technical_heritage_threads_v1.bin.sources.jsonl`
- `data/technical_heritage_threads_v1.bin.spans.tsv`

These data products are intentionally ignored by Git. The builder, auditor,
stamped manifest, and this report are the versioned reconstruction surface.
