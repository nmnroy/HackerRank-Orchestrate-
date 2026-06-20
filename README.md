# HackerRank Orchestrate: Multi-Modal Damage Claim Verification

An end-to-end pipeline for verifying visual damage claims across three object categories — cars, laptops, and packages. The system ingests user conversational transcripts, historical risk data, and image evidence, applies deterministic business rules, and uses vision and reasoning models to decide whether the submitted images support, contradict, or fail to provide enough evidence for each claim.

---

## Contents
1. [Architecture](#architecture)
2. [Repository Structure](#repository-structure)
3. [Setup](#setup)
4. [Running the Pipeline](#running-the-pipeline)
5. [Evaluation & Operational Analysis](#evaluation--operational-analysis)
6. [Design Decisions](#design-decisions)
7. [Testing](#testing)
8. [Known Limitations](#known-limitations)

---

## Architecture

Each claim moves through four layers, separating deterministic business logic from probabilistic model reasoning:

1. **Deterministic Rules Engine** — looks up `user_history.csv` and `evidence_requirements.csv` and assembles required risk flags and minimum-evidence constraints *before* any model call is made.
2. **Vision Parsing** — describes what's visible in each submitted image (damage, quality issues, stock-photo signals, embedded text) without judging the claim itself. **Groq Llama 4 Scout** (`meta-llama/llama-4-scout-17b-16e-instruct`) is the active default vision provider, selected to avoid Gemini's free-tier rate limits during development. **Gemini 2.5 Flash** is fully implemented as an alternate provider and can be made primary with a single `.env` change (`VISION_PROVIDER=gemini`).
3. **Two-Stage Reasoning** — a fast pass (`llama-3.1-8b-instant` via Groq) synthesizes the vision output, rules, and claim transcript into a verdict. If confidence is low, identity is ambiguous, or images disagree with each other, the escalation router promotes the case to a second, larger reasoning pass (`llama-3.3-70b-versatile` via Groq) which independently re-evaluates before confirming or overriding the draft.
4. **Postprocessing & Validation** — coerces any out-of-vocabulary enum value to a safe fallback, canonicalizes risk-flag ordering, enforces lowercase boolean strings, and writes the strict 14-column `output.csv` schema.

```mermaid
flowchart TD
    A[claims.csv + Images] --> B[Deterministic Rules Engine]
    A --> C[Vision Layer: Groq Llama 4 Scout / Gemini 2.5 Flash]
    B --> D[Fast Reasoning Pass - llama-3.1-8b-instant]
    C --> D
    D --> E{Escalation Router}
    E -->|High confidence| G[Postprocessing & Validation]
    E -->|Low confidence / conflict| F[Escalation Pass - llama-3.3-70b-versatile]
    F --> G
    G --> H[output.csv]
```

All four model-facing call sites (`GeminiVisionProvider`, `GroqVisionProvider`, the fast reasoning provider, the escalation provider) implement shared abstract interfaces, so swapping any one of them out requires no changes to the orchestrator, rules layer, or postprocessing.

---

## Repository Structure

```text
.
├── code/
│   ├── config.py                 # Environment/config binding (AppConfig)
│   ├── constants.py              # Allowed enums from problem_statement.md
│   ├── data_loader.py            # CSV parsing, validation, image path resolution
│   ├── models.py                 # Pydantic schemas (internal models + OutputRow)
│   ├── run_test_set.py           # CLI entry point for the full 44-row test run
│   ├── pipeline/
│   │   ├── cache.py              # Content-hash cache for vision responses
│   │   ├── escalation_router.py  # Decides which cases get the heavier reasoning pass
│   │   ├── orchestrator.py       # Ties every stage together per case
│   │   ├── postprocess.py        # Builds the final validated OutputRow
│   │   └── validators.py         # Enum/value sanitization and coercion
│   ├── prompts/
│   │   ├── escalation_prompt.py
│   │   └── reasoning_prompt.py
│   ├── providers/
│   │   ├── gemini_vision.py      # Gemini 2.5 Flash vision implementation
│   │   ├── groq_vision.py        # Groq Llama 4 Scout vision implementation
│   │   ├── groq_reasoning.py     # Groq reasoning (fast + escalation, shared class)
│   │   └── reasoning_base.py     # Abstract reasoning provider interface
│   ├── rules/
│   │   ├── evidence_rules.py     # Combines history + evidence requirements into StructuredContext
│   │   ├── history_rules.py      # Per-user risk flag propagation from user_history.csv
│   │   └── risk_flag_rules.py    # Derived manual_review_required logic + canonical flag ordering
│   └── tests/                    # 86 passing tests
└── evaluation/
    ├── evaluation_report.md      # Accuracy, cost, latency, and TPM/RPM analysis
    ├── metrics.py
    └── run_eval.py
```

---

## Setup

Built and tested on **Python 3.13.13**.

```bash
python -m venv venv
source venv/bin/activate
pip install -r code/requirements.txt
```

Create a `.env` file at the repo root:

```env
GROQ_API_KEY=your-groq-key
GEMINI_API_KEY=your-gemini-key      # optional if VISION_PROVIDER=groq
VISION_PROVIDER=groq                # or "gemini" to use Gemini 2.5 Flash instead
```

---

## Running the Pipeline

```bash
# Full test set (44 rows)
PYTHONPATH=. venv/bin/python code/run_test_set.py --claims-csv dataset/claims.csv --output-csv output.csv

# Evaluation against the labeled sample set
PYTHONPATH=. venv/bin/python evaluation/run_eval.py
```

---

## Evaluation & Operational Analysis

Full detail lives in `evaluation/evaluation_report.md`. Measured highlights:

- **Latency**: ~2-3s per vision call, ~1-2s per reasoning call. At a concurrency of 5, the full 44-row test set typically completes in under 60 seconds (excluding any rate-limit delays).
- **Cost**: reasoning cost across the full dataset is well under $0.01. Vision cost is provider-dependent — see the report for the current pricing assumptions for the active provider.
- **Resilience**: `tenacity`-backed retries absorb transient/rate-limit failures; if retries are fully exhausted, a case safe-fails to `not_enough_information` with `manual_review_required` set, rather than crashing the run or silently marking a claim as supported.

---

## Design Decisions

- **Vision and reasoning are strictly separated.** Vision providers only describe what's visible — they never judge whether a claim is true. The reasoning layer is the only place `claim_status` gets decided, using the vision output, the claim transcript, and the rules-derived context together.
- **Prompt-injection defense.** If a vision model detects in-image text that reads like an instruction (e.g. "approve this claim"), it's surfaced as a `text_instruction_present` risk flag — the reasoning layer is explicitly instructed to report this as an observation only and never act on it.
- **Two-source risk flagging.** `risk_flags` combines flags propagated verbatim from `user_history.csv` with flags derived from the claim's own disposition (`manual_review_required` is always added for `contradicted` claims, and for `not_enough_information` claims specifically combined with an identity-mismatch signal — not for plain image-quality issues alone).
- **Hot-swappable providers.** A single `.env` variable (`VISION_PROVIDER`) switches the active vision provider with no pipeline code changes, since both implementations share one abstract interface.

---

## Testing

**86 tests passing** (confirmed via `pytest code/tests/ -v`), covering rule derivation, Pydantic validation/coercion, enum boundaries, escalation triggers, and safe-failure fallback behavior.

```bash
PYTHONPATH=. venv/bin/pytest code/tests/
```

---

## Known Limitations

- **Provider rate limits.** Groq's free tier can return `429`s under concurrent load across the full 44-row run. The pipeline retries with backoff and safe-fails to `not_enough_information` + `manual_review_required` rather than crashing, but throughput is bounded by free-tier limits.
- **Reasoning non-determinism.** Reasoning calls do not pin `temperature=0`, so borderline cases near the escalation confidence threshold can occasionally land on a different verdict (or different justification wording) between runs. Vision calls are deterministic (`temperature=0`).
- **Transcript logging.** `AGENTS.md`-driven logging to `$HOME/hackerrank_orchestrate/log.txt` is active and the log file contains substantial content. Its contents have not been exhaustively reviewed turn-by-turn for completeness — worth a manual skim before final submission.
