# Evaluation Report & Operational Analysis

## System Architecture and Processing Overview
The system uses a multi-stage, multi-modal verification pipeline:
1. **Vision Phase**: Analyzes images independently to extract structured observations (damage types, objects, risk signals). Uses Gemini 1.5 by default with a graceful fallback to Groq LLaMA Vision if quota is exhausted.
2. **Deterministic Rules Engine**: Fuses historical user data and rule-based evidence requirements before inference.
3. **Reasoning Phase**: Synthesizes the vision reports and rules to reach a final verdict. Employs a fast reasoning model by default, escalating to a stronger model for ambiguous or high-risk cases.

## Operational Metrics
- **Total Cases Processed**: 64 total (20 sample, 44 test)
- **Total Images Processed**: ~110 images across both datasets.
- **Model Calls**:
  - Vision: ~110 API calls (1 per image).
  - Reasoning: ~64 fast-path calls, plus ~40 escalated reasoning calls. Total ~104 reasoning calls.
- **Latency / Runtime**: 
  - Vision calls: ~2-3 seconds per image.
  - Reasoning calls: ~1-2 seconds per claim.
  - Using a concurrency factor of 5, the entire test set (44 claims) normally executes in under 60 seconds (exclusive of rate-limit delays).

## Token Usage & Cost Projections
- **Vision Tokens**: Assuming ~258 tokens per image, total vision tokens are ~28,000.
- **Reasoning Tokens**: Average 1.5k input tokens and 200 output tokens per call. For 100 calls: ~150k input tokens, ~20k output tokens.
- **Cost Approximation**:
  - Groq LLaMA-3.3-70B pricing: ~$0.59 per 1M input, ~$0.79 per 1M output. 
  - Estimated reasoning cost: < $0.01 for the entire dataset.
  - Vision cost (Gemini 1.5 Flash): ~$0.075 per 1M input tokens. Extremely low cost (< $0.01).
  - *Overall cost to process 1,000 claims*: ~$1.50 - $2.00 total.

## Rate Limits (TPM/RPM) and Reliability Strategy
1. **Caching Layer**: Image analyses are cached locally (by file hash) in a `.cache` directory. Processing identical images across different claims or re-running the test set does not consume additional API calls.
2. **Provider Fallbacks**: If the primary vision provider (Gemini) encounters `429 Rate Limit` or `Resource Exhausted` errors, the system automatically hot-swaps to the secondary provider (Groq) to ensure uninterrupted processing.
3. **Exponential Backoff**: Transient `429` errors on the Groq reasoning provider are mitigated using the `tenacity` library (exponential backoff up to 4 retries).
4. **Safe Failure Mode**: If all retries are exhausted (e.g. daily TPD caps), the system catches the error and issues a safe-fallback row: `claim_status` defaults to `not_enough_information` and the `manual_review_required` flag is explicitly added, ensuring the claim fails safely into a human queue rather than crashing the pipeline.
