# Damage Claim Review System

This repository provides a multi-modal evaluation system for damage claims. It processes user claims, object images, and user history to output a structured prediction indicating whether a claim is supported, contradicted, or needs more information.

## Installation

Create a virtual environment and install dependencies:

```bash
python3.13 -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
pip install -r requirements.txt
```

## Configuration

Set up your API keys by creating a `.env` file in the `code/` directory (or setting them in your environment variables):

```env
GEMINI_API_KEY=your_gemini_key_here
GROQ_API_KEY=your_groq_key_here
```

## Testing

Run tests via pytest from within the `code/` directory:

```bash
pytest tests/ -v
```

## Running the full pipeline

To run a dry-run of the full pipeline on the sample claims dataset (requires valid credentials in your `.env` file):

```bash
python -c "
from code.config import load_config
from code.models import RunConfig
from code.pipeline.orchestrator import PipelineOrchestrator
from code.providers.gemini_vision import GeminiVisionProvider
from code.providers.groq_reasoning import GroqFastReasoningProvider, GroqEscalationReasoningProvider

config = load_config()
run_config = RunConfig(dry_run=True)

orchestrator = PipelineOrchestrator(
    config=config,
    run_config=run_config,
    vision_provider=GeminiVisionProvider(config),
    fast_reasoning_provider=GroqFastReasoningProvider(config),
    escalation_reasoning_provider=GroqEscalationReasoningProvider(config)
)

summary = orchestrator.run('dataset/sample_claims.csv', is_sample=True)
"
```

## Submission Instructions

When preparing your `code.zip` file for final submission, ensure that you include **both** the `code/` folder and the top-level `evaluation/` folder. The `evaluation/` folder contains your `evaluation_report.md` and `sample_predictions.csv`, which are strictly required deliverables per the competition brief.
