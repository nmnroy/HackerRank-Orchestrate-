import argparse
import sys
from pathlib import Path
# pyrefly: ignore [missing-import]
from loguru import logger

from code.config import load_config, ConfigError
from code.models import RunConfig, OutputRow
from code.pipeline.orchestrator import PipelineOrchestrator
from code.providers.gemini_vision import GeminiVisionProvider
from code.providers.groq_reasoning import GroqReasoningProvider

def parse_args(args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full pipeline on test set.")
    parser.add_argument("--claims-csv", default="dataset/claims.csv", help="Path to input claims CSV")
    parser.add_argument("--images-base-dir", default="dataset", help="Base directory for image paths")
    parser.add_argument("--output-csv", default="output.csv", help="Path to write output CSV")
    parser.add_argument("--audit-dir", default="audit", help="Directory to write audit files")
    parser.add_argument("--concurrency", default=5, type=int, help="Concurrency level")
    parser.add_argument("--cache-dir", default=".cache", help="Directory for vision cache")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing files")
    return parser.parse_args(args)

def build_orchestrator(args: argparse.Namespace) -> PipelineOrchestrator:
    config = load_config()
    run_config = RunConfig(
        concurrency=args.concurrency,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
        images_base_dir=args.images_base_dir
    )
    
    from code.providers import build_vision_provider
    from code.providers.groq_vision import GroqVisionProvider
    vision_provider = build_vision_provider(config)
    fast_reasoning_provider = GroqReasoningProvider(config, escalation=False)
    escalation_reasoning_provider = GroqReasoningProvider(config, escalation=True)
    
    fallback_vision = GroqVisionProvider(config)

    return PipelineOrchestrator(
        config=config,
        run_config=run_config,
        vision_provider=vision_provider,
        fast_reasoning_provider=fast_reasoning_provider,
        escalation_reasoning_provider=escalation_reasoning_provider,
        fallback_vision_provider=fallback_vision
    )

def generate_escalation_audit_skeleton(
    output_rows_with_escalation: list[tuple[OutputRow, bool]], 
    audit_dir: str
) -> None:
    audit_path = Path(audit_dir)
    audit_path.mkdir(parents=True, exist_ok=True)
    file_path = audit_path / "escalated_cases_review.md"
    
    escalated_cases = [r for r in output_rows_with_escalation if r[1]]
    
    lines = [
        "# Escalated Cases Manual Review",
        "",
        "| User ID | Image Paths | Predicted Claim Status | Predicted Risk Flags | Escalation Reason | Reviewer verdict (fill in: agree / disagree + note) |",
        "|---|---|---|---|---|---|"
    ]
    
    for row, is_escalated in escalated_cases:
        escalation_reason = "Triggered escalation router"
        lines.append(f"| {row.user_id} | {row.image_paths} | {row.claim_status} | {row.risk_flags} | {escalation_reason} | [Reviewer verdict] |")
        
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        
    logger.info(f"Generated escalation audit skeleton with {len(escalated_cases)} cases at {file_path}")

def main(args=None) -> int:
    parsed_args = parse_args(args)
    
    try:
        orchestrator = build_orchestrator(parsed_args)
    except ConfigError as e:
        print(f"Configuration Error: {e}", file=sys.stderr)
        return 1
        
    logger.info("Starting pipeline execution")
    summary, output_rows_with_escalation = orchestrator.run(
        claims_csv_path=parsed_args.claims_csv,
        output_csv_path=parsed_args.output_csv,
        is_sample=False
    )
    
    logger.info("Pipeline execution complete")
    
    if not parsed_args.dry_run:
        generate_escalation_audit_skeleton(output_rows_with_escalation, parsed_args.audit_dir)
        
    print(f"\n--- Final Summary ---")
    print(f"Total rows processed: {summary.total_rows}")
    print(f"Successful rows: {summary.successful_rows}")
    print(f"Failed rows: {summary.failed_rows}")
    
    escalation_rate = summary.reasoning_calls_escalated / summary.successful_rows if summary.successful_rows > 0 else 0
    print(f"Escalation rate: {escalation_rate:.1%}")
    print(f"Output CSV path: {parsed_args.output_csv}")
    print(f"Audit file path: {Path(parsed_args.audit_dir) / 'escalated_cases_review.md'}")
    print(f"---------------------\n")
    
    if summary.failed_rows > 0:
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
