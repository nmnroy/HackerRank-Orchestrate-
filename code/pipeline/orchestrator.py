import concurrent.futures
from pathlib import Path
from typing import Protocol, Any
# pyrefly: ignore [missing-import]
from loguru import logger

from code.config import AppConfig
from code.models import (
    RunConfig, RunSummary, ClaimRow, OutputRow, ReasoningInput, 
    VisionReport, ClaimDecision, parse_image_paths
)
from code.pipeline.cache import VisionCache
from code.pipeline.escalation_router import evaluate_escalation, apply_escalation_decision
from code.pipeline.postprocess import build_output_row, write_output_csv
from code.rules.evidence_rules import build_structured_context
from code.data_loader import load_claims, load_sample_claims, load_user_history, load_evidence_requirements
from code.providers.reasoning_base import ReasoningProvider
from typing import Protocol, Optional

class VisionProvider(Protocol):
    def analyze_image(self, image_path: str | Path, claim_object: str, hint_part: str | None = None) -> VisionReport:
        ...


class PipelineOrchestrator:
    def __init__(
        self,
        config: AppConfig,
        run_config: RunConfig,
        vision_provider: VisionProvider,
        fast_reasoning_provider: ReasoningProvider,
        escalation_reasoning_provider: ReasoningProvider,
        fallback_vision_provider: Optional[VisionProvider] = None
    ):
        self.config = config
        self.run_config = run_config
        self.vision_provider = vision_provider
        self.fast_reasoning_provider = fast_reasoning_provider
        self.escalation_reasoning_provider = escalation_reasoning_provider
        self.fallback_vision_provider = fallback_vision_provider
        self.vision_cache = VisionCache(Path(run_config.cache_dir))

    def process_single_case(
        self, 
        claim_row: ClaimRow, 
        history_lookup: dict,
        requirements: list
    ) -> tuple[OutputRow, dict]:
        stats = {
            "vision_cache_hits": 0,
            "vision_cache_misses": 0,
            "escalated": False,
            "validation_issue_count": 0
        }
        
        try:
            # 1. Vision cache lookup or API call
            vision_reports = []
            for path in claim_row.image_paths:
                image_path = Path(self.run_config.images_base_dir) / path
                vision_report = self.vision_cache.get(image_path, claim_row.claim_object, None)
                if vision_report:
                    stats["vision_cache_hits"] += 1
                else:
                    try:
                        vision_report = self.vision_provider.analyze_image(image_path, claim_row.claim_object, None)
                    except Exception as e:
                        if self.fallback_vision_provider:
                            logger.warning(f"Primary vision provider failed ({e}), using fallback for {image_path}")
                            vision_report = self.fallback_vision_provider.analyze_image(image_path, claim_row.claim_object, None)
                        else:
                            raise
                    
                    self.vision_cache.set(image_path, claim_row.claim_object, None, vision_report)
                    stats["vision_cache_misses"] += 1
                vision_reports.append(vision_report)
            
            # 2. Build StructuredContext
            structured_context = build_structured_context(
                user_id=claim_row.user_id,
                claim_object=claim_row.claim_object,
                history_lookup=history_lookup,
                all_requirements=requirements
            )
            
            # 3. Build ReasoningInput
            reasoning_input = ReasoningInput(
                claim_object=claim_row.claim_object,
                user_claim=claim_row.user_claim,
                vision_reports=vision_reports,
                structured_context=structured_context,
                draft_decision=None
            )
            
            # 4. Call fast reasoning provider
            draft_decision = self.fast_reasoning_provider.decide(reasoning_input)
            
            # 5. Evaluate escalation
            escalation_decision = evaluate_escalation(draft_decision, vision_reports)
            
            # 6. Escalation logic
            if escalation_decision.should_escalate:
                stats["escalated"] = True
                escalation_input = ReasoningInput(
                    claim_object=claim_row.claim_object,
                    user_claim=claim_row.user_claim,
                    vision_reports=vision_reports,
                    structured_context=structured_context,
                    draft_decision=draft_decision
                )
                final_decision = self.escalation_reasoning_provider.decide(escalation_input)
            else:
                final_decision = draft_decision
                
            # 7. Apply escalation decision logic
            final_decision = apply_escalation_decision(final_decision, escalation_decision)
            
            # 8. Build output row
            output_row, validation_issues = build_output_row(claim_row, final_decision)
            stats["validation_issue_count"] = len(validation_issues)
            
            # 9. Return tuple
            return output_row, stats
            
        except Exception as e:
            logger.exception(f"Unexpected error processing user {claim_row.user_id}: {e}")
            safe_output = OutputRow(
                user_id=claim_row.user_id,
                image_paths=";".join(claim_row.image_paths),
                user_claim=claim_row.user_claim,
                claim_object=claim_row.claim_object,
                evidence_standard_met=False,
                evidence_standard_met_reason="System error during processing",
                risk_flags="none",
                issue_type="unknown",
                object_part="unknown",
                claim_status="not_enough_information",
                claim_status_justification="An unexpected error occurred processing this claim.",
                supporting_image_ids="none",
                valid_image=False,
                severity="unknown"
            )
            return safe_output, stats

    def run(self, claims_csv_path: str, output_csv_path: str = "output.csv", is_sample: bool = False) -> tuple[RunSummary, list[tuple[OutputRow, bool]]]:
        try:
            if is_sample:
                raw_rows, load_report = load_sample_claims(claims_csv_path, Path(self.run_config.images_base_dir))
                rows = []
                for r in raw_rows:
                    try:
                        parsed_paths = parse_image_paths(r.image_paths)
                    except ValueError:
                        parsed_paths = []
                        
                    rows.append(
                        ClaimRow(
                            user_id=r.user_id,
                            image_paths=parsed_paths,
                            user_claim=r.user_claim,
                            claim_object=r.claim_object
                        )
                    )
            else:
                rows, load_report = load_claims(claims_csv_path, Path(self.run_config.images_base_dir))
        except Exception as e:
            logger.error(f"Failed to load claims CSV: {e}")
            return RunSummary(
                total_rows=0,
                successful_rows=0,
                failed_rows=0,
                vision_calls_made=0,
                vision_calls_cached=0,
                reasoning_calls_fast=0,
                reasoning_calls_escalated=0,
                total_images_processed=0,
                load_errors=[str(e)]
            ), []
            
        logger.info(f"Loaded {load_report.successful_rows} valid claims (out of {load_report.total_rows})")
        
        history_lookup = load_user_history("dataset/user_history.csv")
        requirements = load_evidence_requirements("dataset/evidence_requirements.csv")
        
        summary = RunSummary(
            total_rows=load_report.total_rows,
            successful_rows=0,
            failed_rows=len(load_report.errors),
            vision_calls_made=0,
            vision_calls_cached=0,
            reasoning_calls_fast=0,
            reasoning_calls_escalated=0,
            total_images_processed=0,
            load_errors=[f"Row {e.row_index}: {e.error_message}" for e in load_report.errors]
        )
        
        output_rows_with_escalation = []
        completed_cases = 0
        total_valid = len(rows)
        
        if total_valid == 0:
            logger.warning("No valid rows to process.")
            return summary, []
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.run_config.concurrency) as executor:
            future_to_row = {
                executor.submit(self.process_single_case, row, history_lookup, requirements): row
                for row in rows
            }
            
            for future in concurrent.futures.as_completed(future_to_row):
                row = future_to_row[future]
                try:
                    output_row, stats = future.result()
                    output_rows_with_escalation.append((output_row, stats["escalated"]))
                    
                    summary.successful_rows += 1
                    summary.vision_calls_cached += stats["vision_cache_hits"]
                    summary.vision_calls_made += stats["vision_cache_misses"]
                    summary.total_images_processed += (stats["vision_cache_hits"] + stats["vision_cache_misses"])
                    summary.reasoning_calls_fast += 1
                    if stats["escalated"]:
                        summary.reasoning_calls_escalated += 1
                        
                except Exception as exc:
                    logger.exception(f"Row {row.user_id} generated an exception during orchestrator execution: {exc}")
                    summary.failed_rows += 1
                    summary.load_errors.append(f"User {row.user_id} failed: {exc}")
                
                completed_cases += 1
                if completed_cases % 5 == 0 or completed_cases == total_valid:
                    logger.info(f"{completed_cases}/{total_valid} cases processed")
                    
        # Sort output rows to match input row order based on user_id
        input_user_ids = {row.user_id: idx for idx, row in enumerate(rows)}
        output_rows_with_escalation.sort(key=lambda x: input_user_ids.get(x[0].user_id, -1))
        
        output_rows = [r[0] for r in output_rows_with_escalation]
        
        if self.run_config.dry_run:
            logger.info(f"Dry run complete. Would have written {len(output_rows)} rows to {output_csv_path}")
        else:
            write_output_csv(output_rows, output_csv_path)
            
        logger.info(f"Run Summary:\n{summary.model_dump_json(indent=2)}")
        return summary, output_rows_with_escalation
