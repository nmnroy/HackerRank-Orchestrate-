import pytest
from unittest.mock import patch, MagicMock

from code.config import ConfigError
from code.models import OutputRow, RunSummary
from code.run_test_set import (
    parse_args, 
    build_orchestrator, 
    generate_escalation_audit_skeleton, 
    main
)

def test_parse_args_defaults():
    args = parse_args([])
    assert args.claims_csv == "dataset/claims.csv"
    assert args.images_base_dir == "dataset"
    assert args.output_csv == "output.csv"
    assert args.audit_dir == "audit"
    assert args.concurrency == 5
    assert args.cache_dir == ".cache"
    assert not args.dry_run

def test_parse_args_overrides():
    args = parse_args(["--claims-csv", "foo.csv", "--dry-run", "--concurrency", "10"])
    assert args.claims_csv == "foo.csv"
    assert args.dry_run is True
    assert args.concurrency == 10

def test_build_orchestrator_missing_config_raises_cleanly(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    
    with pytest.raises(ConfigError):
        build_orchestrator(parse_args([]))

def test_generate_escalation_audit_skeleton_only_includes_escalated_cases(tmp_path):
    audit_dir = tmp_path / "audit"
    
    row_no_esc = OutputRow(
        user_id="u1", image_paths="i1", user_claim="claim", claim_object="car", claim_status="supported", risk_flags="none",
        issue_type="unknown", severity="unknown", valid_image=True, object_part="unknown",
        evidence_standard_met=True, evidence_standard_met_reason="", claim_status_justification="",
        supporting_image_ids="none", valid_image_reason="n/a", severity_reason="n/a", issue_type_reason="n/a", object_part_reason="n/a"
    )
    row_esc = OutputRow(
        user_id="u2", image_paths="i2", user_claim="claim", claim_object="laptop", claim_status="contradicted", risk_flags="wrong_object",
        issue_type="unknown", severity="unknown", valid_image=True, object_part="unknown",
        evidence_standard_met=True, evidence_standard_met_reason="", claim_status_justification="",
        supporting_image_ids="none", valid_image_reason="n/a", severity_reason="n/a", issue_type_reason="n/a", object_part_reason="n/a"
    )
    
    output_rows_with_escalation = [
        (row_no_esc, False),
        (row_esc, True)
    ]
    
    generate_escalation_audit_skeleton(output_rows_with_escalation, str(audit_dir))
    
    md_file = audit_dir / "escalated_cases_review.md"
    assert md_file.exists()
    
    content = md_file.read_text()
    assert "u2" in content
    assert "u1" not in content

@patch("code.run_test_set.build_orchestrator")
@patch("code.run_test_set.generate_escalation_audit_skeleton")
def test_main_returns_nonzero_exit_code_on_failed_rows(mock_gen, mock_build):
    mock_orch = MagicMock()
    summary = RunSummary(
        total_rows=1, successful_rows=0, failed_rows=1,
        vision_calls_made=0, vision_calls_cached=0,
        reasoning_calls_fast=0, reasoning_calls_escalated=0,
        total_images_processed=0
    )
    mock_orch.run.return_value = (summary, [])
    mock_build.return_value = mock_orch
    
    assert main([]) == 1

@patch("code.run_test_set.build_orchestrator")
@patch("code.run_test_set.generate_escalation_audit_skeleton")
def test_main_returns_zero_on_clean_run(mock_gen, mock_build):
    mock_orch = MagicMock()
    summary = RunSummary(
        total_rows=1, successful_rows=1, failed_rows=0,
        vision_calls_made=0, vision_calls_cached=0,
        reasoning_calls_fast=0, reasoning_calls_escalated=0,
        total_images_processed=0
    )
    mock_orch.run.return_value = (summary, [])
    mock_build.return_value = mock_orch
    
    assert main([]) == 0
