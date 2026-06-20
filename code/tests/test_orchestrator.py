import pytest
import tempfile
import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

from code.config import AppConfig
from code.models import (
    RunConfig, ClaimRow, VisionReport, ClaimDecision
)
from code.pipeline.orchestrator import PipelineOrchestrator

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)

@pytest.fixture
def mock_app_config():
    return AppConfig(
        gemini_api_key="test",
        groq_api_key="test"
    )

@pytest.fixture
def run_config(temp_dir):
    return RunConfig(
        concurrency=2,
        cache_dir=str(temp_dir / "cache"),
        images_base_dir=str(temp_dir)
    )

@pytest.fixture
def mock_vision():
    provider = MagicMock()
    provider.analyze_image.return_value = VisionReport(
        image_id="test",
        image_path="test.jpg",
        objects_detected=["car"],
        confidence=0.9
    )
    return provider

@pytest.fixture
def mock_fast_reasoning():
    provider = MagicMock()
    provider.decide.return_value = ClaimDecision(
        evidence_standard_met=True,
        evidence_standard_met_reason="test",
        risk_flags=[],
        issue_type="unknown",
        object_part="unknown",
        claim_status="supported",
        claim_status_justification="test",
        supporting_image_ids=[],
        valid_image=True,
        severity="low",
        confidence=0.9
    )
    return provider

@pytest.fixture
def mock_escalation_reasoning():
    provider = MagicMock()
    provider.decide.return_value = ClaimDecision(
        evidence_standard_met=False,
        evidence_standard_met_reason="escalated",
        risk_flags=["possible_manipulation"],
        issue_type="unknown",
        object_part="unknown",
        claim_status="contradicted",
        claim_status_justification="escalated",
        supporting_image_ids=[],
        valid_image=True,
        severity="high",
        confidence=0.9
    )
    return provider

@pytest.fixture
def orchestrator(mock_app_config, run_config, mock_vision, mock_fast_reasoning, mock_escalation_reasoning):
    return PipelineOrchestrator(
        config=mock_app_config,
        run_config=run_config,
        vision_provider=mock_vision,
        fast_reasoning_provider=mock_fast_reasoning,
        escalation_reasoning_provider=mock_escalation_reasoning
    )

def test_process_single_case_happy_path_no_escalation(temp_dir, orchestrator):
    img_path = temp_dir / "img1.jpg"
    img_path.write_bytes(b"data")

    claim_row = ClaimRow(
        user_id="u1",
        image_paths=["img1.jpg"],
        user_claim="car broken",
        claim_object="car"
    )
    
    out, stats = orchestrator.process_single_case(claim_row, {}, [])
    
    assert out.claim_status == "supported"
    assert not stats["escalated"]
    orchestrator.escalation_reasoning_provider.decide.assert_not_called()

def test_process_single_case_escalates_when_router_says_so(temp_dir, orchestrator):
    img_path = temp_dir / "img1.jpg"
    img_path.write_bytes(b"data")

    claim_row = ClaimRow(
        user_id="u1",
        image_paths=["img1.jpg"],
        user_claim="car broken",
        claim_object="car"
    )
    
    orchestrator.fast_reasoning_provider.decide.return_value.confidence = 0.5
    
    out, stats = orchestrator.process_single_case(claim_row, {}, [])
    
    assert stats["escalated"]
    assert out.claim_status == "contradicted"
    orchestrator.escalation_reasoning_provider.decide.assert_called_once()

def test_process_single_case_vision_cache_used_across_two_images_same_path(temp_dir, orchestrator):
    img_path = temp_dir / "img1.jpg"
    img_path.write_bytes(b"data")

    claim_row = ClaimRow(
        user_id="u1",
        image_paths=["img1.jpg", "img1.jpg"],
        user_claim="car broken",
        claim_object="car"
    )
    
    out, stats = orchestrator.process_single_case(claim_row, {}, [])
    
    assert stats["vision_cache_misses"] == 1
    assert stats["vision_cache_hits"] == 1
    orchestrator.vision_provider.analyze_image.assert_called_once()

def test_process_single_case_unexpected_exception_does_not_propagate(temp_dir, orchestrator):
    img_path = temp_dir / "img1.jpg"
    img_path.write_bytes(b"data")

    claim_row = ClaimRow(
        user_id="u1",
        image_paths=["img1.jpg"],
        user_claim="car broken",
        claim_object="car"
    )
    
    orchestrator.vision_provider.analyze_image.side_effect = RuntimeError("Something bad happened")
    
    out, stats = orchestrator.process_single_case(claim_row, {}, [])
    
    assert out.claim_status == "not_enough_information"
    assert "error" in out.claim_status_justification.lower()

def test_run_produces_one_output_row_per_input_row(temp_dir, orchestrator):
    claims_csv = temp_dir / "claims.csv"
    claims_csv.write_text("user_id,image_paths,user_claim,claim_object\nu1,img1.jpg,claim,car\nu2,img2.jpg,claim,laptop\n")
    
    img1 = temp_dir / "img1.jpg"
    img1.write_bytes(b"data1")
    img2 = temp_dir / "img2.jpg"
    img2.write_bytes(b"data2")
    
    out_csv = temp_dir / "output.csv"
    
    with patch("code.pipeline.orchestrator.load_user_history", return_value={}), \
         patch("code.pipeline.orchestrator.load_evidence_requirements", return_value=[]):
        summary, _ = orchestrator.run(str(claims_csv), str(out_csv))
        
    assert summary.successful_rows == 2
    assert summary.total_rows == 2
    assert out_csv.exists()
    
    with open(out_csv, "r") as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert len(rows) == 3

def test_run_dry_run_does_not_write_file(temp_dir, orchestrator):
    orchestrator.run_config.dry_run = True
    claims_csv = temp_dir / "claims.csv"
    claims_csv.write_text("user_id,image_paths,user_claim,claim_object\nu1,img1.jpg,claim,car\n")
    
    img1 = temp_dir / "img1.jpg"
    img1.write_bytes(b"data1")
    
    out_csv = temp_dir / "output.csv"
    
    with patch("code.pipeline.orchestrator.load_user_history", return_value={}), \
         patch("code.pipeline.orchestrator.load_evidence_requirements", return_value=[]):
        summary, _ = orchestrator.run(str(claims_csv), str(out_csv))
        
    assert summary.successful_rows == 1
    assert not out_csv.exists()

def test_run_respects_concurrency_setting(temp_dir, orchestrator):
    claims_csv = temp_dir / "claims.csv"
    claims_csv.write_text("user_id,image_paths,user_claim,claim_object\nu1,img1.jpg,claim,car\n")
    img1 = temp_dir / "img1.jpg"
    img1.write_bytes(b"data1")
    
    orchestrator.run_config.concurrency = 7
    out_csv = temp_dir / "output.csv"
    
    with patch("code.pipeline.orchestrator.load_user_history", return_value={}), \
         patch("code.pipeline.orchestrator.load_evidence_requirements", return_value=[]), \
         patch("code.pipeline.orchestrator.concurrent.futures.ThreadPoolExecutor") as MockExecutor:
        
        instance = MockExecutor.return_value.__enter__.return_value
        instance.submit.return_value = MagicMock()
        
        with patch("code.pipeline.orchestrator.concurrent.futures.as_completed", return_value=[]):
            summary, _ = orchestrator.run(str(claims_csv), str(out_csv))
            
    MockExecutor.assert_called_once_with(max_workers=7)
