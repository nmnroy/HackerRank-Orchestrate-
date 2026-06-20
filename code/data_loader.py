import csv
from pathlib import Path
from typing import Tuple, Dict, List
import logging

# pyrefly: ignore [missing-import]
from loguru import logger

from .models import (
    HistoryContext,
    EvidenceRequirementMatch,
    ClaimRow,
    OutputRow,
    RowLoadError,
    LoadReport,
    parse_image_paths
)

def _get_bool(v: str) -> bool:
    return v.strip().lower() == "true"

def _get_list(v: str) -> List[str]:
    v = v.strip()
    if not v or v.lower() == "none":
        return []
    return [x.strip() for x in v.split(";") if x.strip()]

def load_user_history(path: Path | str) -> Dict[str, HistoryContext]:
    history = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            flags = _get_list(row.get("history_flags", ""))
            history[row["user_id"]] = HistoryContext(
                user_id=row["user_id"],
                past_claim_count=int(row["past_claim_count"]),
                accept_claim=int(row["accept_claim"]),
                manual_review_claim=int(row["manual_review_claim"]),
                rejected_claim=int(row["rejected_claim"]),
                last_90_days_claim_count=int(row["last_90_days_claim_count"]),
                history_flags=flags,
                history_summary=row["history_summary"]
            )
    return history

def load_evidence_requirements(path: Path | str) -> List[EvidenceRequirementMatch]:
    reqs = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            reqs.append(EvidenceRequirementMatch(
                requirement_id=row["requirement_id"],
                claim_object=row["claim_object"],
                applies_to=row["applies_to"],
                minimum_image_evidence=row["minimum_image_evidence"]
            ))
    return reqs

def match_requirements_for_object(claim_object: str, requirements: List[EvidenceRequirementMatch]) -> List[EvidenceRequirementMatch]:
    matched = []
    for req in requirements:
        if req.claim_object == "all" or req.claim_object == claim_object:
            matched.append(req)
    return matched

def check_images_exist(image_paths: List[str], base_dir: Path):
    for p in image_paths:
        full_path = base_dir / p
        if not full_path.exists():
            raise ValueError(f"Image not found: {full_path}")

def load_claims(path: Path | str, base_dir: Path | None = None) -> Tuple[List[ClaimRow], LoadReport]:
    rows = []
    report = LoadReport(total_rows=0, successful_rows=0, errors=[])
    
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            report.total_rows += 1
            user_id = row.get("user_id")
            try:
                raw_paths = row.get("image_paths", "")
                parsed_paths = parse_image_paths(raw_paths)
                
                if base_dir is not None:
                    check_images_exist(parsed_paths, base_dir)
                
                claim_object = row.get("claim_object", "")
                if not claim_object:
                    raise ValueError("invalid claim_object: empty")
                
                claim_row = ClaimRow(
                    user_id=user_id,
                    image_paths=parsed_paths,
                    user_claim=row.get("user_claim", ""),
                    claim_object=claim_object
                )
                rows.append(claim_row)
                report.successful_rows += 1
            except Exception as e:
                logger.warning(f"Row {idx} failed to load: {e}")
                report.errors.append(RowLoadError(row_index=idx, user_id=user_id, error_message=str(e)))
                
    return rows, report

def load_sample_claims(path: Path | str, base_dir: Path | None = None) -> Tuple[List[OutputRow], LoadReport]:
    rows = []
    report = LoadReport(total_rows=0, successful_rows=0, errors=[])
    
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            report.total_rows += 1
            user_id = row.get("user_id")
            try:
                raw_paths = row.get("image_paths", "")
                parsed_paths = parse_image_paths(raw_paths)
                
                if base_dir is not None:
                    check_images_exist(parsed_paths, base_dir)
                
                claim_object = row.get("claim_object", "")
                if not claim_object:
                    raise ValueError("invalid claim_object: empty")
                
                out_row = OutputRow(
                    user_id=user_id,
                    image_paths=raw_paths,
                    user_claim=row.get("user_claim", ""),
                    claim_object=claim_object,
                    evidence_standard_met=_get_bool(row.get("evidence_standard_met", "")),
                    evidence_standard_met_reason=row.get("evidence_standard_met_reason", ""),
                    risk_flags=row.get("risk_flags", "none"),
                    issue_type=row.get("issue_type", ""),
                    object_part=row.get("object_part", ""),
                    claim_status=row.get("claim_status", ""),
                    claim_status_justification=row.get("claim_status_justification", ""),
                    supporting_image_ids=row.get("supporting_image_ids", "none"),
                    valid_image=_get_bool(row.get("valid_image", "")),
                    severity=row.get("severity", "")
                )
                rows.append(out_row)
                report.successful_rows += 1
            except Exception as e:
                logger.warning(f"Row {idx} failed to load: {e}")
                report.errors.append(RowLoadError(row_index=idx, user_id=user_id, error_message=str(e)))
                
    return rows, report
