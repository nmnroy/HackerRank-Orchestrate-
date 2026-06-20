import json
import hashlib
from pathlib import Path
# pyrefly: ignore [missing-import]
from loguru import logger

from code.models import VisionReport


class VisionCache:
    """
    File-based cache keyed on (image content hash, claim_object, hint_part) so
    identical images analyzed under identical context hints are never re-sent to
    Gemini twice across a run.
    """

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _compute_key(self, image_path: str | Path, claim_object: str, hint_part: str | None) -> str:
        hasher = hashlib.sha256()
        with open(image_path, "rb") as f:
            hasher.update(f.read())
        
        hasher.update(claim_object.encode("utf-8"))
        if hint_part is not None:
            hasher.update(hint_part.encode("utf-8"))
            
        return hasher.hexdigest()

    def get(self, image_path: str | Path, claim_object: str, hint_part: str | None) -> VisionReport | None:
        try:
            key = self._compute_key(image_path, claim_object, hint_part)
        except FileNotFoundError:
            return None
            
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return VisionReport.model_validate(data)
            except Exception as e:
                logger.warning(f"Corrupted cache entry {cache_file}: {e}")
                cache_file.unlink(missing_ok=True)
                return None
        return None

    def set(self, image_path: str | Path, claim_object: str, hint_part: str | None, report: VisionReport) -> None:
        try:
            key = self._compute_key(image_path, claim_object, hint_part)
        except FileNotFoundError:
            return
            
        cache_file = self.cache_dir / f"{key}.json"
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json())
