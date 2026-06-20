import json
from pathlib import Path
# pyrefly: ignore [missing-import]
from loguru import logger
from google import genai
from google.genai import types
from tenacity import retry, wait_exponential, stop_after_attempt

from code.config import AppConfig
from code.models import VisionReport

class GeminiVisionProvider:
    def __init__(self, config: AppConfig):
        self.config = config
        self.client = genai.Client(api_key=config.gemini_api_key)
        self.model_name = config.gemini_model_vision

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True
    )
    def analyze_image(self, image_path: str | Path, claim_object: str, hint_part: str | None = None) -> VisionReport:
        logger.info(f"Analyzing image {image_path} for object '{claim_object}'")
        
        path = Path(image_path)
        with open(path, "rb") as f:
            image_bytes = f.read()
            
        ext = path.suffix.lower().replace(".", "")
        mime_type = "image/jpeg"
        if ext in ["png"]:
            mime_type = "image/png"
        elif ext in ["webp"]:
            mime_type = "image/webp"
            
        prompt = f"""
        Analyze this image for a damage claim regarding a {claim_object}.
        {"Pay special attention to the " + hint_part + "." if hint_part and str(hint_part).lower() != "none" else ""}
        
        Return a JSON object exactly matching this schema:
        {{
            "objects_detected": ["list of relevant objects found"],
            "issue_observations": ["list of damage or issues observed"],
            "quality_issues": ["list of image quality issues like blur, glare, etc."],
            "text_found_in_image": "any text found, or null",
            "annotation_present": false,
            "looks_like_stock_photo": false
        }}
        """
        
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        
        try:
            data = json.loads(response.text)
        except Exception as e:
            logger.error(f"Failed to parse vision response for {image_path}: {e}")
            data = {}
            
        return VisionReport(
            image_id=path.stem,
            image_path=str(path),
            objects_detected=data.get("objects_detected", []),
            issue_observations=data.get("issue_observations", []),
            quality_issues=data.get("quality_issues", []),
            text_found_in_image=data.get("text_found_in_image"),
            annotation_present=data.get("annotation_present", False),
            looks_like_stock_photo=data.get("looks_like_stock_photo", False)
        )
