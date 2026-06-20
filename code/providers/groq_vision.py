import base64
import json
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
# pyrefly: ignore [missing-import]
from groq import Groq

from code.config import AppConfig
from code.models import VisionReport


# pyrefly: ignore [missing-import]
from loguru import logger

class GroqVisionProvider:
    """Uses Groq's multimodal models (e.g. meta-llama/llama-4-scout-17b-16e-instruct) to analyze images and return a structured VisionReport."""
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.client = Groq(api_key=config.groq_api_key)
        self.model_name = getattr(config, 'groq_model_vision', "meta-llama/llama-4-scout-17b-16e-instruct")

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception)
    )
    def analyze_image(self, image_path: str, claim_object: str, hint_part: str = "") -> VisionReport:
        logger.info(f"GroqVisionProvider analyzing image: {image_path}")
        image_path_str = str(image_path)
        prompt = (
            f"Analyze this image of a {claim_object}. "
            f"{'Pay special attention to the ' + hint_part + '.' if hint_part else ''}\n"
            "Output valid JSON matching this schema exactly:\n"
            "{\n"
            '  "objects_detected": ["list", "of", "strings"],\n'
            '  "issue_observations": ["list", "of", "damage", "or", "issues", "or", "empty"],\n'
            '  "quality_issues": ["list", "of", "image", "quality", "issues", "or", "empty"],\n'
            '  "text_detected": "any visible text",\n'
            '  "confidence": 0.0 to 1.0\n'
            "}\n"
        )

        base64_image = self._encode_image(image_path_str)
        ext = image_path_str.lower().split('.')[-1]
        mime_type = f"image/{ext}" if ext in ["jpeg", "jpg", "png", "webp"] else "image/jpeg"

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.0
        )

        response_text = response.choices[0].message.content
        data = json.loads(response_text)

        def force_list(val):
            if isinstance(val, list):
                # Flatten any nested lists and stringify
                flat = []
                for v in val:
                    if isinstance(v, list):
                        flat.extend([str(i) for i in v])
                    else:
                        flat.append(str(v))
                return flat
            if isinstance(val, str):
                return [val]
            return []

        return VisionReport(
            image_id=image_path_str.split("/")[-1],
            image_path=image_path_str,
            objects_detected=force_list(data.get("objects_detected", [])),
            issue_observations=force_list(data.get("issue_observations", [])),
            quality_issues=force_list(data.get("quality_issues", [])),
            text_detected=str(data.get("text_detected", "")),
            confidence=float(data.get("confidence", 0.5))
        )
