import sys
import os
from pydantic import BaseModel
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from loguru import logger


class ConfigError(Exception):
    pass


class AppConfig(BaseModel):
    gemini_api_key: str | None = None
    groq_api_key: str
    vision_provider: str = "groq"
    gemini_model_vision: str = "gemini-2.5-flash"
    groq_model_vision: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    # exact Groq model slug must be verified against Groq's current model list at integration time since slugs change
    groq_model_fast: str = "llama-3.1-8b-instant"
    # exact slug must be verified at Chunk 4 integration time
    groq_model_escalation: str = "llama-3.3-70b-versatile"
    max_concurrency: int = 5
    cache_dir: str = ".cache"
    log_level: str = "INFO"


def load_config() -> AppConfig:
    if "PYTEST_CURRENT_TEST" not in os.environ:
        load_dotenv()

    gemini_key = os.environ.get("GEMINI_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")
    vision_prov = os.environ.get("VISION_PROVIDER", "groq")

    missing_keys = []
    if vision_prov == "gemini" and not gemini_key:
        missing_keys.append("GEMINI_API_KEY")
    if not groq_key:
        missing_keys.append("GROQ_API_KEY")

    if missing_keys:
        logger.error(f"Missing configuration keys: {', '.join(missing_keys)}")
        raise ConfigError(
            f"Missing required environment variables: {', '.join(missing_keys)}. Add them to a .env file or your environment."
        )

    config = AppConfig(
        gemini_api_key=gemini_key,
        groq_api_key=groq_key,
        vision_provider=vision_prov,
        gemini_model_vision=os.environ.get("GEMINI_MODEL_VISION", "gemini-2.5-flash"),
        groq_model_vision=os.environ.get(
            "GROQ_MODEL_VISION", "meta-llama/llama-4-scout-17b-16e-instruct"
        ),
        groq_model_fast=os.environ.get(
            "GROQ_MODEL_FAST", "llama-3.1-8b-instant"
        ),
        groq_model_escalation=os.environ.get(
            "GROQ_MODEL_ESCALATION", "llama-3.3-70b-versatile"
        ),
        max_concurrency=int(os.environ.get("MAX_CONCURRENCY", 5)),
        cache_dir=os.environ.get("CACHE_DIR", ".cache"),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )

    # Configure loguru
    logger.remove()
    logger.add(sys.stderr, level=config.log_level)

    logger.info("Configuration loaded successfully")
    return config
