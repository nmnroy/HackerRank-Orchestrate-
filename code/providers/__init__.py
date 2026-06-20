from typing import Any
from code.config import AppConfig, ConfigError
from code.providers.gemini_vision import GeminiVisionProvider
from code.providers.groq_vision import GroqVisionProvider

def build_vision_provider(config: AppConfig) -> Any:
    if config.vision_provider == "groq":
        return GroqVisionProvider(config)
    elif config.vision_provider == "gemini":
        return GeminiVisionProvider(config)
    else:
        raise ConfigError(f"Unknown VISION_PROVIDER value: {config.vision_provider}. Use 'gemini' or 'groq'.")
