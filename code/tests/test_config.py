import pytest
import os
from code.config import load_config, ConfigError

def test_load_config_missing_keys(monkeypatch):
    monkeypatch.setenv("VISION_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    
    with pytest.raises(ConfigError) as exc_info:
        load_config()
        
    err_msg = str(exc_info.value)
    assert "GEMINI_API_KEY" in err_msg
    assert "GROQ_API_KEY" in err_msg

def test_load_config_missing_gemini(monkeypatch):
    monkeypatch.setenv("VISION_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    
    with pytest.raises(ConfigError) as exc_info:
        load_config()
        
    err_msg = str(exc_info.value)
    assert "GEMINI_API_KEY" in err_msg
    assert "GROQ_API_KEY" not in err_msg

def test_load_config_missing_gemini_ignored_for_groq_vision(monkeypatch):
    monkeypatch.setenv("VISION_PROVIDER", "groq")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    
    config = load_config()
    assert config.gemini_api_key is None
    assert config.groq_api_key == "test_groq"

def test_load_config_success(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini")
    monkeypatch.setenv("GROQ_API_KEY", "test_groq")
    
    config = load_config()
    assert config.gemini_api_key == "test_gemini"
    assert config.groq_api_key == "test_groq"
    assert config.gemini_model_vision == "gemini-2.5-flash"
    assert config.groq_model_vision == "meta-llama/llama-4-scout-17b-16e-instruct"
    assert config.groq_model_fast == "llama-3.1-8b-instant"
