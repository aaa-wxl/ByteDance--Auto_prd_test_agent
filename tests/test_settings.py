import json

from config import settings


def test_load_config_reads_doubao_json(tmp_path, monkeypatch):
    config_file = tmp_path / "user_config.json"
    config_file.write_text(
        json.dumps(
            {
                "provider": "doubao",
                "ark_api_key": "json-key",
                "ark_base_url": "https://ark.example/v3",
                "doubao_chat_model": "chat-model",
                "doubao_vision_model": "vision-model",
                "doubao_embedding_model": "embedding-model",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "CONFIG_FILE", str(config_file))
    monkeypatch.delenv("ARK_API_KEY", raising=False)

    config = settings.load_config()

    assert config["provider"] == "doubao"
    assert config["ark_api_key"] == "json-key"
    assert config["ark_base_url"] == "https://ark.example/v3"
    assert config["doubao_chat_model"] == "chat-model"
    assert config["doubao_vision_model"] == "vision-model"
    assert config["doubao_embedding_model"] == "embedding-model"


def test_load_config_reads_utf8_sig_json(tmp_path, monkeypatch):
    config_file = tmp_path / "user_config.json"
    config_file.write_text(
        json.dumps(
            {
                "provider": "doubao",
                "ark_api_key": "json-key",
                "ark_base_url": "https://ark.example/v3",
                "doubao_chat_model": "chat-model",
                "doubao_vision_model": "vision-model",
                "doubao_embedding_model": "embedding-model",
            }
        ),
        encoding="utf-8-sig",
    )

    monkeypatch.setattr(settings, "CONFIG_FILE", str(config_file))
    monkeypatch.delenv("ARK_API_KEY", raising=False)

    config = settings.load_config()

    assert config["ark_api_key"] == "json-key"
    assert config["doubao_chat_model"] == "chat-model"


def test_load_config_env_overrides_json(tmp_path, monkeypatch):
    config_file = tmp_path / "user_config.json"
    config_file.write_text(
        json.dumps(
            {
                "provider": "doubao",
                "ark_api_key": "json-key",
                "ark_base_url": "json-base",
                "doubao_chat_model": "json-chat",
                "doubao_vision_model": "json-vision",
                "doubao_embedding_model": "json-embedding",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "CONFIG_FILE", str(config_file))
    monkeypatch.setenv("ARK_API_KEY", "env-key")
    monkeypatch.setenv("ARK_BASE_URL", "env-base")
    monkeypatch.setenv("DOUBAO_CHAT_MODEL", "env-chat")
    monkeypatch.setenv("DOUBAO_VISION_MODEL", "env-vision")
    monkeypatch.setenv("DOUBAO_EMBEDDING_MODEL", "env-embedding")

    config = settings.load_config()

    assert config["ark_api_key"] == "env-key"
    assert config["ark_base_url"] == "env-base"
    assert config["doubao_chat_model"] == "env-chat"
    assert config["doubao_vision_model"] == "env-vision"
    assert config["doubao_embedding_model"] == "env-embedding"


def test_setup_proxy_does_not_set_default_proxy(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)

    settings.setup_proxy()

    assert "HTTP_PROXY" not in settings.os.environ
    assert "HTTPS_PROXY" not in settings.os.environ
