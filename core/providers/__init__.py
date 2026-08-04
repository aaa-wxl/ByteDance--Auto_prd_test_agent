from core.providers.doubao import DoubaoProvider


def create_provider(config):
    provider = config.get("provider", "doubao")
    if provider != "doubao":
        raise ValueError(f"暂不支持的模型供应商: {provider}")

    return DoubaoProvider(
        api_key=config.get("ark_api_key", ""),
        base_url=config.get("ark_base_url", ""),
        chat_model=config.get("doubao_chat_model", ""),
        vision_model=config.get("doubao_vision_model", ""),
        embedding_model=config.get("doubao_embedding_model", ""),
    )
