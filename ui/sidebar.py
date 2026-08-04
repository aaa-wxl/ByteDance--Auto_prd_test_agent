import streamlit as st

from config.settings import load_config, save_config


def render_sidebar():
    """渲染侧边栏并返回配置"""
    config = load_config()

    with st.sidebar:
        st.header("🔑 豆包 / 火山方舟配置")

        ark_api_key = st.text_input(
            "Ark API Key",
            value=config.get("ark_api_key", ""),
            type="password",
        )
        ark_base_url = st.text_input(
            "Ark Base URL",
            value=config.get("ark_base_url", ""),
        )
        chat_model = st.text_input(
            "文本模型/Endpoint",
            value=config.get("doubao_chat_model", ""),
        )
        vision_model = st.text_input(
            "视觉模型/Endpoint",
            value=config.get("doubao_vision_model", ""),
        )
        embedding_model = st.text_input(
            "向量模型/Endpoint",
            value=config.get("doubao_embedding_model", ""),
        )

        if st.button("💾 保存配置"):
            config = {
                "provider": "doubao",
                "ark_api_key": ark_api_key,
                "ark_base_url": ark_base_url,
                "doubao_chat_model": chat_model,
                "doubao_vision_model": vision_model,
                "doubao_embedding_model": embedding_model,
            }
            save_config(config)
            st.success("配置已保存")

        st.divider()
        st.caption("当前 Provider：豆包 / 火山方舟")
        if chat_model:
            st.caption(f"文本模型：{chat_model}")
        if vision_model:
            st.caption(f"视觉模型：{vision_model}")
        if embedding_model:
            st.caption(f"向量模型：{embedding_model}")

        st.divider()
        if st.button("🗑️ 清空工作台", type="secondary"):
            for key in ["res_df", "res_data", "prd_cache"]:
                if key in st.session_state:
                    st.session_state[key] = None
            st.rerun()

    return {
        "provider": "doubao",
        "ark_api_key": ark_api_key,
        "ark_base_url": ark_base_url,
        "doubao_chat_model": chat_model,
        "doubao_vision_model": vision_model,
        "doubao_embedding_model": embedding_model,
    }
