import json
import re

from config.prompts import PromptManager


def get_available_models(config):
    models = []
    for key in ["doubao_chat_model", "doubao_vision_model"]:
        value = config.get(key)
        if value and value not in models:
            models.append(value)
    return models or ["请先在配置中填写豆包模型/Endpoint"]


def extract_json_from_text(text):
    """从 AI 的对话回复中提取 JSON 代码块"""
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    pattern = r"```(?:json)?\s*(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)

    if matches:
        longest_match = max(matches, key=len)
        try:
            return json.loads(longest_match.strip())
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            data, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(data, (list, dict)):
            return data

    return None


def get_chat_response(provider, history, user_input, system_instruction=None):
    """支持上下文的 provider 对话接口"""
    try:
        return provider.chat(history, user_input, system_instruction)
    except Exception as e:
        error_msg = f"模型调用出错: {str(e)}"
        print(error_msg)
        return error_msg, history


def generate_summary(provider, content):
    try:
        return provider.summarize(str(content)[:8000], PromptManager.SUMMARY_PROMPT)
    except Exception as e:
        print(f"摘要生成失败: {e}")
        return "未命名业务文档"
