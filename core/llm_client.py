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
    candidates = []
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            data, end_index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(data, (list, dict)):
            candidates.append((index, end_index, data))

    list_candidates = [item for item in candidates if isinstance(item[2], list)]
    if list_candidates:
        return max(list_candidates, key=lambda item: (len(item[2]), item[1] - item[0]))[2]

    dict_candidates = [item for item in candidates if isinstance(item[2], dict)]
    top_level_dicts = []
    for start, end, data in dict_candidates:
        if any(
            other_start <= start and end <= other_end and (other_start, other_end) != (start, end)
            for other_start, other_end, _ in dict_candidates
        ):
            continue
        top_level_dicts.append((start, end, data))

    if len(top_level_dicts) > 1 and any(_looks_like_test_case(item[2]) for item in top_level_dicts):
        return [item[2] for item in top_level_dicts]

    if top_level_dicts:
        return max(top_level_dicts, key=lambda item: item[1] - item[0])[2]

    return None


def _looks_like_test_case(data):
    if not isinstance(data, dict):
        return False

    keys = {str(key).lower() for key in data.keys()}
    case_keys = {
        "id",
        "module",
        "precondition",
        "step",
        "expected",
        "priority",
        "design_strategy",
    }
    return bool(keys & case_keys)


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
