import json
import os
import sys

# 路径适配
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.prompts import PromptManager
from core.llm_client import extract_json_from_text


class Evaluator:
    def __init__(self, provider):
        if not provider:
            raise ValueError("Evaluator 需要模型 Provider")
        self.provider = provider

    def evaluate_cases(self, prd_text, current_cases, rag_context=None, golden_cases_content=None):
        """
        执行测试用例评估

        Args:
            prd_text: 原始需求文本
            current_cases: 当前 AI 生成的测试用例 (List/Dict 或 JSON String)
            rag_context: RAG 检索到的规范上下文
            golden_cases_content: (可选) 人工上传的标准用例内容

        Returns:
            dict: 包含分数、建议等信息的结构化报告
        """
        try:
            prompt_text = PromptManager.get_evaluation_prompt(
                prd_text,
                current_cases,
                rag_text=rag_context,
                golden_cases_text=golden_cases_content
            )

            response_text, _ = self.provider.chat(
                [],
                prompt_text,
                system_instruction=PromptManager.EVALUATOR_SYSTEM_PROMPT,
            )

            report_json = extract_json_from_text(response_text)

            if not report_json:
                return {
                    "score": 0,
                    "summary": "AI 未能生成有效的 JSON 格式报告，请重试。",
                    "coverage_gap": [],
                    "logic_issues": [],
                    "duplicates": [],
                    "suggestions": [f"原始响应: {response_text[:200]}..."]
                }

            return report_json

        except Exception as e:
            print(f"评估过程出错: {e}")
            return {
                "score": 0,
                "summary": f"评估服务发生错误: {str(e)}",
                "coverage_gap": [],
                "logic_issues": [],
                "duplicates": [],
                "suggestions": ["请检查网络连接或 API Key 配额"]
            }
