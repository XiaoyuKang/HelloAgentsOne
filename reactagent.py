import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict, Optional
from Client import HelloAgentsLLM
from toolexecutor import ToolExecutor
import re
import json
from Tools.search import search
from Tools.calculator import calculate

load_dotenv()

# ReAct 提示词模板（JSON 格式版本）
REACT_PROMPT_TEMPLATE_JSON = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下 JSON 格式进行回应:
```json
{{
  "thought": "你的思考过程，用于分析问题、拆解任务和规划下一步行动",
  "action_type": "tool" 或 "finish",
  "tool_name": "工具名称（当 action_type 为 tool 时）",
  "tool_input": "工具输入（当 action_type 为 tool 时）",
  "final_answer": "最终答案（当 action_type 为 finish 时）"
}}
```

注意：
- action_type 为 "tool" 时，提供 tool_name 和 tool_input
- action_type 为 "finish" 时，提供 final_answer
- 只返回 JSON，不要其他文字

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""

# 原始 ReAct 提示词模板（正则解析版本）
REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""

class ReActAgent:
    def __init__(self, llm_client: HelloAgentsLLM, tool_executor: ToolExecutor, max_steps: int=5, use_json: bool=True):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []
        self.use_json = use_json  # 使用 JSON 解析方式

    def run(self, question: str):
        """
        运行ReAct Agent来回答问题
        :param question:
        :return:
        """
        self.history = [] # 每次运行前清空历史记录
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\nStep {current_step}:")

            toos_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)

            # 根据解析方式选择提示词模板
            template = REACT_PROMPT_TEMPLATE_JSON if self.use_json else REACT_PROMPT_TEMPLATE
            prompt = template.format(tools=toos_desc, question=question, history=history_str)

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages, stream=True)
            if not response_text:
                print("No response from the model.")
                break

            # 根据解析方式选择解析方法
            if self.use_json:
                parsed_result = self._parse_output_json(response_text)
                if not parsed_result:
                    print("警告：JSON 解析失败，流程终止。")
                    break
                thought = parsed_result.get("thought", "")
                action_type = parsed_result.get("action_type", "")
                tool_name = parsed_result.get("tool_name", "")
                tool_input = parsed_result.get("tool_input", "")
                final_answer = parsed_result.get("final_answer", "")

                print(f"🤔 思考: {thought}")

                if action_type == "finish":
                    print(f"🎉 最终答案: {final_answer}")
                    return final_answer
                elif action_type == "tool":
                    if not tool_name or not tool_input:
                        self.history.append("Observation: JSON格式正确但缺少必要字段。")
                        continue
                    print(f"🎬 行动: {tool_name}[{tool_input}]")
                    tool_function = self.tool_executor.getTool(tool_name)
                    observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"
                    print(f"👀 观察: {observation}")
                    self.history.append(f"Action: {tool_name}[{tool_input}]")
                    self.history.append(f"Observation: {observation}")
                else:
                    self.history.append(f"Observation: 未知的action_type: {action_type}")
                    continue
            else:
                # 原有的正则解析方式
                thought, action = self._parse_output(response_text)
                if thought:
                    print(f"🤔 思考: {thought}")
                if not action:
                    print("警告：未能解析出有效的Action，流程终止。")
                    break

                if action.startswith("Finish"):
                    final_answer = self._parse_action_input(action)
                    print(f"🎉 最终答案: {final_answer}")
                    return final_answer

                tool_name, tool_input = self._parse_action(action)
                if not tool_name or not tool_input:
                    self.history.append("Observation: 无效的Action格式，请检查。")
                    continue

                print(f"🎬 行动: {tool_name}[{tool_input}]")
                tool_function = self.tool_executor.getTool(tool_name)
                observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"

                print(f"👀 观察: {observation}")

                self.history.append(f"Action: {action}")
                self.history.append(f"Observation: {observation}")

        print("达到最大步数限制，流程终止。")
        return None

    def _parse_output(self, text: str):
        # Thought: 匹配到 Action: 或文本末尾
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        # Action: 匹配到文本末尾
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text:str):
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        return (match.group(1), match.group(2)) if match else (None, None)

    def _parse_action_input(self, action_text:str):
        match = re.match(r"Finish\[(.*)\]", action_text, re.DOTALL)
        return match.group(1) if match else ""

    def _parse_output_json(self, text: str) -> Optional[Dict]:
        """
        使用 JSON 格式解析输出
        :param text: 模型输出的文本
        :return: 解析后的字典，失败返回 None
        """
        # 尝试提取 JSON 代码块
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 如果没有代码块标记，尝试直接解析整个文本
            json_str = text.strip()

        try:
            # 解析 JSON
            parsed = json.loads(json_str)
            # 验证必要字段
            if "action_type" not in parsed:
                print("JSON 中缺少 action_type 字段")
                return None

            if parsed["action_type"] == "tool":
                if "tool_name" not in parsed or "tool_input" not in parsed:
                    print("tool 类型缺少必要字段")
                    return None
            elif parsed["action_type"] == "finish":
                if "final_answer" not in parsed:
                    print("finish 类型缺少 final_answer 字段")
                    return None
            else:
                print(f"未知的 action_type: {parsed['action_type']}")
                return None

            return parsed

        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}")
            return None
        except Exception as e:
            print(f"解析过程中发生错误: {e}")
            return None

if __name__ == "__main__":
    llm = HelloAgentsLLM()
    tool_executor = ToolExecutor()
    search_desc = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTools("search", search_desc, search)

    # 注册计算器工具
    calculator_desc = "一个数学计算工具。当你需要计算包含加减乘除、括号、幂运算等的复杂数学表达式时使用此工具。"
    tool_executor.registerTools("calculator", calculator_desc, calculate)

    print("="*60)
    print("测试 1: 数学计算问题 (JSON 格式解析)")
    print("="*60)
    math_question = "计算 (123 + 456) × 789/12 = ? 的结果"
    agent_json = ReActAgent(llm_client=llm, tool_executor=tool_executor, use_json=True)
    result_json = agent_json.run(math_question)

    print("\n\n")
    print("="*60)
    print("测试 2: 数学计算问题 (正则表达式解析)")
    print("="*60)
    agent_regex = ReActAgent(llm_client=llm, tool_executor=tool_executor, use_json=False)
    result_regex = agent_regex.run(math_question)

    print("\n\n")
    print("="*60)
    print("测试 3: 搜索问题 (JSON 格式解析)")
    print("="*60)
    search_question = "《水浒传》中高俅的人物特点是什么。哪些情节可以体现。"
    agent_json2 = ReActAgent(llm_client=llm, tool_executor=tool_executor, use_json=True)
    result_json2 = agent_json2.run(search_question)

    print("\n\n")
    print("="*60)
    print("解析方式对比")
    print("="*60)
    print("JSON 格式解析:")
    print("优点:")
    print("  - 结构化清晰，易于解析和验证")
    print("  - 对内容中的特殊字符（换行、引号等）更容忍")
    print("  - 便于错误诊断和调试")
    print("  - 可扩展性强，易于添加新字段")
    print("缺点:")
    print("  - 对模型要求较高，需要准确输出JSON格式")
    print("  - 输出稍长，增加token消耗")
    print("  - 某些模型可能不如自然语言格式自然")
    print()
    print("正则表达式解析:")
    print("优点:")
    print("  - 输出格式更简洁，节省token")
    print("  - 对模型的要求相对较低")
    print("  - 更接近人类的自然表达方式")
    print("缺点:")
    print("  - 格式过于严格，容错性差")
    print("  - 特殊字符容易破坏匹配")
    print("  - 难以扩展和维护")
    print("  - 错误难以诊断和调试")



