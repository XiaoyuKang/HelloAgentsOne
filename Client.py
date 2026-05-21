import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

class HelloAgentsLLM:
    """
    A class for interacting with the OpenAI API.
    支持流式和非流式响应
    """
    def __init__(self, model:str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        self.model = model or os.getenv("LLM_MODEL_ID")
        self.apiKey = apiKey or os.getenv("LLM_API_KEY")
        self.baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        self.timeout = timeout or os.getenv("LLM_TIMEOUT", 60)

        if not all([self.model, self.apiKey, self.baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")

        self.client = OpenAI(api_key=self.apiKey, base_url=self.baseUrl, timeout=int(self.timeout))

    def think(self, messages: List[Dict[str, str]], temperature: float = 0, stream: bool = True) -> str:
        """
        调用大语言模型进行思考，并返回其响应。
        :param messages: 对话消息列表
        :param temperature: 控制响应的随机性
        :param stream: 是否使用流式响应模式
        :return: 模型响应内容
        """
        print(f"🧠 正在调用 {self.model} 模型（{'流式' if stream else '非流式'}）...")
        try:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                temperature = temperature,
                stream = stream
            )

            print("✅ 大语言模型响应成功:")

            # 根据stream参数选择处理方式
            if stream:
                # 处理流式响应
                collected_content = []
                for chunk in response:
                    if not chunk.choices:
                        continue
                    content = chunk.choices[0].delta.content or ""
                    if content is not None:
                        print(content, end="", flush=True)
                        collected_content.append(content)
                print("\n")
                return "".join(collected_content)
            else:
                # 处理非流式响应
                content = response.choices[0].message.content
                print(content)
                print("\n")
                return content

        except Exception as e:
            print(f"❌ 发生错误: {e}")
            return None


# --- 客户端使用示例 ---
if __name__ == "__main__":
    try:
        llm = HelloAgentsLLM()

        example_messages = [
                {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "写一个桶排序算法"}
        ]

        print("--- 调用LLM（流式模式）---")
        responseText = llm.think(example_messages, stream=True)
        if responseText:
            print("\n\n--- LLM的响应（流式）---")
            print(responseText)

        print("\n" + "="*50 + "\n")

        print("--- 调用LLM（非流式模式）---")
        responseText2 = llm.think(example_messages, stream=False)
        if responseText2:
            print("\n\n--- LLM的响应（非流式）---")
            print(responseText2)

    except ValueError as e:
        print(f"❌ 发生错误: {e}")