from typing import Dict, Any
from Tools.search import search

class ToolExecutor:
    """
    一个工具执行器，负责管理和执行工具。
    """
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def registerTools(self, name: str, description: str, func: callable):
        """
        向工具箱注册一个新工具
        :param name:
        :param description:
        :param func:
        :return:
        """
        if name in self.tools:
            print(f"Tool {name} already exists, overwriting it")
        self.tools[name] = {"description": description, "func": func}
        print(f"Registered tool {name}")

    def getTool(self, name: str) -> callable:
        """
        获取指定名称的工具函数
        """
        return self.tools.get(name,{}).get("func")

    def getAvailableTools(self) -> str:
        """
        获取所有可用工具的格式化描述字符
        """
        return "\n".join([
            f"- {name}: {info['description']}"
            for name, info in self.tools.items()
        ])

# --- 工具初始化与使用示例 ---
if __name__ == '__main__':
    # 1.初始化工具执行器
    tool_executor = ToolExecutor()

    # 2.注册实战搜索工具
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTools("search", search_description, search)

    # 3. 打印可用工具
    print("Available tools:\n")
    print(tool_executor.getAvailableTools())

    # 4.调用工具
    print("\n--- 执行 Action: Search['华为的最新产品有哪些'] ---")
    tool_name = "search"
    tool_input = "华为的最新产品有哪些"

    tool_function = tool_executor.getTool(tool_name)
    if tool_function:
        observation = tool_function(tool_input)
        print(observation)
    else:
        print(f"No such tool named {tool_name}")
