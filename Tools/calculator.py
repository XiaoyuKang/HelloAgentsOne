import os
import re
from dotenv import load_dotenv

load_dotenv()

def calculate(expression: str) -> str:
    """
    计算数学表达式并返回结果
    支持基本运算符: +, -, *, /, (, ), %, **
    """
    print(f"🔢 正在执行计算器: {expression}")

    try:
        # 移除空格和换行
        expression = expression.replace(" ", "").replace("\n", "").replace("\t", "")

        # 替换乘号 × 和除号 ÷
        expression = expression.replace("×", "*").replace("÷", "/")

        # 验证表达式只包含安全的字符
        allowed_pattern = r'^[\d+\-*/().%**\s]+$'
        if not re.match(allowed_pattern, expression):
            return f"错误: 表达式包含不支持的字符: {expression}"

        # 验证括号匹配
        if expression.count('(') != expression.count(')'):
            return "错误: 括号不匹配"

        # 验证不为空
        if not expression.strip():
            return "错误: 表达式为空"

        # 使用 eval 计算表达式，限制可用的内置函数
        allowed_names = {
            "__builtins__": {
                "abs": abs,
                "round": round,
                "min": min,
                "max": max,
                "pow": pow,
                "sum": sum,
            }
        }

        result = eval(expression, allowed_names, {})

        # 格式化结果
        if isinstance(result, float):
            # 如果结果是浮点数，保留合理的小数位数
            if result.is_integer():
                result = int(result)
            else:
                result = round(result, 8)

        return f"计算结果: {result}"

    except ZeroDivisionError:
        return "错误: 除数不能为零"
    except SyntaxError:
        return f"错误: 表达式语法错误: {expression}"
    except OverflowError:
        return "错误: 计算结果溢出"
    except Exception as e:
        return f"计算时发生错误: {e}"


# --- 计算器测试 ---
if __name__ == "__main__":
    # 测试用例
    test_cases = [
        "(123 + 456) * 789 / 12",
        "2 ** 10",
        "100 % 7",
        "(15 + 25) * 3 - 50 / 2",
        "3.14 * 2 ** 2",
    ]

    print("计算器工具测试:")
    print("=" * 40)

    for test in test_cases:
        print(f"\n表达式: {test}")
        result = calculate(test)
        print(f"结果: {result}")
