# week8_02_basic_tools.py
"""기본 도구 정의 및 사용"""

from langchain_core.tools import tool

# 도구 정의
@tool
def calculator(expression: str) -> str:
    """수학 계산을 수행합니다.
    
    Args:
        expression: 계산할 수식 (예: "2 + 2", "10 * 5")
    """
    try:
        result = eval(expression)
        return f"계산 결과: {expression} = {result}"
    except Exception as e:
        return f"계산 오류: {e}"

@tool
def string_length(text: str) -> int:
    """문자열의 길이를 반환합니다.
    
    Args:
        text: 측정할 문자열
    """
    return len(text)

@tool
def reverse_string(text: str) -> str:
    """문자열을 뒤집습니다.
    
    Args:
        text: 뒤집을 문자열
    """
    return text[::-1]

# 도구 정보 확인
print("=== 정의된 도구 ===\n")
tools = [calculator, string_length, reverse_string]

for tool in tools:
    print(f"도구명: {tool.name}")
    print(f"설명: {tool.description}")
    print(f"파라미터: {tool.args}")
    print()

# 도구 실행
print("=== 도구 실행 ===\n")

result1 = calculator.invoke("2 + 2")
print(f"계산: {result1}")

result2 = string_length.invoke("LangChain")
print(f"길이: {result2}")

result3 = reverse_string.invoke("Agent")
print(f"뒤집기: {result3}")