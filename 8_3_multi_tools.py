# week8_03_multiple_tools.py
from langchain_core.tools import tool
from datetime import datetime

@tool
def get_current_time() -> str:
    """현재 시간을 반환합니다."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

@tool
def string_length(text: str) -> str:
    """문자열의 길이를 반환합니다.
    
    Args:
        text: 길이를 측정할 문자열
    """
    return f"'{text}'의 길이: {len(text)} 문자"

@tool
def reverse_string(text: str) -> str:
    """문자열을 역순으로 뒤집습니다.
    
    Args:
        text: 뒤집을 문자열
    """
    return text[::-1]

# 도구 리스트
tools = [get_current_time, string_length, reverse_string]

print("=== 사용 가능한 도구 ===\n")
for tool in tools:
    print(f"- {tool.name}: {tool.description}")

print("\n=== 도구 실행 예시 ===\n")

# 시간 조회
time_result = get_current_time.invoke({})
print(f"현재 시간: {time_result}")

# 문자열 길이
length_result = string_length.invoke({"text": "LangChain"})
print(f"{length_result}")

# 문자열 뒤집기
reverse_result = reverse_string.invoke({"text": "Agent"})
print(f"뒤집기: {reverse_result}")
