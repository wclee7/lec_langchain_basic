# week8_03_practical_tools.py
"""실용적인 도구 예제"""

from langchain_core.tools import tool
from datetime import datetime
import json

@tool
def get_current_time() -> str:
    """현재 날짜와 시간을 반환합니다."""
    now = datetime.now()
    return now.strftime("%Y년 %m월 %d일 %H시 %M분")

@tool
def save_note(content: str) -> str:
    """메모를 파일에 저장합니다.
    
    Args:
        content: 저장할 메모 내용
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"note_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return f"메모 저장 완료: {filename}"
    except Exception as e:
        return f"저장 실패: {e}"

@tool
def read_note(filename: str) -> str:
    """저장된 메모를 읽습니다.
    
    Args:
        filename: 읽을 파일명
    """
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        return f"메모 내용:\n{content}"
    except FileNotFoundError:
        return f"파일을 찾을 수 없습니다: {filename}"
    except Exception as e:
        return f"읽기 실패: {e}"

# 테스트
print("=== 실용적인 도구 테스트 ===\n")

# 1. 현재 시간
time = get_current_time.invoke({})
print(f"1. {time}\n")

# 2. 메모 저장
save_result = save_note.invoke("Agent 학습 중입니다.")
print(f"2. {save_result}\n")

# 3. 메모 읽기 (파일명은 위에서 생성된 것 사용)
# read_result = read_note.invoke("note_20240322_153000.txt")
# print(f"3. {read_result}")