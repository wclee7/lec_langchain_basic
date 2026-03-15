# week5_01_without_rag.py
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# LLM에게 회사 내부 정보 질문
response = llm.invoke("우리 회사의 2024년 휴가 정책이 뭐야?")
print(response)
# 결과: LLM은 회사 내부 문서를 모르므로 답변 불가! > 헛소리 함....
