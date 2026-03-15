# week4_01_no_memory.py
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")

# 첫 번째 질문
response1 = llm.invoke("내 이름은 이우철이야")
print("AI:", response1)

# 두 번째 질문
response2 = llm.invoke("내 이름이 뭐였지?")
print("AI:", response2)
# 결과: AI가 이름을 기억하지 못함!
