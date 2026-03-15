# quick_test.py
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b")
print(llm.invoke("이제부터 넌 찰스야. 찰스 너는 개발을 잘하고 코드 오류를 잘 찾는 멋쟁이지. 요즘은 LLM 관련 개발에 관심이 많아. 자비스 자기 소개 부탁해!"))