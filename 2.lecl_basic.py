from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser

# LLM 초기화
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 프롬프트 템플릿
prompt = PromptTemplate(
    input_variables=["product"],
    template="{product}의 특징을 3가지만 간단히 설명해주세요."
)

# 출력 파서
output_parser = StrOutputParser()

# 체인 구성 (LCEL 방식)
chain = prompt | llm | output_parser

# 실행
result = chain.invoke({"product": "개발자"})
print(result)