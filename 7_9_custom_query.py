# week7_09_custom_query_generator.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

documents = [
    Document(page_content="재택근무는 주 2회까지 가능합니다."),
    Document(page_content="재택근무 시 업무 시작/종료를 메신저로 체크인해야 합니다."),
    Document(page_content="재택근무 신청은 전날 오후 5시까지 해야 합니다."),
    Document(page_content="긴급 상황 시 재택근무도 사무실 출근 요청 가능합니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)

# 커스텀 쿼리 생성 프롬프트
query_generator_prompt = ChatPromptTemplate.from_template("""다음 질문을 3가지 다른 방식으로 재표현하세요.

원본 질문: {original_query}

재표현된 질문들 (한 줄씩):
1.""")

def generate_multi_queries(original_query):
    """질문을 여러 방식으로 생성"""
    chain = query_generator_prompt | llm
    response = chain.invoke({"original_query": original_query})
    
    # 응답 파싱
    queries = [original_query]  # 원본 포함
    lines = response.strip().split('\n')
    for line in lines:
        cleaned = line.strip()
        # 숫자와 점 제거
        if cleaned and cleaned[0].isdigit():
            query_text = cleaned.split('.', 1)[-1].strip()
            if query_text:
                queries.append(query_text)
    
    return queries[:4]  # 최대 4개

# 실행
original_query = "재택근무 어떻게 하나요?"

print(f"원본 질문: {original_query}\n")

# 질문 생성
multi_queries = generate_multi_queries(original_query)
print("=== 생성된 질문들 ===")
for i, q in enumerate(multi_queries, 1):
    print(f"{i}. {q}")

# 각 질문으로 검색
print("\n=== 검색 결과 ===")
all_docs = []
seen = set()

for query in multi_queries:
    results = vectorstore.similarity_search(query, k=2)
    for doc in results:
        if doc.page_content not in seen:
            all_docs.append(doc)
            seen.add(doc.page_content)

for i, doc in enumerate(all_docs, 1):
    print(f"{i}. {doc.page_content}")