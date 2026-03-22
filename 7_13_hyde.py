# week7_13_hyde.py
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 실제 문서
documents = [
    Document(page_content="연차는 입사 1년 후 연 15일 제공됩니다."),
    Document(page_content="병가는 연 10일 제공되며 진단서가 필요합니다."),
    Document(page_content="재택근무는 주 2회까지 가능합니다."),
]

vectorstore = Chroma.from_documents(documents, embeddings)

def generate_hypothetical_document(query):
    """질문에 대한 가상의 답변 문서 생성"""
    prompt = f"""다음 질문에 대한 답변을 문서 형식으로 작성하세요.
실제 정보가 아닌, 있을 법한 답변을 작성하세요.

질문: {query}

답변 문서:"""
    
    return llm.invoke(prompt)

# 일반 검색 vs HyDE
query = "휴가를 얼마나 쓸 수 있나요?"

print(f"질문: {query}\n")

# 1. 일반 검색 (질문으로 직접 검색)
print("=== 일반 검색 ===")
normal_results = vectorstore.similarity_search(query, k=2)
for i, doc in enumerate(normal_results, 1):
    print(f"{i}. {doc.page_content}")

# 2. HyDE (가상 문서 생성 후 검색)
print("\n=== HyDE ===")
hypothetical_doc = generate_hypothetical_document(query)
print(f"생성된 가상 문서:\n{hypothetical_doc}\n")

hyde_results = vectorstore.similarity_search(hypothetical_doc, k=2)
print("검색 결과:")
for i, doc in enumerate(hyde_results, 1):
    print(f"{i}. {doc.page_content}")