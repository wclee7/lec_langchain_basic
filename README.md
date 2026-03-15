# LangChain 입문 및 실습 가이드 (LangChain Lecture Samples)

이 프로젝트는 LangChain의 핵심 개념부터 실제 애플리케이션 구축에 필요한 고급 기술(RAG, Memory 관리 등)까지 단계별로 학습할 수 있는 예제 코드 모음입니다.

본 예제들은 **Ollama(Local LLM)**를 기반으로 동작하며, 가벼운 모델인 `qwen3:1.7b`를 기본으로 사용하도록 구성되어 있습니다.

---

## 🛠 1. 환경 설정 (Setup Guide)

### 1-1. 가상환경 활성화 (Windows)
본 프로젝트는 `llm_env` 가상환경을 포함하고 있습니다.
```powershell
.\llm_env\Scripts\activate
```

### 1-2. 필수 라이브러리 설치
가상환경 활성화 후 다음 명령어로 필요한 패키지를 설치할 수 있습니다.
```bash
pip install langchain langchain-ollama pypdf beautifulsoup4 pandas
```

### 1-3. Ollama 모델 준비
로컬에서 LLM을 구동하기 위해 [Ollama](https://ollama.com/)가 설치되어 있어야 하며, 다음 모델을 다운로드해야 합니다.
```bash
ollama run qwen3:1.7b
```

---

## 📚 2. 단계별 학습 커리큘럼

### 🟢 Phase 0~1: 기초 및 환경 확인
- `0.install_check.py`: 설치된 라이브러리 버전 및 import 가능 여부 확인
- `1_1.hello.py`: LangChain과 Ollama를 이용한 첫 번째 호출 테스트
- `1_2.강좌소개.py`: 전체 강좌의 흐름과 목적 소개

### 🟡 Phase 2: LCEL (LangChain Expression Language) & Chain
- `2.lecl_basic.py`: LangChain의 핵심인 파이프(`|`) 연산자를 이용한 기본 체인 구성
- `2-2.sequencial_chain.py`: 순차적으로 실행되는 체인 (A의 출력을 B의 입력으로)
- `2_3.parallel_chain.py`: 여러 개의 작업을 동시에 병렬로 처리하는 방식
- `2_4.conditional_chain.py`: 특정 조건에 따라 다른 경로의 체인을 실행하는 방법
- `2_5.email_system.py`: 실무 예제 - 이메일 분류 및 자동 답장 시스템

### 🟠 Phase 3: 프롬프트 엔지니어링 (Prompt Template)
- `3_1.template_basic.py`: 프롬프트 템플릿의 기본 사용법
- `3_2.multiple_variables.py`: 여러 개의 변수를 동적으로 할당하는 템플릿
- `3_3.structured_prompt.py`: 구조화된 답변을 유도하는 프롬프트 기법
- `3_5.email_assist.py`: 상황별 이메일 작성을 돕는 어시스턴트 예제

### 🔴 Phase 4: 메모리 관리 (Conversation Memory)
- `4_2.buffer_memory_basic.py`: 대화 내용을 기억하는 가장 기본적인 버퍼 메모리
- `4_3.buffer_memory_fixed.py`: 최신 라이브러리 버전에 맞춘 안정적인 메모리 구현법
- `4_05_session_management.py`: 사용자 세션별로 대화 기록을 관리하는 실전 기술
- `4_11_conversation_summary.py`: 긴 대화 내용을 요약하여 문맥을 유지하는 기법

### 🔵 Phase 5: RAG (Retrieval Augmented Generation) 기초
- `5_03.pdf_loader.py` ~ `5_6.directory_loader.py`: 다양한 소스(PDF, CSV, Web, TXT)에서 문서 로드
- `5_8.char_split.py` ~ `5_10.document_splitter.py`: 문서를 효과적으로 쪼개는 텍스트 분할(Chunking) 기법
- `5_11.metadata.py`: 문서 검색 품질을 높이기 위한 메타데이터 활용법
- `5_12.metadata_filter.py`: 특정 조건으로 문서를 필터링하여 검색하는 방법

---

## 🚀 3. 실행 방법 (Usage)

각 단계별 `.py` 파일을 실행하여 결과를 확인할 수 있습니다.
```bash
python 2.lecl_basic.py
```

---

## 📂 4. 주요 데이터 파일
- `조직도_및_복지.pdf`: RAG 실습을 위한 회사 복지 가이드 문서
- `employees.csv`: 직원 정보 데이터 로드 실습용
- `company_docs/`: 실무 시나리오 실습을 위한 문서 모음

---

