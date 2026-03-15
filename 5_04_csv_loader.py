# week5_04_csv_loader.py
from langchain_community.document_loaders import CSVLoader
import csv

# 샘플 CSV 생성
employees = [
    ["이름", "부서", "직위", "입사일"],
    ["김개발", "개발팀", "주니어 개발자", "2026-01-05"],
    ["이마케", "마케팅팀", "마케팅 매니저", "2025-04-03"],
    ["박영업", "영업팀", "영업 이사", "2020-02-13"],
    ["정인사", "인사팀", "HR 담당자", "2024-12-23"],
]

with open("employees.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(employees)

# CSV 로드
loader = CSVLoader(
    file_path="employees.csv",
    encoding="utf-8",
    csv_args={"delimiter": ","}
)
documents = loader.load()

print(f"직원 수: {len(documents)}")
for i, doc in enumerate(documents):
    print(f"\n직원 {i+1}:")
    print(doc.page_content)
    print(f"메타데이터: {doc.metadata}")