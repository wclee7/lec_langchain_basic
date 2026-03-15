# week2_ch1_02_multiple_variables.py
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3:1.7b", temperature=0.7)

# 여러 변수를 가진 템플릿
prompt = PromptTemplate(
    input_variables=["product", "feature", "tone"],
    template="""당신은 {tone} 마케터입니다.
{product}의 {feature} 기능을 강조하는 광고 문구를 1개만 작성해주세요.

광고 문구:"""
)

# 체인 구성
chain = prompt | llm

# 다양한 조합으로 실행
combinations = [
    {"product": "스마트폰", "feature": "배터리", "tone": "전문적인"},
    {"product": "노트북", "feature": "성능", "tone": "친근한"},
    {"product": "이어폰", "feature": "노이즈캔슬링", "tone": "감성적인"}
]

for combo in combinations:
    print(f"\n{'='*60}")
    print(f"제품: {combo['product']} | 특징: {combo['feature']} | 톤: {combo['tone']}")
    print(f"{'='*60}")
    result = chain.invoke(combo)
    print(result)