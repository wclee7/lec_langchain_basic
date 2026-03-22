import sqlite3
import os
import sys
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("DatabaseAgent")

# DB 파일의 절대 경로 설정
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "company.db")

@mcp.tool()
def query_employee_info(name: str) -> str:
    """사원 이름을 입력받아 부서와 직급 정보를 DB에서 조회합니다."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # SQL 실행 (신입 교육 포인트: 파라미터 바인딩을 통해 SQL Injection 방지)
        cursor.execute("SELECT department, position FROM employees WHERE name = ?", (name,))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return f"{name}님은 {result[0]} 소속이며 직급은 {result[1]}입니다."
        else:
            return f"'{name}' 사원을 찾을 수 없습니다."
            
    except Exception as e:
        return f"DB 조회 중 에러 발생: {str(e)}"

if __name__ == "__main__":
    print("--- Database MCP Server Starting ---", file=sys.stderr)
    mcp.run()