import sqlite3
import os
import sys
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("AdvancedDataAgent")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "enterprise.db")

@mcp.tool()
def get_project_and_dept_info(project_name: str) -> str:
    """프로젝트명을 입력받아 담당자(직급 포함)와 해당 부서의 예산을 조회합니다."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # 3중 Join: Projects -> Employees -> Departments
        query = """
        SELECT p.proj_name, e.name, e.position, e.dept_name, d.budget
        FROM projects p
        JOIN employees e ON p.lead_emp_id = e.emp_id
        JOIN departments d ON e.dept_name = d.dept_name
        WHERE p.proj_name LIKE ?
        """
        
        cursor.execute(query, (f"%{project_name}%",))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            p_name, e_name, pos, d_name, budget = result
            return (f"[{p_name}] 프로젝트 상세 리포트\n"
                    f"- 담당자: {e_name} {pos}\n"
                    f"- 소속 부서: {d_name}\n"
                    f"- 부서 가용 예산: {budget}만원")
        else:
            return f"'{project_name}' 프로젝트에 대한 정보를 찾을 수 없습니다."
            
    except Exception as e:
        return f"데이터 조회 오류: {str(e)}"

if __name__ == "__main__":
    # 서버 실행 시 시동 확인 로그 (stderr)
    print("--- Enterprise Join Agent Online ---", file=sys.stderr)
    mcp.run()