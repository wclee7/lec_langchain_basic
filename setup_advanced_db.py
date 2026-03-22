import sqlite3
import os

def init_advanced_db():
    db_path = 'enterprise.db'
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 테이블 초기화 (기존 데이터 삭제 후 재생성)
    cursor.execute('DROP TABLE IF EXISTS projects')
    cursor.execute('DROP TABLE IF EXISTS employees')
    cursor.execute('DROP TABLE IF EXISTS departments')
    
    # 1. 부서 테이블 (부서명, 예산)
    cursor.execute('CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT, budget INTEGER)')
    
    # 2. 사원 테이블 (사원번호, 성함, 부서명, 직급) - 제공해주신 형식
    cursor.execute('CREATE TABLE employees (emp_id INTEGER PRIMARY KEY, name TEXT, dept_name TEXT, position TEXT)')
    
    # 3. 프로젝트 테이블 (프로젝트명, 담당 사원번호)
    cursor.execute('CREATE TABLE projects (proj_id INTEGER PRIMARY KEY, proj_name TEXT, lead_emp_id INTEGER)')
    
    # 데이터 삽입 (제공해주신 사원 정보 기준)
    departments = [(1, '개발팀', 8000), (2, '인사팀', 3000), (3, 'UI팀', 5000)]
    employees = [
        (101, '이개발', '개발팀', '대리'),
        (102, '김인사', '인사팀', '과장'),
        (103, '박디자', 'UI팀', '사원')
    ]
    projects = [
        (501, '차세대 ERP 구축', 101), 
        (502, '모바일 앱 개편', 103)
    ]
    
    cursor.executemany('INSERT INTO departments VALUES (?,?,?)', departments)
    cursor.executemany('INSERT INTO employees VALUES (?,?,?,?)', employees)
    cursor.executemany('INSERT INTO projects VALUES (?,?,?)', projects)
    
    conn.commit()
    conn.close()
    print(f"데이터 정합성 완료: {os.path.abspath(db_path)}")

if __name__ == "__main__":
    init_advanced_db()