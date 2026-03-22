import sqlite3

def init_db():
    conn = sqlite3.connect('company.db')
    cursor = conn.cursor()
    
    # 사원 테이블 생성
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY,
        name TEXT,
        department TEXT,
        position TEXT
    )
    ''')
    
    # 데이터 삽입
    employees = [
        (101, '이개발', '개발팀', '대리'),
        (102, '김인사', '인사팀', '과장'),
        (103, '박디자', 'UI팀', '사원')
    ]
    cursor.executemany('INSERT OR REPLACE INTO employees VALUES (?,?,?,?)', employees)
    
    conn.commit()
    conn.close()
    print("company.db 생성 완료!")

if __name__ == "__main__":
    init_db()