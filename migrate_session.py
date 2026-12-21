import sqlite3

DB = "data/medical.db"
conn = sqlite3.connect(DB)
cur = conn.cursor()

# 检查 session_id 字段是否已存在
cur.execute("PRAGMA table_info(qa_history)")
columns = [row[1] for row in cur.fetchall()]

if "session_id" not in columns:
    cur.execute("ALTER TABLE qa_history ADD COLUMN session_id TEXT DEFAULT 'default'")
    conn.commit()
    print("已添加 session_id 字段，旧记录归入 default 会话")
else:
    print("session_id 字段已存在，无需迁移")

cur.execute("SELECT id, session_id FROM qa_history")
print("现有记录:", cur.fetchall())
conn.close()
