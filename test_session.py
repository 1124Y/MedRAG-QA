from database import save_qa, list_history, delete_session

class FakeNode:
    def __init__(self, source, text):
        self.metadata = {"source": source}
        self.text = text

node = FakeNode("demo_medicine.txt", "高血压常用药物包括氨氯地平。")

save_qa("会话A的问题1", "回答1", [node], session_id="session-A")
save_qa("会话A的问题2", "回答2", [node], session_id="session-A")
save_qa("会话B的问题", "回答B", [node], session_id="session-B")

print("=== session-A 的历史 ===")
for r in list_history("session-A"):
    print(f"  [{r.id}] {r.question}")

print("=== session-B 的历史 ===")
for r in list_history("session-B"):
    print(f"  [{r.id}] {r.question}")

n = delete_session("session-A")
print(f"删除 session-A 共 {n} 条")
print("删除后 session-A 剩余:", len(list_history("session-A")))
