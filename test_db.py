from database import init_db, save_qa, list_history

init_db()
print("建表完成")

class FakeNode:
    def __init__(self, source, text):
        self.metadata = {"source": source}
        self.text = text

node = FakeNode("demo_medicine.txt", "高血压常用药物包括氨氯地平、缬沙坦。")
qa_id = save_qa("高血压用药？", "氨氯地平、缬沙坦等。", [node])
print("保存成功, ID =", qa_id)

for row in list_history():
    print(f"[{row.id}] {row.question} -> {row.answer}")
    for s in row.sources:
        print(f"     来源: {s.source_name}")
