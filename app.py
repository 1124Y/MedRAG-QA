import json
import uuid

from flask import Flask, jsonify, render_template_string, request
from sqlalchemy.orm import sessionmaker
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever

from database import Base, engine, QAHistory, save_qa, list_history, delete_session
from article_resolver import resolve_articles

app = Flask(__name__)
SessionLocal = sessionmaker(bind=engine)
STORE_DIR = "data/faiss_index"

Base.metadata.create_all(engine)


def ensure_columns():
    with engine.begin() as conn:
        try:
            conn.exec_driver_sql("ALTER TABLE qa_history ADD COLUMN article_links TEXT")
        except Exception:
            pass


ensure_columns()

# 模型与索引只加载一次
llm = Ollama(model="qwen2.5:7b-instruct", request_timeout=180.0)
embed = OllamaEmbedding(model_name="bge-m3")
index = load_index_from_storage(
    StorageContext.from_defaults(persist_dir=STORE_DIR),
    embed_model=embed,
)
nodes = [
    n for n in index.storage_context.docstore.docs.values()
    if isinstance(n, TextNode)
]
bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10)
vector = index.as_retriever(similarity_top_k=10)
retriever = QueryFusionRetriever(
    retrievers=[vector, bm25],
    llm=llm,
    mode="reciprocal_rerank",
    num_queries=1,
    similarity_top_k=3,
)

REF_WORDS = ("它", "这", "那", "该", "上述", "这个", "那个", "呢", "吗", "还有", "另外", "继续", "再")


def rewrite_query(question, history):
    """把同窗口内的追问改写成自包含问题，避免多话题串台"""
    if not history or not any(w in question for w in REF_WORDS):
        return question
    recent = "\n".join(
        f"用户：{h.question}\n助手：{h.answer[:120]}" for h in history[-3:]
    )
    prompt = (
        "你是查询改写模块。请根据对话历史，把用户最新输入改写成能脱离上下文"
        "独立理解的问题。只输出改写后的问题，不要解释，不要加引号。\n\n"
        f"对话历史：\n{recent}\n\n用户最新输入：{question}\n改写后的问题："
    )
    try:
        q = str(llm.complete(prompt)).strip().strip('"').strip("'")
        return q if q and len(q) < 300 else question
    except Exception:
        return question


def answer_with_context(question, source_nodes):
    context = "\n\n".join(
        f"[{i + 1}] {n.node.get_content()}" for i, n in enumerate(source_nodes)
    )
    prompt = (
        "你是基于检索结果的医学知识问答助手。请严格依据参考资料回答用户问题；"
        "若资料中没有足够依据，请回答“知识库中未找到相关内容”，不要编造。"
        "回答简洁、专业、有条理，不要提及资料编号，不要输出链接。\n\n"
        f"参考资料：\n{context}\n\n用户问题：{question}\n回答："
    )
    return str(llm.complete(prompt)).strip()


@app.post("/ask")
def ask():
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    session_id = (data.get("session_id") or "").strip() or str(uuid.uuid4())
    if not question:
        return jsonify({"error": "问题不能为空"}), 400

    history = list_history(session_id=session_id, limit=6)
    rewritten = rewrite_query(question, history)
    source_nodes = retriever.retrieve(rewritten)
    answer = answer_with_context(rewritten, source_nodes)
    articles = resolve_articles(answer, source_nodes)

    save_qa(question, answer, source_nodes, session_id=session_id)
    with SessionLocal() as db:
        row = (
            db.query(QAHistory)
            .filter(QAHistory.session_id == session_id)
            .order_by(QAHistory.id.desc())
            .first()
        )
        if row:
            row.article_links = json.dumps(articles, ensure_ascii=False)
            db.commit()

    return jsonify({
        "session_id": session_id,
        "answer": answer,
        "articles": articles,
    })


@app.get("/history/<session_id>")
def history(session_id):
    rows = list_history(session_id=session_id, limit=50)
    result = []
    for r in reversed(rows):
        try:
            links = json.loads(getattr(r, "article_links", None) or "[]")
        except Exception:
            links = []
        result.append({
            "id": r.id,
            "question": r.question,
            "answer": r.answer,
            "articles": links,
        })
    return jsonify(result)


@app.get("/sessions")
def sessions():
    with SessionLocal() as db:
        rows = db.query(QAHistory).order_by(QAHistory.id.asc()).all()
    first = {}
    for r in rows:
        if r.session_id not in first:
            first[r.session_id] = r.question
    return jsonify([
        {"session_id": sid, "title": q[:30]}
        for sid, q in first.items()
    ])


@app.delete("/sessions/<session_id>")
def remove_session(session_id):
    delete_session(session_id)
    return jsonify({"ok": True})


@app.get("/")
def index():
    return render_template_string(HTML)


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MedRAG-QA 医学知识智能问答</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#f4f6f9;color:#1f2937}
  .app{display:flex;height:100vh}
  aside{width:230px;background:#fff;border-right:1px solid #e5e7eb;display:flex;flex-direction:column}
  aside h1{font-size:17px;margin:18px 16px 12px;color:#0f766e}
  .btn{border:1px solid #d1d5db;background:#fff;border-radius:8px;padding:8px 10px;cursor:pointer;font-size:13px;margin:0 16px 8px}
  .btn:hover{background:#f0fdfa;border-color:#0f766e}
  .btn-danger{color:#dc2626}
  .list{flex:1;overflow:auto;padding:0 10px 10px}
  .item{display:flex;align-items:center;justify-content:space-between;padding:9px 8px;border-radius:8px;font-size:13px;cursor:pointer}
  .item:hover{background:#f3f4f6}
  .item.active{background:#ccfbf1;color:#0f766e}
  .item span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px}
  .del{color:#9ca3af;font-size:15px;padding:0 4px}
  .del:hover{color:#dc2626}
  main{flex:1;display:flex;flex-direction:column}
  .top{padding:12px 20px;background:#fff;border-bottom:1px solid #e5e7eb;font-size:13px;color:#6b7280;display:flex;justify-content:space-between}
  .chat{flex:1;overflow:auto;padding:24px;max-width:860px;width:100%;margin:0 auto}
  .msg{margin-bottom:18px;display:flex}
  .msg.user{justify-content:flex-end}
  .bubble{max-width:78%;padding:12px 16px;border-radius:14px;line-height:1.75;white-space:pre-wrap;font-size:14px}
  .user .bubble{background:#0f766e;color:#fff;border-bottom-right-radius:4px}
  .bot .bubble{background:#fff;border:1px solid #e5e7eb;border-bottom-left-radius:4px}
  .links{margin-top:10px;padding-top:8px;border-top:1px dashed #e5e7eb;font-size:13px}
  .links a{display:inline-block;margin:3px 10px 3px 0;color:#1d4ed8;text-decoration:none}
  .links a:hover{text-decoration:underline}
  .loading{display:flex;align-items:center;gap:8px;color:#6b7280;font-size:13px;margin:4px 0 18px}
  .spinner{width:16px;height:16px;border:2px solid #d1d5db;border-top-color:#0f766e;border-radius:50%;animation:spin .8s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  .inputbar{padding:14px 20px;background:#fff;border-top:1px solid #e5e7eb;display:flex;gap:10px;max-width:900px;width:100%;margin:0 auto}
  textarea{flex:1;resize:none;height:46px;padding:12px;border:1px solid #d1d5db;border-radius:10px;font-size:14px;font-family:inherit}
  .send{background:#0f766e;color:#fff;border:none;border-radius:10px;padding:0 24px;cursor:pointer;font-size:14px}
  .send:disabled{opacity:.6;cursor:not-allowed}
</style>
</head>
<body>
<div class="app">
  <aside>
    <h1>医学知识智能问答</h1>
    <button class="btn" onclick="newSession()">+ 新会话</button>
    <button class="btn btn-danger" onclick="clearCurrent()">删除当前记录</button>
    <div class="list" id="sessions"></div>
  </aside>
  <main>
    <div class="top"><span>医学知识智能问答 · 本地 RAG</span><span id="sid"></span></div>
    <div class="chat" id="chat"></div>
    <div class="inputbar">
      <textarea id="q" placeholder="请输入医学问题，Enter 发送，Shift+Enter 换行"></textarea>
      <button class="send" id="send" onclick="send()">发送</button>
    </div>
  </main>
</div>
<script>
let sid = sessionStorage.getItem('medrag_sid');
if (!sid) { sid = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now())); sessionStorage.setItem('medrag_sid', sid); }

function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function bubble(role, q, a, links){
  const div=document.createElement('div'); div.className='msg '+role;
  let html='<div class="bubble">';
  if(role==='user'){ html+=esc(q); }
  else{
    html+=esc(a);
    if(links && links.length){
      html+='<div class="links">参考文章：';
      links.forEach(x=>{html+='<a href="'+esc(x.url)+'" target="_blank" rel="noopener">'+esc(x.title)+'</a>';});
      html+='</div>';
    }
  }
  html+='</div>'; div.innerHTML=html;
  document.getElementById('chat').appendChild(div);
  document.getElementById('chat').scrollTop=1e9;
}
async function loadHistory(){
  document.getElementById('chat').innerHTML='';
  const r=await fetch('/history/'+sid); const rows=await r.json();
  document.getElementById('sid').textContent=rows.length ? rows[0].question.slice(0,30) : '';
  rows.forEach(x=>{
    bubble('user',x.question);
    bubble('bot',x.question,x.answer,x.articles);
  });
}
async function loadSessions(){
  const r=await fetch('/sessions'); const list=await r.json();
  const el=document.getElementById('sessions'); el.innerHTML='';
  list.forEach(item=>{
    const d=document.createElement('div');
    d.className='item'+(item.session_id===sid?' active':'');
    d.innerHTML='<span title="'+esc(item.title)+'">'+esc(item.title)+'</span><span class="del" title="删除">×</span>';
    d.onclick=(e)=>{if(e.target.classList.contains('del')){delSession(item.session_id,e);}else{switchSession(item.session_id);}};
    el.appendChild(d);
  });
}
function switchSession(s){ sid=s; sessionStorage.setItem('medrag_sid',s); loadHistory(); loadSessions(); }
function newSession(){ sid=(crypto.randomUUID?crypto.randomUUID():String(Date.now())); sessionStorage.setItem('medrag_sid',sid); loadHistory(); loadSessions(); }
async function delSession(s,e){ e.stopPropagation(); await fetch('/sessions/'+s,{method:'DELETE'}); if(s===sid)newSession(); else loadSessions(); }
async function clearCurrent(){ await fetch('/sessions/'+sid,{method:'DELETE'}); loadHistory(); loadSessions(); }
async function send(){
  const inp=document.getElementById('q'); const q=inp.value.trim(); if(!q)return;
  inp.value=''; document.getElementById('send').disabled=true;
  bubble('user',q);
  const load=document.createElement('div');
  load.className='loading'; load.id='loading';
  load.innerHTML='<span class="spinner"></span><span>正在检索知识库并生成回答…</span>';
  document.getElementById('chat').appendChild(load);
  document.getElementById('chat').scrollTop=1e9;
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,session_id:sid})});
    const d=await r.json();
    load.remove();
    bubble('bot',q,d.answer,d.articles);
    loadSessions();
  }catch(e){ load.remove(); bubble('bot',q,'请求失败：'+e,''); }
  document.getElementById('send').disabled=false;
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
loadHistory(); loadSessions();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
