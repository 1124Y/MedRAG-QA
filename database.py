from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, selectinload

DB_PATH = "data/medical.db"
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class QAHistory(Base):
    """问答历史表"""
    __tablename__ = "qa_history"
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), default="default", index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.now)
    sources = relationship("SourceTrace", back_populates="qa", cascade="all, delete-orphan")


class SourceTrace(Base):
    """来源追溯表"""
    __tablename__ = "source_trace"
    id = Column(Integer, primary_key=True, autoincrement=True)
    qa_id = Column(Integer, ForeignKey("qa_history.id"))
    source_name = Column(String(255))
    chunk_text = Column(Text)
    qa = relationship("QAHistory", back_populates="sources")


class KnowledgeMeta(Base):
    """知识库状态表"""
    __tablename__ = "knowledge_meta"
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_name = Column(String(255))
    chunk_count = Column(Integer, default=0)
    source_type = Column(String(50))
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


def init_db():
    Base.metadata.create_all(engine)


def save_qa(question, answer, source_nodes, session_id="default"):
    """保存一次问答及其引用来源，返回记录 ID"""
    session = SessionLocal()
    qa = QAHistory(question=question, answer=str(answer), session_id=session_id)
    for node in source_nodes:
        qa.sources.append(SourceTrace(
            source_name=node.metadata.get("source", "未知"),
            chunk_text=node.text[:500],
        ))
    session.add(qa)
    session.commit()
    qa_id = qa.id
    session.close()
    return qa_id


def list_history(session_id="default", limit=20):
    """查询某会话的历史问答（含来源），按时间倒序"""
    session = SessionLocal()
    rows = (
        session.query(QAHistory)
        .options(selectinload(QAHistory.sources))
        .filter(QAHistory.session_id == session_id)
        .order_by(QAHistory.created_at.desc())
        .limit(limit)
        .all()
    )
    session.close()
    return rows


def delete_session(session_id):
    """删除整个会话的所有记录（级联删除来源）"""
    session = SessionLocal()
    rows = session.query(QAHistory).filter(QAHistory.session_id == session_id).all()
    for row in rows:
        session.delete(row)
    session.commit()
    count = len(rows)
    session.close()
    return count


def delete_one(qa_id):
    """删除单条问答记录"""
    session = SessionLocal()
    row = session.query(QAHistory).filter(QAHistory.id == qa_id).first()
    if row:
        session.delete(row)
        session.commit()
    session.close()
    return row is not None


def add_knowledge_meta(doc_name, chunk_count, source_type=""):
    session = SessionLocal()
    meta = KnowledgeMeta(doc_name=doc_name, chunk_count=chunk_count, source_type=source_type)
    session.add(meta)
    session.commit()
    session.close()
