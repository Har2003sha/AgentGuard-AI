import os
from sqlalchemy import create_engine, Column, Integer, String, JSON, DateTime, func
from sqlalchemy.orm import declarative_base, sessionmaker

URL = os.getenv("DATABASE_URL", "sqlite:///agentguard.db")
engine = create_engine(URL, connect_args={"check_same_thread": False} if URL.startswith("sqlite") else {})
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()

class Agent(Base):
    __tablename__ = "agents"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False)
    kind = Column(String(20), nullable=False)  # mock | llm | http
    config = Column(JSON, default=dict)

class Run(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True)
    created = Column(DateTime, server_default=func.now())
    results = Column(JSON)
    report = Column(JSON)

Base.metadata.create_all(engine)
