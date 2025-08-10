from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
import sys
import os

# Importações relativas à nova estrutura de pastas
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import CONFIG

Base = declarative_base()

class ModelGeneration(Base):
    __tablename__ = 'ModelGenerations'
    id = Column(Integer, primary_key=True)
    generation = Column(Integer, nullable=False)
    symbol = Column(String, nullable=False)
    accuracy = Column(Float, nullable=False)
    total_return = Column(Float, nullable=False)
    sharpe_ratio = Column(Float, nullable=False)
    training_date = Column(DateTime, nullable=False)
    model_path = Column(String, nullable=False)

class StrategyParameters(Base):
    __tablename__ = 'StrategyParameters'
    id = Column(Integer, primary_key=True)
    generation = Column(Integer, nullable=False)
    symbol = Column(String, nullable=False)
    strategy_name = Column(String, nullable=False)
    parameter_name = Column(String, nullable=False)
    parameter_value = Column(Float, nullable=False)
    performance_score = Column(Float, nullable=False)
    training_date = Column(DateTime, nullable=False)

class WinRateHistory(Base):
    __tablename__ = 'WinRateHistory'
    id = Column(Integer, primary_key=True)
    generation = Column(Integer, nullable=False)
    symbol = Column(String, nullable=False)
    win_rate = Column(Float, nullable=False)
    trade_count = Column(Integer, nullable=False)
    training_date = Column(DateTime, nullable=False)

engine = create_engine(CONFIG["DB_PATH"])
Session = sessionmaker(bind=engine)

def get_session():
    return Session()

def create_tables():
    Base.metadata.create_all(engine)