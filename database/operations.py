"""Operações de banco de dados."""

import logging
from datetime import datetime
from typing import List
from sqlalchemy import text, inspect
from sqlalchemy.exc import SQLAlchemyError

from .models import (
    engine, get_db_session, ModelTrainer, ModelGeneration,
    StrategyParameters, WinRateHistory, TradeHistory, create_tables
)

logger = logging.getLogger(__name__)

def initialize_database():
    """Inicializa o banco de dados criando todas as tabelas."""
    try:
        logger.info("Inicializando banco de dados...")
        create_tables()
        logger.info("Banco de dados inicializado com sucesso.")
        return True
    except Exception as e:
        logger.error(f"Erro ao inicializar banco de dados: {e}")
        return False

def migrate_database():
    """Executa migrações necessárias no banco de dados."""
    session = get_db_session()
    try:
        logger.info("Iniciando migração do banco de dados...")
        
        # Verifica se as tabelas existem e adiciona colunas se necessário
        migrations = [
            _add_model_version_column,
            _add_backtest_columns,
            _add_trade_history_columns,
            _add_strategy_parameters_columns
        ]
        
        for migration in migrations:
            try:
                migration(session)
            except Exception as e:
                logger.warning(f"Migração falhou (pode já estar aplicada): {e}")
        
        session.commit()
        logger.info("Migração do banco de dados concluída.")
        return True
        
    except Exception as e:
        logger.error(f"Erro durante migração: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def _add_model_version_column(session):
    """Adiciona coluna model_version à tabela model_trainer."""
    try:
        session.execute(text(
            "ALTER TABLE model_trainer ADD COLUMN model_version VARCHAR(50)"
        ))
        logger.info("Coluna model_version adicionada à tabela model_trainer.")
    except SQLAlchemyError:
        pass  # Coluna já existe

def _add_backtest_columns(session):
    """Adiciona colunas de backtest à tabela model_generation."""
    columns = [
        "ALTER TABLE model_generation ADD COLUMN backtest_sharpe FLOAT",
        "ALTER TABLE model_generation ADD COLUMN backtest_return FLOAT"
    ]
    
    for column_sql in columns:
        try:
            session.execute(text(column_sql))
            logger.info(f"Coluna adicionada: {column_sql}")
        except SQLAlchemyError:
            pass  # Coluna já existe

def _add_trade_history_columns(session):
    """Adiciona colunas extras à tabela trade_history."""
    columns = [
        "ALTER TABLE trade_history ADD COLUMN model_generation INTEGER",
        "ALTER TABLE trade_history ADD COLUMN signal_strength FLOAT",
        "ALTER TABLE trade_history ADD COLUMN market_conditions TEXT"
    ]
    
    for column_sql in columns:
        try:
            session.execute(text(column_sql))
            logger.info(f"Coluna adicionada: {column_sql}")
        except SQLAlchemyError:
            pass  # Coluna já existe

def _add_strategy_parameters_columns(session):
    """Adiciona colunas extras à tabela strategy_parameters."""
    columns = [
        "ALTER TABLE strategy_parameters ADD COLUMN min_win_rate FLOAT DEFAULT 0.45",
        "ALTER TABLE strategy_parameters ADD COLUMN max_positions INTEGER DEFAULT 3"
    ]
    
    for column_sql in columns:
        try:
            session.execute(text(column_sql))
            logger.info(f"Coluna adicionada: {column_sql}")
        except SQLAlchemyError:
            pass  # Coluna já existe

def get_model_trainer(symbol, timeframe):
    """Busca um ModelTrainer por símbolo e timeframe."""
    session = get_db_session()
    try:
        return session.query(ModelTrainer).filter_by(
            symbol=symbol, 
            timeframe=timeframe,
            is_active=True
        ).first()
    finally:
        session.close()

def save_model_trainer(model_trainer):
    """Salva ou atualiza um ModelTrainer."""
    session = get_db_session()
    try:
        session.merge(model_trainer)
        session.commit()
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar ModelTrainer: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def get_current_model_generation(symbol, timeframe):
    """Busca a geração atual do modelo."""
    session = get_db_session()
    try:
        return session.query(ModelGeneration).filter_by(
            symbol=symbol,
            timeframe=timeframe,
            is_current=True
        ).first()
    finally:
        session.close()

def get_model_generation(symbol: str, is_current: bool = None):
    """Obtém uma geração de modelo para um símbolo com status específico."""
    try:
        session = get_db_session()
        query = session.query(ModelGeneration).filter(
            ModelGeneration.symbol == symbol
        )
        
        if is_current is not None:
            query = query.filter(ModelGeneration.is_current == is_current)
        
        generation = query.order_by(ModelGeneration.created_at.desc()).first()
        session.close()
        return generation
    except Exception as e:
        logger.error(f"Erro ao obter geração do modelo: {e}")
        return None

def save_model_generation(model_generation):
    """Salva uma nova geração de modelo."""
    session = get_db_session()
    try:
        # Desativa gerações anteriores
        session.query(ModelGeneration).filter_by(
            symbol=model_generation.symbol,
            timeframe=model_generation.timeframe
        ).update({"is_current": False})
        
        # Salva nova geração
        session.add(model_generation)
        session.commit()
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar ModelGeneration: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def update_model_generation(model_generation):
    """Atualiza uma geração de modelo existente."""
    session = get_db_session()
    try:
        session.merge(model_generation)
        session.commit()
        return True
    except Exception as e:
        logger.error(f"Erro ao atualizar ModelGeneration: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def get_strategy_parameters(symbol, timeframe):
    """Busca parâmetros de estratégia."""
    session = get_db_session()
    try:
        return session.query(StrategyParameters).filter_by(
            symbol=symbol,
            timeframe=timeframe,
            is_active=True
        ).first()
    finally:
        session.close()

def save_strategy_parameters(strategy_params):
    """Salva parâmetros de estratégia."""
    session = get_db_session()
    try:
        session.merge(strategy_params)
        session.commit()
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar StrategyParameters: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def save_win_rate_history(win_rate_history):
    """Salva histórico de taxa de vitória."""
    session = get_db_session()
    try:
        session.add(win_rate_history)
        session.commit()
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar WinRateHistory: {e}")
        session.rollback()
        return False
    finally:
        session.close()

def save_trade_history(session, trade_data: dict) -> bool:
    """
    Salva histórico de trade no banco de dados.
    
    Args:
        session: Sessão do banco de dados
        trade_data: Dados do trade
        
    Returns:
        True se salvou com sucesso
    """
    try:
        trade = TradeHistory(
            ticket=trade_data.get('ticket'),
            symbol=trade_data.get('symbol'),
            type=trade_data.get('type'),
            volume=trade_data.get('volume'),
            open_price=trade_data.get('open_price'),
            close_price=trade_data.get('close_price'),
            sl=trade_data.get('sl'),
            tp=trade_data.get('tp'),
            open_time=trade_data.get('open_time'),
            close_time=trade_data.get('close_time'),
            profit=trade_data.get('profit'),
            swap=trade_data.get('swap'),
            commission=trade_data.get('commission'),
            comment=trade_data.get('comment', '')
        )
        
        session.add(trade)
        session.commit()
        
        logger.info(f"Trade {trade_data.get('ticket')} salvo no histórico")
        return True
        
    except Exception as e:
        logger.error(f"Erro ao salvar trade no histórico: {e}")
        session.rollback()
        return False

def get_recent_trades(session, limit: int = 100) -> List[TradeHistory]:
    """
    Obtém trades recentes do banco de dados.
    
    Args:
        session: Sessão do banco de dados
        limit: Número máximo de trades a retornar
        
    Returns:
        Lista de trades recentes
    """
    try:
        trades = session.query(TradeHistory).order_by(
            TradeHistory.close_time.desc()
        ).limit(limit).all()
        
        return trades
        
    except Exception as e:
        logger.error(f"Erro ao obter trades recentes: {e}")
        return []

def get_winrate_history(session, days: int = 30) -> List[WinRateHistory]:
    """
    Obtém histórico de win rate dos últimos dias.
    
    Args:
        session: Sessão do banco de dados
        days: Número de dias para buscar
        
    Returns:
        Lista de registros de win rate
    """
    try:
        from datetime import datetime, timedelta
        
        start_date = datetime.now() - timedelta(days=days)
        
        winrates = session.query(WinRateHistory).filter(
            WinRateHistory.date >= start_date
        ).order_by(WinRateHistory.date.desc()).all()
        
        return winrates
        
    except Exception as e:
        logger.error(f"Erro ao obter histórico de win rate: {e}")
        return []

def clean_old_generations(symbol, timeframe, keep_last=5):
    """Remove gerações antigas de modelos, mantendo apenas as mais recentes."""
    session = get_db_session()
    try:
        # Busca todas as gerações ordenadas por data de criação (mais recente primeiro)
        generations = session.query(ModelGeneration).filter_by(
            symbol=symbol,
            timeframe=timeframe
        ).order_by(ModelGeneration.created_at.desc()).all()
        
        # Remove gerações antigas (mantém apenas as 'keep_last' mais recentes)
        if len(generations) > keep_last:
            old_generations = generations[keep_last:]
            for gen in old_generations:
                session.delete(gen)
            
            session.commit()
            logger.info(f"Removidas {len(old_generations)} gerações antigas para {symbol}_{timeframe}")
            return len(old_generations)
        
        return 0
    except Exception as e:
        logger.error(f"Erro ao limpar gerações antigas: {e}")
        session.rollback()
        return 0
    finally:
        session.close()