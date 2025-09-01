"""Modelos de banco de dados SQLAlchemy."""

from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from config.settings import DATABASE_URL

Base = declarative_base()

class ModelTrainer(Base):
    """Modelo para armazenar informações de treinamento de modelos."""
    __tablename__ = 'model_trainer'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    model_path = Column(String(255), nullable=False)
    accuracy = Column(Float, nullable=True)
    loss = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    training_samples = Column(Integer, nullable=True)
    validation_samples = Column(Integer, nullable=True)
    epochs_trained = Column(Integer, nullable=True)
    model_version = Column(String(50), nullable=True)
    
    def __repr__(self):
        return f"<ModelTrainer(symbol='{self.symbol}', timeframe='{self.timeframe}', accuracy={self.accuracy})>"

class ModelGeneration(Base):
    """Modelo para controlar gerações de modelos."""
    __tablename__ = 'model_generation'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    generation = Column(Integer, default=1)
    model_path = Column(String(255), nullable=False)
    performance_score = Column(Float, nullable=True)
    win_rate = Column(Float, nullable=True)
    total_trades = Column(Integer, default=0)
    profitable_trades = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_current = Column(Boolean, default=True)
    backtest_sharpe = Column(Float, nullable=True)
    backtest_return = Column(Float, nullable=True)
    
    def __repr__(self):
        return f"<ModelGeneration(symbol='{self.symbol}', generation={self.generation}, win_rate={self.win_rate})>"

class StrategyParameters(Base):
    """Modelo para armazenar parâmetros de estratégia."""
    __tablename__ = 'strategy_parameters'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    rsi_period = Column(Integer, default=14)
    rsi_overbought = Column(Float, default=70.0)
    rsi_oversold = Column(Float, default=30.0)
    macd_fast = Column(Integer, default=12)
    macd_slow = Column(Integer, default=26)
    macd_signal = Column(Integer, default=9)
    adx_period = Column(Integer, default=14)
    adx_threshold = Column(Float, default=25.0)
    atr_period = Column(Integer, default=14)
    atr_multiplier = Column(Float, default=2.0)
    stop_loss_atr_mult = Column(Float, default=2.0)
    take_profit_atr_mult = Column(Float, default=3.0)
    trailing_stop_atr_mult = Column(Float, default=1.5)
    risk_per_trade = Column(Float, default=0.02)
    max_positions = Column(Integer, default=3)
    min_win_rate = Column(Float, default=0.45)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    def __repr__(self):
        return f"<StrategyParameters(symbol='{self.symbol}', timeframe='{self.timeframe}')>"

class WinRateHistory(Base):
    """Modelo para histórico de taxa de vitória."""
    __tablename__ = 'win_rate_history'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    win_rate = Column(Float, nullable=False)
    total_trades = Column(Integer, nullable=False)
    profitable_trades = Column(Integer, nullable=False)
    losing_trades = Column(Integer, nullable=False)
    total_profit = Column(Float, default=0.0)
    total_loss = Column(Float, default=0.0)
    max_drawdown = Column(Float, default=0.0)
    sharpe_ratio = Column(Float, nullable=True)
    profit_factor = Column(Float, nullable=True)
    avg_win = Column(Float, nullable=True)
    avg_loss = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    period_start = Column(DateTime, nullable=True)
    period_end = Column(DateTime, nullable=True)
    
    def __repr__(self):
        return f"<WinRateHistory(symbol='{self.symbol}', win_rate={self.win_rate}, total_trades={self.total_trades})>"

class TradeHistory(Base):
    """Modelo para histórico de trades."""
    __tablename__ = 'trade_history'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    order_type = Column(String(10), nullable=False)  # BUY/SELL
    volume = Column(Float, nullable=False)
    open_price = Column(Float, nullable=False)
    close_price = Column(Float, nullable=True)
    stop_loss = Column(Float, nullable=True)
    take_profit = Column(Float, nullable=True)
    profit = Column(Float, nullable=True)
    commission = Column(Float, default=0.0)
    swap = Column(Float, default=0.0)
    open_time = Column(DateTime, nullable=False)
    close_time = Column(DateTime, nullable=True)
    is_closed = Column(Boolean, default=False)
    is_profitable = Column(Boolean, nullable=True)
    model_generation = Column(Integer, nullable=True)
    signal_strength = Column(Float, nullable=True)
    market_conditions = Column(Text, nullable=True)
    
    def __repr__(self):
        return f"<TradeHistory(symbol='{self.symbol}', type='{self.order_type}', profit={self.profit})>"

# Configuração do engine e sessão
engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db_session():
    """Retorna uma sessão do banco de dados."""
    return SessionLocal()

def get_session():
    """Alias para get_db_session."""
    return get_db_session()

class EmailAlert(Base):
    """Modelo para histórico de alertas por email."""
    __tablename__ = 'email_alerts'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_type = Column(String(50), nullable=False)  # 'error', 'retrain', 'performance', 'trade'
    subject = Column(String(255), nullable=False)
    message = Column(Text, nullable=False)
    recipient = Column(String(255), nullable=False)
    sent_at = Column(DateTime, default=datetime.utcnow)
    is_sent = Column(Boolean, default=False)
    error_message = Column(Text, nullable=True)
    retry_count = Column(Integer, default=0)
    symbol = Column(String(10), nullable=True)
    timeframe = Column(String(5), nullable=True)
    
    def __repr__(self):
        return f"<EmailAlert(type='{self.alert_type}', sent={self.is_sent}, subject='{self.subject[:50]}')>"

class TradingSession(Base):
    """Modelo para sessões de trading."""
    __tablename__ = 'trading_sessions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    session_start = Column(DateTime, default=datetime.utcnow)
    session_end = Column(DateTime, nullable=True)
    initial_balance = Column(Float, nullable=False)
    final_balance = Column(Float, nullable=True)
    total_trades = Column(Integer, default=0)
    profitable_trades = Column(Integer, default=0)
    total_profit = Column(Float, default=0.0)
    max_drawdown = Column(Float, default=0.0)
    win_rate = Column(Float, nullable=True)
    profit_factor = Column(Float, nullable=True)
    sharpe_ratio = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True)
    error_count = Column(Integer, default=0)
    last_error = Column(Text, nullable=True)
    symbols_traded = Column(String(255), nullable=True)
    
    def __repr__(self):
        return f"<TradingSession(start='{self.session_start}', trades={self.total_trades}, profit={self.total_profit})>"

class ModelPerformance(Base):
    """Modelo para métricas de performance de modelos."""
    __tablename__ = 'model_performance'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    model_generation = Column(Integer, nullable=False)
    evaluation_date = Column(DateTime, default=datetime.utcnow)
    
    # Métricas de classificação
    accuracy = Column(Float, nullable=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    
    # Métricas de trading
    win_rate = Column(Float, nullable=True)
    profit_factor = Column(Float, nullable=True)
    sharpe_ratio = Column(Float, nullable=True)
    max_drawdown = Column(Float, nullable=True)
    total_return = Column(Float, nullable=True)
    
    # Métricas de risco
    var_95 = Column(Float, nullable=True)  # Value at Risk 95%
    expected_shortfall = Column(Float, nullable=True)
    calmar_ratio = Column(Float, nullable=True)
    
    # Dados de avaliação
    evaluation_period_days = Column(Integer, nullable=True)
    total_predictions = Column(Integer, nullable=True)
    correct_predictions = Column(Integer, nullable=True)
    
    def __repr__(self):
        return f"<ModelPerformance(symbol='{self.symbol}', gen={self.model_generation}, accuracy={self.accuracy})>"

class RiskMetrics(Base):
    """Modelo para métricas de risco em tempo real."""
    __tablename__ = 'risk_metrics'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    symbol = Column(String(10), nullable=True)
    
    # Métricas de drawdown
    current_drawdown = Column(Float, default=0.0)
    max_drawdown = Column(Float, default=0.0)
    drawdown_duration = Column(Integer, default=0)  # em minutos
    
    # Métricas de P&L
    daily_pnl = Column(Float, default=0.0)
    weekly_pnl = Column(Float, default=0.0)
    monthly_pnl = Column(Float, default=0.0)
    
    # Métricas de performance
    win_rate = Column(Float, default=0.0)
    profit_factor = Column(Float, default=1.0)
    sharpe_ratio = Column(Float, default=0.0)
    
    # Métricas de posição
    open_positions = Column(Integer, default=0)
    total_exposure = Column(Float, default=0.0)
    margin_used = Column(Float, default=0.0)
    margin_level = Column(Float, default=0.0)
    
    # Métricas de volatilidade
    volatility_1d = Column(Float, default=0.0)
    volatility_7d = Column(Float, default=0.0)
    volatility_30d = Column(Float, default=0.0)
    
    def __repr__(self):
        return f"<RiskMetrics(timestamp='{self.timestamp}', drawdown={self.current_drawdown}, pnl={self.daily_pnl})>"

class TradingConfiguration(Base):
    """Modelo para configurações avançadas de trading."""
    __tablename__ = 'trading_configuration'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    config_name = Column(String(100), nullable=False, unique=True)
    
    # Configurações MT5
    mt5_login = Column(String(50), nullable=True)
    mt5_server = Column(String(100), nullable=True)
    mt5_path = Column(String(255), nullable=True)
    
    # Configurações de trading
    symbols = Column(Text, nullable=True)  # JSON string
    timeframes = Column(Text, nullable=True)  # JSON string
    max_positions_per_symbol = Column(Integer, default=1)
    max_total_positions = Column(Integer, default=5)
    
    # Configurações de risco
    max_risk_per_trade = Column(Float, default=0.02)
    max_daily_loss = Column(Float, default=0.05)
    max_drawdown = Column(Float, default=0.10)
    
    # Configurações de ML
    retrain_threshold = Column(Float, default=0.45)
    min_training_samples = Column(Integer, default=1000)
    model_update_frequency = Column(Integer, default=100)  # trades
    
    # Configurações de email
    email_enabled = Column(Boolean, default=False)
    email_smtp_server = Column(String(100), nullable=True)
    email_smtp_port = Column(Integer, default=587)
    email_username = Column(String(100), nullable=True)
    email_recipients = Column(Text, nullable=True)  # JSON string
    
    # Configurações de horário
    trading_start_hour = Column(Integer, default=0)
    trading_end_hour = Column(Integer, default=23)
    timezone = Column(String(50), default='UTC')
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    def __repr__(self):
        return f"<TradingConfiguration(name='{self.config_name}', active={self.is_active})>"

class MarketData(Base):
    """Modelo para armazenar dados de mercado históricos."""
    __tablename__ = 'market_data'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(10), nullable=False)
    timeframe = Column(String(5), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    
    # OHLCV
    open_price = Column(Float, nullable=False)
    high_price = Column(Float, nullable=False)
    low_price = Column(Float, nullable=False)
    close_price = Column(Float, nullable=False)
    volume = Column(Float, default=0.0)
    
    # Indicadores técnicos calculados
    rsi = Column(Float, nullable=True)
    macd = Column(Float, nullable=True)
    macd_signal = Column(Float, nullable=True)
    macd_histogram = Column(Float, nullable=True)
    atr = Column(Float, nullable=True)
    adx = Column(Float, nullable=True)
    
    # Bandas de Bollinger
    bb_upper = Column(Float, nullable=True)
    bb_middle = Column(Float, nullable=True)
    bb_lower = Column(Float, nullable=True)
    
    # Médias móveis
    ema_12 = Column(Float, nullable=True)
    ema_26 = Column(Float, nullable=True)
    sma_20 = Column(Float, nullable=True)
    
    # Previsões do modelo
    ml_signal = Column(Float, nullable=True)
    ml_confidence = Column(Float, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<MarketData(symbol='{self.symbol}', time='{self.timestamp}', close={self.close_price})>"

def create_tables():
    """Cria todas as tabelas no banco de dados."""
    Base.metadata.create_all(bind=engine)