"""Constantes do sistema de trading."""

import os
from dotenv import load_dotenv

# Carrega variáveis de ambiente
load_dotenv()

# Tipos de ordem do MetaTrader 5
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
ORDER_TYPE_BUY_LIMIT = 2
ORDER_TYPE_SELL_LIMIT = 3
ORDER_TYPE_BUY_STOP = 4
ORDER_TYPE_SELL_STOP = 5

# Tipos de preenchimento
FILLING_FOK = 0
FILLING_IOC = 1

# Timeframes do MetaTrader 5
TIMEFRAMES = {
    'M1': 1,
    'M5': 5,
    'M15': 15,
    'M30': 30,
    'H1': 16385,
    'H4': 16388,
    'D1': 16408,
    'W1': 32769,
    'MN1': 49153
}

# Aliases para timeframes
TIMEFRAME_M15 = TIMEFRAMES['M15']

# Tipos de ativos
ASSET_TYPES = {
    'FOREX': 'forex',
    'CRYPTO': 'crypto',
    'STOCK': 'stock',
    'COMMODITY': 'commodity',
    'INDEX': 'index'
}

# Indicadores técnicos otimizados
RSI_PERIOD = 21  # Período maior para menos ruído
RSI_OVERBOUGHT = 75  # Níveis mais extremos
RSI_OVERSOLD = 25
MACD_FAST = 8  # MACD mais responsivo
MACD_SLOW = 21
MACD_SIGNAL = 5
ADX_PERIOD = 21  # ADX com período maior para tendências mais claras
ADX_THRESHOLD = float(os.getenv('ADX_THRESHOLD'))  # Threshold para tendências (ajustável via .env)
ATR_PERIOD = 21  # ATR com período maior para volatilidade mais suave
ATR_MULTIPLIER = 1.8  # Multiplicador mais conservador

# Constantes padrão para indicadores otimizadas
DEFAULT_RSI_PERIOD = 21
DEFAULT_MACD_PERIODS = [8, 21, 5]  # [fast, slow, signal] - mais responsivo
STOCH_K_PERIOD = 21  # Stochastic com período maior
STOCH_D_PERIOD = 5  # Suavização maior
STOCH_SLOWING = 5

# Configurações de risco otimizadas
MIN_STOP_LOSS_POINTS = 15  # Stop loss mínimo maior
MAX_STOP_LOSS_POINTS = 300  # Stop loss máximo menor
DEFAULT_STOP_LOSS_PIPS = 40  # Stop loss padrão menor
MIN_TAKE_PROFIT_POINTS = 20  # Take profit mínimo maior
MAX_TAKE_PROFIT_POINTS = 600  # Take profit máximo menor
DEFAULT_TAKE_PROFIT_PIPS = 80  # Take profit padrão ajustado
MAX_DRAWDOWN_PERCENT = 8.0  # Drawdown máximo mais conservador

# Configurações de posição otimizadas
MIN_LOT_SIZE = 0.01
MAX_LOT_SIZE = 1.0  # Tamanho máximo mais conservador
DEFAULT_LOT_SIZE = 0.01  # Tamanho padrão menor
LOT_STEP = 0.01
MAX_RISK_PER_TRADE = 0.015  # 1.5% de risco máximo por trade

# Estados do modelo
MODEL_STATUS = {
    'TRAINING': 'training',
    'TRAINED': 'trained',
    'DEPLOYED': 'deployed',
    'FAILED': 'failed'
}
MODEL_STATES = {
    'TRAINING': 'training',
    'TRAINED': 'trained',
    'DEPLOYED': 'deployed',
    'FAILED': 'failed'
}
MODEL_STATE_ACTIVE = 'active'
MODEL_STATE_INACTIVE = 'inactive'

# Configurações LSTM otimizadas
DEFAULT_LSTM_SEQUENCE_LENGTH = 100  # Sequência maior para melhor contexto
DEFAULT_LSTM_EPOCHS = 150  # Mais épocas para melhor aprendizado
DEFAULT_LSTM_BATCH_SIZE = 64  # Batch maior para estabilidade

# Tipos de sinais
SIGNAL_TYPES = {
    'BUY': 1,
    'SELL': -1,
    'HOLD': 0
}

# Tipos de ordens
ORDER_TYPES = {
    'BUY': 0,
    'SELL': 1,
    'BUY_LIMIT': 2,
    'SELL_LIMIT': 3,
    'BUY_STOP': 4,
    'SELL_STOP': 5,
    'BUY_STOP_LIMIT': 6,
    'SELL_STOP_LIMIT': 7
}

# Configurações de backtesting otimizadas
BACKTEST_INITIAL_BALANCE = 10000
BACKTEST_COMMISSION = 0.00015  # 0.015% - comissão mais realista
BACKTEST_SLIPPAGE = 0.5  # Slippage em pips
BACKTEST_MIN_TRADES = 30  # Mínimo de trades para validação

# Configurações de email
EMAIL_SUBJECTS = {
    'TRADE_ALERT': 'Trading Bot - Alerta de Trade',
    'ERROR_ALERT': 'Trading Bot - Erro Detectado',
    'RETRAIN_ALERT': 'Trading Bot - Retreinamento Necessário',
    'DRAWDOWN_ALERT': 'Trading Bot - Alerta de Drawdown'
}