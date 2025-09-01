"""Configurações do sistema de trading."""

import os
from dotenv import load_dotenv

# Carrega variáveis de ambiente
load_dotenv()

# Configurações do MetaTrader 5
try:
    MT5_LOGIN = int(os.getenv('MT5_LOGIN'))  # Valor padrão do TradingBot.py
except (ValueError, TypeError):
    MT5_LOGIN = 75270837
    
MT5_PASSWORD = os.getenv('MT5_PASSWORD')  # Valor padrão do TradingBot.py
MT5_SERVER = os.getenv('MT5_SERVER')  # Valor padrão do TradingBot.py
MT5_PATH = os.getenv('MT5_PATH', '')

# Configurações de Email
EMAIL_SENDER = os.getenv('EMAIL_SENDER', )  # Valor padrão do TradingBot.py
EMAIL_PASSWORD = os.getenv('EMAIL_PASSWORD')  # Valor padrão do TradingBot.py
EMAIL_RECIPIENT = os.getenv('EMAIL_RECIPIENT')  # Valor padrão do TradingBot.py
SMTP_SERVER = 'smtp.gmail.com'
SMTP_PORT = 587

# Configurações do Banco de Dados
DATABASE_URL = 'sqlite:///trading_bot.db'

# Configurações de trading otimizadas
TRADING_SYMBOLS = os.getenv('TRADING_SYMBOLS', 'EURUSD,GBPUSD,USDJPY').split(',')
TRADING_START_HOUR = int(os.getenv('TRADING_START_HOUR'))  # Início da sessão de Londres
TRADING_END_HOUR = int(os.getenv('TRADING_END_HOUR'))  # Final da sessão de NY
TRADING_TIMEZONE = os.getenv('TRADING_TIMEZONE', 'UTC')
DEFAULT_LOT_SIZE = float(os.getenv('DEFAULT_LOT_SIZE'))  # Tamanho conservador
# Timeframe otimizado para melhor relação risco/retorno
TRADING_TIMEFRAME = os.getenv('TRADING_TIMEFRAME')

# Configuração de trading consolidada e otimizada (integrada com TradingBot.py)
TRADING_CONFIG = {
    'symbols': TRADING_SYMBOLS,
    'start_hour': TRADING_START_HOUR,
    'end_hour': TRADING_END_HOUR,
    'timezone': TRADING_TIMEZONE,
    'default_lot_size': DEFAULT_LOT_SIZE,
    'timeframe': TRADING_TIMEFRAME,
    'max_risk_per_trade': 0.015,  # Risco reduzido para maior segurança
    'max_positions': 3,  # Menos posições simultâneas para melhor controle
    'min_profit_target': 1.5,  # Relação risco/retorno mínima
    'max_spread_pips': 2.0,  # Spread máximo permitido
    'min_signal_strength': float(os.getenv('MIN_SIGNAL_STRENGTH')),  # Força mínima do sinal (ajustável via .env)
    # Configurações avançadas do TradingBot.py
    'atr_threshold': float(os.getenv('ATR_THRESHOLD')),
    'range_window': int(os.getenv('RANGE_WINDOW')),
    'resume_confirmation_bars': int(os.getenv('RESUME_CONFIRMATION_BARS')),
    'min_win_rate': float(os.getenv('MIN_WIN_RATE')),
    'max_win_rate': float(os.getenv('MAX_WIN_RATE')),
    'max_retrain_attempts': int(os.getenv('MAX_RETRAIN_ATTEMPTS')),
    'trailing_stop_factor': float(os.getenv('TRAILING_STOP_FACTOR')),
    'min_positions': int(os.getenv('MIN_POSITIONS')),
    'max_drawdown': float(os.getenv('MAX_DRAWDOWN')),
    'lookback': int(os.getenv('LOOKBACK')),
    'risk_per_trade': float(os.getenv('RISK_PER_TRADE')),  # 0.5% do saldo por trade
    'account_balance': float(os.getenv('ACCOUNT_BALANCE')),
    'adx_check_interval': int(os.getenv('ADX_CHECK_INTERVAL')),  # Intervalo em segundos
    'main_loop_interval': int(os.getenv('MAIN_LOOP_INTERVAL'))  # Intervalo em segundos
}

# Configurações de Trading otimizadas
DEFAULT_SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY']  # Pares mais líquidos
DEFAULT_TIMEFRAME = 'H1'
MAX_SPREAD = 2.0  # Spread máximo reduzido
MAX_DRAWDOWN_PERCENT = 8.0  # Drawdown máximo mais conservador
RISK_PER_TRADE = 0.015  # 1.5% por trade - mais conservador

# Configurações de Machine Learning otimizadas
ML_RETRAIN_INTERVAL_HOURS = int(os.getenv('ML_RETRAIN_INTERVAL_HOURS'))  # Semanal
ML_MIN_TRAINING_SAMPLES = int(os.getenv('ML_MIN_TRAINING_SAMPLES'))  # Mais dados
ML_VALIDATION_SPLIT = float(os.getenv('ML_VALIDATION_SPLIT'))  # Validação maior
ML_SEQUENCE_LENGTH = int(os.getenv('ML_SEQUENCE_LENGTH'))  # Sequência maior
ML_PREDICTION_THRESHOLD = float(os.getenv('ML_PREDICTION_THRESHOLD'))  # Threshold maior

# Configuração consolidada de ML otimizada
ML_CONFIG = {
    'retrain_interval_hours': ML_RETRAIN_INTERVAL_HOURS,
    'min_training_samples': ML_MIN_TRAINING_SAMPLES,
    'validation_split': ML_VALIDATION_SPLIT,
    'sequence_length': ML_SEQUENCE_LENGTH,
    'prediction_threshold': ML_PREDICTION_THRESHOLD,
    'lstm_epochs': 150,  # Mais épocas para melhor aprendizado
    'lstm_batch_size': 64,  # Batch maior para estabilidade
    'lstm_units': [100, 50, 25],  # Arquitetura mais profunda
    'dropout_rate': 0.3,  # Dropout maior para evitar overfitting
    'learning_rate': 0.0005,  # Learning rate menor para convergência
    'early_stopping_patience': 15,  # Early stopping
    'reduce_lr_patience': 8,  # Redução de learning rate
    'min_lr': 0.00001  # Learning rate mínimo
}

# Configurações de Email
EMAIL_CONFIG = {
    'SMTP_SERVER': 'smtp.gmail.com',
    'SMTP_PORT': 587,
    'EMAIL_USER': '',  # Configurar com email real
    'EMAIL_PASSWORD': '',  # Configurar com senha real
    'EMAIL_FROM': '',  # Configurar com email remetente
    'EMAIL_TO': '',  # Configurar com email destinatário
    'USE_TLS': True,
    'SEND_ALERTS': False  # Desabilitado por padrão
}

MODEL_RETRAIN_THRESHOLD = 0.55  # Taxa de vitória mínima mais alta
MIN_TRADES_FOR_RETRAIN = 20  # Mais trades para decisão de retreino
SEQUENCE_LENGTH = 100  # Sequência maior para melhor contexto
BATCH_SIZE = 64  # Batch maior
EPOCHS = 150  # Mais épocas
VALIDATION_SPLIT = 0.25  # Validação maior

# Configurações de Logging
LOG_LEVEL = 'INFO'
LOG_DIR = 'logs'
MAX_LOG_SIZE = 10 * 1024 * 1024  # 10MB
LOG_BACKUP_COUNT = 5

def load_settings(config_file='.env'):
    """
    Carrega configurações do arquivo especificado.
    
    Args:
        config_file: Caminho para o arquivo de configuração
        
    Returns:
        Dicionário com as configurações
    """
    if config_file != '.env':
        load_dotenv(config_file)
    
    return {
        # MT5
        'MT5_LOGIN': MT5_LOGIN,
        'MT5_PASSWORD': MT5_PASSWORD,
        'MT5_SERVER': MT5_SERVER,
        'MT5_PATH': MT5_PATH,
        
        # Email
        'EMAIL_SENDER': EMAIL_SENDER,
        'EMAIL_PASSWORD': EMAIL_PASSWORD,
        'EMAIL_RECIPIENT': EMAIL_RECIPIENT,
        'SMTP_SERVER': SMTP_SERVER,
        'SMTP_PORT': SMTP_PORT,
        
        # Database
        'DATABASE_URL': DATABASE_URL,
        
        # Trading
        'SYMBOLS': TRADING_SYMBOLS,  # Usa símbolos do .env
        'TIMEFRAME': TRADING_TIMEFRAME,  # Usa timeframe do .env
        'MAX_SPREAD': MAX_SPREAD,
        'MAX_DRAWDOWN_PERCENT': MAX_DRAWDOWN_PERCENT,
        'RISK_PERCENT': RISK_PER_TRADE,
        
        # ML
        'MODEL_RETRAIN_THRESHOLD': MODEL_RETRAIN_THRESHOLD,
        'MIN_TRADES_FOR_RETRAIN': MIN_TRADES_FOR_RETRAIN,
        'SEQUENCE_LENGTH': SEQUENCE_LENGTH,
        'BATCH_SIZE': BATCH_SIZE,
        'EPOCHS': EPOCHS,
        'VALIDATION_SPLIT': VALIDATION_SPLIT,
        
        # Trading Hours
        'TRADING_START_HOUR': TRADING_START_HOUR,
        'TRADING_END_HOUR': TRADING_END_HOUR,
        'TRADING_TIMEZONE': TRADING_TIMEZONE,
        
        # Logging
        'LOG_LEVEL': LOG_LEVEL,
        'LOG_DIR': LOG_DIR,
        'MAX_LOG_SIZE': MAX_LOG_SIZE,
        'LOG_BACKUP_COUNT': LOG_BACKUP_COUNT,
        
        # Flags
        'DRY_RUN': False,
        'MAX_POSITIONS': 5
    }