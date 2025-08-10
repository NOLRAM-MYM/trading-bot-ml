import os
from dotenv import load_dotenv

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

CONFIG = {
    "MT5_CREDENTIALS": {
        "login": int(os.getenv("MT5_LOGIN")),
        "password": os.getenv("MT5_PASSWORD"),
        "server": os.getenv("MT5_SERVER")
    },
    "EMAIL_CONFIG": {
        "sender": os.getenv("EMAIL_SENDER"),
        "password": os.getenv("EMAIL_PASSWORD"),
        "receiver": os.getenv("EMAIL_RECEIVER"),
        "smtp_server": os.getenv("EMAIL_SMTP_SERVER"),
        "smtp_port": int(os.getenv("EMAIL_SMTP_PORT", 587))
    },
    "TRADING_CONFIG": {
        "ATR_THRESHOLD": 10.0,
        "RANGE_WINDOW": 5,
        "RESUME_CONFIRMATION_BARS": 2,
        "MIN_WIN_RATE": 0.5,
        "MAX_WIN_RATE": 0.8,
        "MAX_RETRAIN_ATTEMPTS": 5,
        "TRAILING_STOP_FACTOR": 1.5,
        "MIN_POSITIONS": 1,
        "MAX_DRAWDOWN": 0.20,
        "LOOKBACK": 60,
        "RISK_PER_TRADE": 0.2,  # 1% de risco por negociação
        "ACCOUNT_BALANCE": 1000,
        "HEDGE_THRESHOLD": 0.8,
        "VOLATILITY_THRESHOLD": 0.03,
        "MAX_POSITION_SIZE": 0.04,  # Tamanho máximo de posição em lotes
        "MIN_POSITION_SIZE": 0.01,  # Tamanho mínimo de posição em lotes
        "MAX_RISK_PERCENTAGE": 0.3,  # Risco máximo de 2% por trade
        "MAGIC_NUMBER": 123456
    },
    "DB_PATH": f"sqlite:///{os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'trading_bot.db')}",
    "LOG_FILE": os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "trading_bot_with_login.log"),
    "DEBUG_MODE": os.getenv('DEBUG_MODE', 'False').lower() == 'true',
    
    # Configurações adicionais do trading_bot.py
    "LOGGING": {
        "LEVEL": "DEBUG",
        "MAX_SIZE": 10 * 1024 * 1024,  # 10MB
        "BACKUP_COUNT": 5
    },
    "CACHE": {
        "HISTORICAL_TTL": 3600,  # 1 hora
        "PREPARATION_TTL": 3600,  # 1 hora
        "EMAIL_TTL": 1800,  # 30 minutos
        "MAXSIZE": 100
    },
    "RECONNECT": {
        "MAX_ATTEMPTS": 3,
        "WAIT_TIME": 10  # segundos
    },
    "TIMEFRAMES": {
        "M1": 1,
        "M5": 5,
        "M15": 15,
        "M30": 30,
        "H1": 60,
        "H4": 240,
        "D1": 1440,
        "W1": 10080,
        "MN1": 43200
    },
    "EXECUTION": {
        "TIMEOUT": {"DEBUG": 60, "PRODUCTION": 180},  # segundos
        "WAIT_TIME": 10  # segundos entre iterações
    }
}