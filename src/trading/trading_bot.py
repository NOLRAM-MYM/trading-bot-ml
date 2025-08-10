import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import losses
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score
from datetime import datetime, timezone
import time
import joblib
import os
import logging
from logging.handlers import RotatingFileHandler
from sklearn.model_selection import TimeSeriesSplit
from collections import deque
from sqlalchemy.sql import text
import multiprocessing
from multiprocessing import Process
from multiprocessing import Manager, Queue
import smtplib
from email.mime.text import MIMEText
import traceback
import tensorflow as tf
import pandas_ta as ta
import sqlite3
import cachetools
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError
import concurrent.futures
import random
import optuna
import threading
import sys
# from sklearn.ensemble import VotingRegressor  # Removido - não mais necessário
import logging.handlers

# Importações relativas à nova estrutura de pastas
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import CONFIG
from src.database.database import Base, ModelGeneration, StrategyParameters, WinRateHistory, get_session, create_tables, engine
from src.connectors.mt5_handler import connect_mt5
from src.utils.utils import send_email_alert, retry_operation, calculate_strategy_signals
from src.models.ml_model import CustomKerasRegressor, train_lstm_models
from src.models.dqn_agent import DQN_Agent

# --- Nova Configuração de Logging ---

log_queue = Queue()

def setup_main_logging():
    """Configura o logging do processo principal para enviar para a fila."""
    log_level = logging.DEBUG if CONFIG["DEBUG_MODE"] else logging.ERROR
    root_logger = logging.getLogger()
    
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    root_logger.setLevel(log_level)
    queue_handler = logging.handlers.QueueHandler(log_queue)
    root_logger.addHandler(queue_handler)

def log_listener_process(queue):
    """
    Processo que escuta a fila de logs e os direciona para os handlers finais
    (arquivo e console).
    """
    log_level = logging.DEBUG if CONFIG["DEBUG_MODE"] else logging.ERROR
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Configura um logger raiz no processo do listener
    root = logging.getLogger()
    if root.hasHandlers():
        root.handlers.clear()
    root.setLevel(log_level)
    
    # Handler para escrever em arquivo com rotação
    file_handler = logging.handlers.RotatingFileHandler(
        CONFIG["LOG_FILE"], encoding='utf-8', maxBytes=10*1024*1024, backupCount=5
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Handler para exibir no console
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    # Loop para consumir da fila
    while True:
        try:
            record = queue.get()
            if record is None:  # Sinal para terminar
                break
            
            logger = logging.getLogger(record.name)
            logger.handle(record)
        except Exception:
            import sys, traceback
            print('Erro no processo de log:', file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

# Logger para ser usado no código principal
logger = logging.getLogger(__name__)
# Log TensorFlow version
logger.info(f"TensorFlow version: {tf.__version__}")

# Verificar e configurar uso de GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPU detectada: {gpu.name}, crescimento de memória ativado")
        tf.config.set_visible_devices(gpus[0], 'GPU')
        logger.info("Usando GPU para treinamento")
    except RuntimeError as e:
        logger.error(f"Erro ao configurar GPU: {e}")
else:
    logger.warning("Nenhuma GPU detectada, usando CPU")

# Desativar oneDNN para consistência numérica
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Cache para dados históricos
historical_cache = cachetools.TTLCache(maxsize=100, ttl=3600)
preparation_cache = cachetools.TTLCache(maxsize=100, ttl=3600)

# Cache para controle de envio de e-mails
email_cache = cachetools.TTLCache(maxsize=100, ttl=1800)  # Reduced to 30 minutes







# Inicializar banco de dados
global_session = get_session()
create_tables()



def is_trading_window() -> bool:
    now = datetime.now(timezone.utc)
    # Verifica se é dia de semana (segunda=0, domingo=6)
    is_weekday = now.weekday() < 5 
    # Verifica o horário (exemplo: 0h às 23h UTC)
    is_time_ok = 0 <= now.hour < 24
    return is_weekday and is_time_ok

def migrate_database():
    db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "trading_bot.db")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    existing_tables = [row[0] for row in cursor.fetchall()]
    tables = ['StrategyParameters', 'ModelGenerations', 'WinRateHistory']
    for table in tables:
        if table not in existing_tables:
            logger.info(f"Tabela {table} não existe, será criada posteriormente")
            continue
        cursor.execute(f"PRAGMA table_info({table})")
        columns = [info[1] for info in cursor.fetchall()]
        if 'symbol' not in columns:
            logger.info(f"Coluna 'symbol' não encontrada em {table}, iniciando migração")
            cursor.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
            if table == 'StrategyParameters':
                cursor.execute("""
                    CREATE TABLE StrategyParameters (
                        id INTEGER PRIMARY KEY,
                        generation INTEGER NOT NULL,
                        symbol TEXT NOT NULL,
                        strategy_name TEXT NOT NULL,
                        parameter_name TEXT NOT NULL,
                        parameter_value REAL NOT NULL,
                        performance_score REAL NOT NULL,
                        training_date DATETIME NOT NULL
                    )
                """)
            elif table == 'ModelGenerations':
                cursor.execute("""
                    CREATE TABLE ModelGenerations (
                        id INTEGER PRIMARY KEY,
                        generation INTEGER NOT NULL,
                        symbol TEXT NOT NULL,
                        accuracy REAL NOT NULL,
                        total_return REAL NOT NULL,
                        sharpe_ratio REAL NOT NULL,
                        training_date DATETIME NOT NULL,
                        model_path TEXT NOT NULL
                    )
                """)
            elif table == 'WinRateHistory':
                cursor.execute("""
                    CREATE TABLE WinRateHistory (
                        id INTEGER PRIMARY KEY,
                        generation INTEGER NOT NULL,
                        symbol TEXT NOT NULL,
                        win_rate REAL NOT NULL,
                        trade_count INTEGER NOT NULL,
                        training_date DATETIME NOT NULL
                    )
                """)
            cursor.execute(f"PRAGMA table_info({table}_old)")
            old_columns = [info[1] for info in cursor.fetchall()]
            common_columns = [col for col in old_columns if col in columns and col != 'symbol']
            columns_str = ", ".join(common_columns)
            cursor.execute(f"""
                INSERT INTO {table} ({columns_str}, symbol)
                SELECT {columns_str}, 'GOLD' FROM {table}_old
            """)
            cursor.execute(f"DROP TABLE {table}_old")
            logger.info(f"Migração concluída para {table}")
    conn.commit()
    conn.close()



def shutdown_mt5():
    """Encerra a conexão com o MetaTrader 5 de forma limpa."""
    logger.info("Encerrando a conexão com o MetaTrader 5.")
    mt5.shutdown()

def reconnect_mt5(max_attempts: int = 3) -> bool:
    for attempt in range(max_attempts):
        try:
            if connect_mt5():
                return True
        except Exception as e:
            logger.error(f"Tentativa {attempt + 1} de reconexão falhou: {e}")
            time.sleep(10)
    send_email_alert("Falha Crítica de Conexão", "Não foi possível reconectar ao MetaTrader 5")
    return False

def get_historical_data(symbol: str, timeframe: int, num_bars: int) -> pd.DataFrame:
    cache_key = (symbol, timeframe, num_bars)
    if cache_key in historical_cache:
        cached_data = historical_cache[cache_key]
        if not cached_data.empty:
            logger.info(f"Usando dados históricos em cache para {symbol}")
            return cached_data.copy()
    
    def operation():
        if not mt5.symbol_select(symbol, True):
            raise ValueError(f"Símbolo {symbol} não encontrado ou não selecionado no MT5")
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            raise ValueError(f"Não foi possível obter informações do símbolo {symbol}")
        
        adjusted_num_bars = num_bars + 2000
        timeframes = [timeframe, mt5.TIMEFRAME_M5, mt5.TIMEFRAME_H1]
        for tf in timeframes:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, adjusted_num_bars)
            if rates is None or len(rates) < num_bars:
                logger.warning(f"Obtidas {len(rates) if rates is not None else 0} barras no timeframe {tf}, tentando próximo")
                continue
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            if df.empty:
                raise ValueError("DataFrame vazio após conversão")
            if len(df) < num_bars:
                logger.warning(f"Obtidas apenas {len(df)} barras, mínimo requerido: {num_bars}")
                continue
            historical_cache[cache_key] = df
            logger.info(f"Dados históricos obtidos com sucesso: {len(df)} barras para {symbol} no timeframe {tf}")
            return df
        raise ValueError(f"Não foi possível obter dados suficientes para {symbol} em nenhum timeframe")

    result, error = retry_operation(operation)()
    if error:
        logger.error(f"Erro ao obter dados históricos: {error}")
        send_email_alert("Erro nos Dados Históricos", f"Erro ao obter dados históricos para {symbol}: {error}")
    return result

def validate_dataframe(df: pd.DataFrame, required_columns: list) -> bool:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        logger.error("DataFrame é None, não é um DataFrame ou está vazio")
        return False
    for col in required_columns:
        if col not in df.columns:
            logger.error(f"Coluna {col} ausente no DataFrame")
            return False
        if df[col].isnull().any() or np.isinf(df[col]).any():
            logger.error(f"Coluna {col} contém valores nulos ou infinitos")
            return False
    return True

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ['open', 'high', 'low', 'close', 'time']
    if not validate_dataframe(df, required_columns):
        logger.error("Validação do DataFrame falhou")
        raise ValueError("DataFrame inválido")
    if len(df) < 14:
        logger.error(f"Dados insuficientes para indicadores (mínimo 14 barras, disponíveis: {len(df)})")
        raise ValueError("Dados insuficientes")
    try:
        df = df.copy()
        df['close'] = df['close'].ffill().bfill()
        df['high'] = df['high'].ffill().bfill()
        df['low'] = df['low'].ffill().bfill()

        for col in ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi', 'realized_vol']:
            df[col] = 0.0

        df['rsi'] = ta.rsi(df['close'], length=14).fillna(50.0)

        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = (ema12 - ema26).fillna(0.0)
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean().fillna(0.0)

        adx_length = min(14, len(df) // 2)
        if len(df) >= adx_length * 2:
            adx_indicator = ta.adx(df['high'], df['low'], df['close'], length=adx_length)
            adx_column = [col for col in adx_indicator.columns if col.startswith('ADX_')][0]
            df['adx'] = adx_indicator[adx_column].astype(float).fillna(0.0)
        else:
            df['adx'] = 0.0

        atr_length = min(14, len(df))
        df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=atr_length).fillna(0.0)

        stoch_rsi = ta.stochrsi(df['close'], length=14, rsi_length=14, k=3, d=3)
        df['stoch_rsi'] = stoch_rsi['STOCHRSIk_14_14_3_3'].fillna(50.0)

        df['realized_vol'] = df['close'].pct_change().rolling(window=14).std().fillna(0.0)

        for col in ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi', 'realized_vol']:
            df[col] = df[col].clip(lower=0).replace([np.inf, -np.inf], 0.0)
        logger.info("Indicadores calculados com sucesso")
        return df
    except Exception as e:
        logger.error(f"Erro ao calcular indicadores: {e}")
        send_email_alert("Erro nos Indicadores", f"Falha nos cálculos: {e}")
        raise ValueError(f"Falha ao calcular indicadores: {e}")

def calculate_support_resistance(df: pd.DataFrame, config: dict) -> tuple:
    df = df.copy()
    try:
        range_window = config.get('RANGE_WINDOW', 5)
        if not isinstance(range_window, int) or range_window <= 0:
            logger.warning(f"RANGE_WINDOW inválido ({range_window}), usando valor padrão: 5")
            range_window = 5
    except Exception as e:
        logger.error(f"Erro ao acessar RANGE_WINDOW: {e}. Usando valor padrão: 5")
        range_window = 5
    df['pivot_high'] = df['high'].rolling(window=range_window, center=True).max()
    df['pivot_low'] = df['low'].rolling(window=range_window, center=True).min()
    current_price = df['close'].iloc[-1]
    resistance = df['pivot_high'].iloc[-1]
    support = df['pivot_low'].iloc[-1]
    if pd.isna(resistance) or resistance <= current_price:
        resistance = current_price + (df['high'].iloc[-range_window:].max() - current_price) * 1.1
        logger.warning(f"Resistência inválida, ajustada para {resistance:.5f}")
    if pd.isna(support) or support >= current_price:
        support = current_price - (current_price - df['low'].iloc[-range_window:].min()) * 1.1
        logger.warning(f"Suporte inválido, ajustado para {support:.5f}")
    if support >= resistance:
        logger.warning(f"Suporte ({support:.5f}) >= Resistência ({resistance:.5f}), ajustando")
        support = min(support, current_price - 0.0001)
        resistance = max(resistance, current_price + 0.0001)
    logger.info(f"Suporte: {support:.5f}, Resistência: {resistance:.5f}, Preço atual: {current_price:.5f}")
    return support, resistance

def get_pip_value(symbol: str) -> float:
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"Não foi possível obter informações do símbolo {symbol}")
            return 0.0001
        return symbol_info.point
    except Exception as e:
        logger.error(f"Erro ao obter pip value para {symbol}: {e}")
        return 0.0001

def calculate_dynamic_sl_tp(df: pd.DataFrame, signal_strength: float, atr: float, pip_value: float, prediction: int, symbol: str, config: dict) -> tuple:
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info:
        min_stop_points = max(symbol_info.trade_stops_level, 20)
        min_stop_distance_pips = min_stop_points * symbol_info.point / pip_value
    else:
        logger.warning(f"Não foi possível obter informações do símbolo {symbol}, usando valores padrão")
        min_stop_distance_pips = 20.0
    base_sl_pips = atr / pip_value * 1.5
    signal_adjustment = max(0.5, min(2.0, abs(signal_strength)))
    sl_pips = max(30, base_sl_pips * signal_adjustment, min_stop_distance_pips * 1.5)
    tp_multiple = 2.0 + (signal_strength * 0.5)
    tp_pips = max(60, sl_pips * tp_multiple, min_stop_distance_pips * 2.0)
    current_price = df['close'].iloc[-1]
    support, resistance = calculate_support_resistance(df, config)
    if prediction == 1:  # Buy
        if pd.isna(resistance) or resistance <= current_price:
            logger.warning(f"Resistência inválida ({resistance:.5f}) para compra, usando TP padrão")
            tp_pips = max(tp_pips, min_stop_distance_pips * 2.0)
        else:
            adjusted_tp_pips = (resistance - current_price) / pip_value * 0.9
            tp_pips = max(min_stop_distance_pips * 2.0, min(tp_pips, adjusted_tp_pips))
    else:  # Sell
        if pd.isna(support) or support >= current_price:
            logger.warning(f"Suporte inválido ({support:.5f}) para venda, usando TP padrão")
            tp_pips = max(tp_pips, min_stop_distance_pips * 2.0)
        else:
            adjusted_tp_pips = (current_price - support) / pip_value * 0.9
            tp_pips = max(min_stop_distance_pips * 2.0, min(tp_pips, adjusted_tp_pips))
    sl_pips = abs(sl_pips)
    tp_pips = abs(tp_pips)
    if sl_pips < min_stop_distance_pips:
        logger.warning(f"SL pips ({sl_pips:.1f}) menor que mínimo ({min_stop_distance_pips:.1f}), ajustando")
        sl_pips = min_stop_distance_pips * 1.5
    if tp_pips < min_stop_distance_pips * 2.0:
        logger.warning(f"TP pips ({tp_pips:.1f}) menor que mínimo ({min_stop_distance_pips*2.0:.1f}), ajustando")
        tp_pips = min_stop_distance_pips * 2.0
    logger.info(f"SL dinâmico: {sl_pips:.1f} pips, TP dinâmico: {tp_pips:.1f} pips, Sinal: {signal_strength:.2f}, Símbolo: {symbol}")
    return sl_pips, tp_pips

def calculate_trailing_stop(current_price: float, entry_price: float, atr: float, pip_value: float, action: str, trailing_factor: float, trailing_pred: float = None, symbol: str = None) -> float:
    try:
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            logger.error(f"Não foi possível obter informações do símbolo {symbol}")
            return None
        tick_size = symbol_info.trade_tick_size or symbol_info.point
        min_stop_points = max(symbol_info.trade_stops_level, 20)
        min_stop_distance = min_stop_points * symbol_info.point
        logger.debug(
            f"Symbol info for {symbol}: trade_stops_level={symbol_info.trade_stops_level}, "
            f"point={symbol_info.point}, min_stop_distance={min_stop_distance:.5f}"
        )
        trailing_distance_pips = atr / pip_value * trailing_factor
        if trailing_pred is not None:
            trailing_distance_pips = max(trailing_distance_pips, trailing_pred)
        trailing_distance = trailing_distance_pips * pip_value

        if action == "buy":
            new_sl = current_price - trailing_distance
            new_sl = max(new_sl, entry_price - trailing_distance)
            if current_price - new_sl < min_stop_distance:
                new_sl = current_price - min_stop_distance
        else:  # sell
            new_sl = current_price + trailing_distance
            new_sl = min(new_sl, entry_price + trailing_distance)
            if new_sl - current_price < min_stop_distance:
                new_sl = current_price + min_stop_distance

        new_sl = round(new_sl / tick_size) * tick_size
        if abs(new_sl - round(new_sl / tick_size) * tick_size) > 1e-10:
            logger.warning(f"SL desalinhado com tick_size: {new_sl:.5f}, ajustando")
            new_sl = round(new_sl / tick_size) * tick_size

        logger.info(f"Trailing stop calculado: {new_sl:.5f} (entrada: {entry_price:.5f}, atual: {current_price:.5f}, distância: {trailing_distance_pips:.1f} pips)")
        return new_sl
    except Exception as e:
        logger.error(f"Erro ao calcular trailing stop: {e}\n{traceback.format_exc()}")
        return None

# Funções de gerenciamento de dados
class DataManager:
    def __init__(self, symbol: str, timeframe: int, lookback: int):
        self.symbol = symbol
        self.timeframe = timeframe
        self.lookback = lookback
        self.data = None
        self.last_bar_time = None
        self.max_attempts = 5

    def update_data(self) -> bool:
        def operation():
            if not mt5.symbol_select(self.symbol, True):
                raise ValueError(f"Símbolo {self.symbol} não encontrado ou não selecionado no MT5")
            symbol_info = mt5.symbol_info(self.symbol)
            if symbol_info is None:
                raise ValueError(f"Não foi possível obter informações do símbolo {self.symbol}")
            
            bars_available = mt5.copy_rates_from_pos(self.symbol, self.timeframe, 0, 10000000)
            bars_available_count = len(bars_available) if bars_available is not None else 0
            logger.info(f"Barras disponíveis para {self.symbol} (timeframe {self.timeframe}): {bars_available_count}")
            
            num_bars = max(self.lookback, 100) if self.data is None else 50
            timeframes_to_try = [self.timeframe, mt5.TIMEFRAME_M5, mt5.TIMEFRAME_H1]
            
            for tf in timeframes_to_try:
                for attempt in range(self.max_attempts):
                    logger.debug(f"Tentativa {attempt + 1}/{self.max_attempts} para timeframe {tf}")
                    rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, num_bars)
                    if rates is None or len(rates) < (self.lookback if self.data is None else 10):
                        logger.warning(f"Obtidas {len(rates) if rates is not None else 0} barras no timeframe {tf}")
                        if attempt < self.max_attempts - 1:
                            num_bars += 50
                            time.sleep(1)
                            continue
                        continue
                    
                    df_new = pd.DataFrame(rates)
                    required_columns = ['time', 'open', 'high', 'low', 'close']
                    if not all(col in df_new.columns for col in required_columns):
                        raise ValueError(f"Colunas essenciais ausentes: {[col for col in required_columns if col not in df_new.columns]}")
                    
                    if df_new[['open', 'high', 'low', 'close']].isnull().any().any():
                        logger.warning(f"Dados contêm valores nulos, preenchendo...")
                        df_new = df_new.fillna(method='ffill').fillna(method='bfill')
                    
                    df_new['time'] = pd.to_datetime(df_new['time'], unit='s')
                    if df_new.empty or len(df_new) < 10:
                        raise ValueError(f"Dados insuficientes após conversão: {len(df_new)} barras")
                    
                    logger.info(f"Obtidas {len(df_new)} barras no timeframe {tf}")
                    if self.data is None:
                        self.data = df_new
                        self.data = calculate_indicators(self.data)
                        if self.data is None or len(self.data) < 10:
                            raise ValueError(f"Falha ao calcular indicadores ou dados insuficientes")
                        self.last_bar_time = df_new['time'].iloc[-1]
                    elif self.last_bar_time is None or df_new['time'].iloc[-1] > self.last_bar_time:
                        self.data = pd.concat([self.data[:-1], df_new[-1:]], ignore_index=True)
                        self.data = calculate_indicators(self.data)
                        if self.data is None or len(self.data) < 10:
                            raise ValueError(f"Falha ao calcular indicadores para dados atualizados")
                        self.last_bar_time = df_new['time'].iloc[-1]
                    else:
                        logger.debug(f"Nenhuma nova barra disponível para {self.symbol}")
                        return True
                    
                    if len(self.data) >= self.lookback:
                        self.timeframe = tf
                        logger.info(f"Dados suficientes acumulados: {len(self.data)} barras no timeframe {tf}")
                        return True
                    
                    num_bars += 50
                    time.sleep(1)
                
                logger.warning(f"Falha ao obter dados suficientes no timeframe {tf}")
            
            raise ValueError(f"Dados insuficientes após {self.max_attempts} tentativas em todos os timeframes")
        
        operation_with_retry = retry_operation(operation, expected_errors=[
            "Falha na inicialização do MetaTrader 5",
            "Não foi possível obter informações da conta",
            "Erro ao obter dados históricos",
            "Falha no login do MetaTrader 5",
            "AutoTrading desabilitado no terminal MT5",
            "Símbolo não encontrado ou não selecionado"
        ])
        result, error = operation_with_retry()
        if error:
            logger.error(f"Falha ao atualizar dados para {self.symbol}: {error}")
            send_email_alert(f"Erro na Atualização de Dados para {self.symbol}", f"Falha ao atualizar dados: {error}")
        return result is not None

    def get_latest_data(self) -> pd.DataFrame:
        if self.data is None or len(self.data) < 100:
            logger.error(f"Não há dados suficientes: {len(self.data) if self.data is not None else 0} barras")
            return None
        return self.data.tail(self.lookback + 100)



# Funções de gerenciamento de trades
class TradeMonitor:
    def __init__(self, symbol: str, config: dict):
        self.symbol = symbol
        self.config = config
        self.trades = deque(maxlen=config['TRADING_CONFIG']['RANGE_WINDOW'])
        self.data_buffer = []
        self.window_size = config['TRADING_CONFIG']['RANGE_WINDOW']
        self.max_drawdown = config['TRADING_CONFIG']['MAX_DRAWDOWN']
        self.retrain_interval = config['TRADING_CONFIG']['MAX_RETRAIN_ATTEMPTS']
        self.trade_count = 0
        self.initial_balance = None
        self.current_generation = 0
        self.previous_performance = None
        self.best_gen_cache = None
        self.win_rate_history = []
        self.drawdown_recovery = False
        self.active_hedges = {}
        self.recent_returns = deque(maxlen=20)

    def add_hedge(self, position_id: int) -> None:
        self.active_hedges[position_id] = True
        logger.info(f"Hedge registrado para position_id: {position_id}")

    def has_active_hedge(self, position_id: int) -> bool:
        return self.active_hedges.get(position_id, False)

    def remove_hedge(self, position_id: int) -> None:
        if position_id in self.active_hedges:
            del self.active_hedges[position_id]
            logger.info(f"Hedge removido para position_id: {position_id}")

    def get_state(self, df: pd.DataFrame, current_price: float, position: dict = None) -> np.ndarray:
        state = [
            df['rsi'].iloc[-1],
            df['macd'].iloc[-1],
            df['macd_signal'].iloc[-1],
            df['adx'].iloc[-1],
            df['atr'].iloc[-1],
            df['stoch_rsi'].iloc[-1],
            df['close'].pct_change().std(),
            self.get_win_rate()[0],  # Use only the win rate
            position['profit'] / self.config['TRADING_CONFIG']['ACCOUNT_BALANCE'] if position else 0.0,
            abs(current_price - position['price']) / position['sl'] if position and position['sl'] != 0 else 0.0
        ]
        return np.array(state)

    def calculate_sharpe_ratio(self, risk_free_rate=0.0):
        if len(self.recent_returns) < 2:
            return 0.0
        mean_return = np.mean(self.recent_returns)
        std_return = np.std(self.recent_returns)
        return (mean_return - risk_free_rate) / std_return if std_return > 0 else 0

    def calculate_reward(self, profit: float, sl_hit: bool, tp_hit: bool, trailing_stop_hit: bool, hedge_success: bool, action: int, volatility: float) -> float:
        reward = (profit / self.config['TRADING_CONFIG']['ACCOUNT_BALANCE']) * 10
        if sl_hit:
            reward -= 0.5
        if tp_hit:
            reward += 0.5
        if trailing_stop_hit:
            reward += 0.2
        if hedge_success:
            reward += 0.2
        if profit < 0 and not (sl_hit or tp_hit or trailing_stop_hit):
            reward -= 0.3

        if hedge_success and position and self.has_active_hedge(position['ticket']):
            reward -= 0.5

        sharpe = self.calculate_sharpe_ratio()
        reward += sharpe * 0.1

        current_balance = mt5.account_info().balance
        drawdown = (self.initial_balance - current_balance) / self.initial_balance if self.initial_balance else 0
        reward -= drawdown * 0.5

        if action == 2 and volatility < 0.01:
            reward -= 0.3
        elif action == 1 and volatility > 0.05:
            reward += 0.2

        logger.debug(f"Calculated reward: {reward:.4f} (profit: {profit:.2f}, sl_hit: {sl_hit}, tp_hit: {tp_hit}, sharpe: {sharpe:.2f}, drawdown: {drawdown:.2f})")
        return reward

    def add_trade(self, profit: float, features: list, signal: float, prediction: int, sl_pips: float, tp_pips: float, sl_hit: bool, tp_hit: bool, trailing_stop_hit: bool, hedge: bool, state: np.ndarray = None, reward: float = None) -> None:
        self.trades.append(1 if profit > 0 else 0)
        self.recent_returns.append(profit / self.config['TRADING_CONFIG']['ACCOUNT_BALANCE'])
        self.data_buffer.append({
            'features': features,
            'signal': signal,
            'profit': profit,
            'prediction': prediction,
            'sl_pips': sl_pips,
            'tp_pips': tp_pips,
            'sl_hit': sl_hit,
            'tp_hit': tp_hit,
            'trailing_stop_hit': trailing_stop_hit,
            'hedge': hedge,
            'state': state,
            'reward': reward
        })
        self.trade_count += 1
        win_rate_tuple = self.get_win_rate()
        win_rate = win_rate_tuple[0]  # Extrai apenas a taxa de vitória
        self.win_rate_history.append(win_rate_tuple) # Mantém a tupla no histórico em memória
        new_win_rate = WinRateHistory(
            generation=self.current_generation,
            symbol=self.symbol,
            win_rate=win_rate,
            trade_count=self.trade_count,
            training_date=datetime.now()
        )
        global_session.add(new_win_rate)

    def get_win_rate(self) -> tuple[float, int]:
        """Retorna a taxa de vitórias e o número de trades."""
        if not self.trades:
            return 0.5, 0
        win_rate = sum(self.trades) / len(self.trades)
        return win_rate, len(self.trades)

    def check_drawdown(self, current_balance: float) -> bool:
        if self.initial_balance is None:
            self.initial_balance = current_balance
        drawdown = (self.initial_balance - current_balance) / self.initial_balance
        if drawdown > self.max_drawdown:
            logger.warning(f"Drawdown máximo ({self.max_drawdown*100:.1f}%) atingido: {drawdown*100:.1f}% para {self.symbol}")
            self.drawdown_recovery = True
            return False
        if self.drawdown_recovery and drawdown < self.max_drawdown * 0.5:
            logger.info(f"Recuperação de drawdown para {self.symbol}: {drawdown*100:.1f}%")
            self.drawdown_recovery = False
        return True

    def should_retrain(self) -> bool:
        if self.trade_count < self.retrain_interval * 2 or len(self.data_buffer) < self.retrain_interval * 2:
            return False
        recent_win_rates_tuples = self.win_rate_history[-20:] if len(self.win_rate_history) >= 20 else self.win_rate_history
        if len(recent_win_rates_tuples) > 1:
            win_rates_only = [item[0] for item in recent_win_rates_tuples]
            if max(win_rates_only) - min(win_rates_only) < 0.05:
                logger.info("Performance estagnada, iniciando retrreinamento")
            return True
        win_rate, _ = self.get_win_rate()
        return win_rate < self.config['MIN_WIN_RATE']

    def get_training_data(self, lookback: int) -> tuple:
        max_samples = 1000
        start_idx = max(0, len(self.data_buffer) - max_samples)
        X, y_signal, y_sl, y_tp, y_hedge, y_trailing = [], [], [], [], [], []
        for i in range(start_idx + lookback, len(self.data_buffer)):
            features = [d['features'] for d in self.data_buffer[i-lookback:i]]
            X.append(features)
            y_signal.append(self.data_buffer[i]['signal'])
            y_sl.append(self.data_buffer[i]['sl_pips'])
            y_tp.append(self.data_buffer[i]['tp_pips'])
            y_hedge.append(1 if self.data_buffer[i].get('hedge', False) else 0)
            y_trailing.append(self.data_buffer[i].get('trailing_stop_pips', 0))
        
        # Converter y_signal para one-hot encoding se necessário
        y_signal = np.array(y_signal)
        if len(y_signal) > 0:
            from tensorflow.keras.utils import to_categorical
            # Assumir que os sinais estão em formato de classe (0, 1, 2)
            y_signal = to_categorical(y_signal, num_classes=3)
        
        return np.array(X), y_signal, np.array(y_sl), np.array(y_tp), np.array(y_hedge), np.array(y_trailing)

    def evaluate_model(self, model, X: np.ndarray, y_signal: np.ndarray) -> float:
        if len(X) == 0:
            return 0
        def operation():
            predictions = model.predict(X)
            # O modelo retorna [signal, sl, tp, hedge, trailing]
            y_pred_signal = predictions[0] if isinstance(predictions, list) else predictions
            
            # Converter predições de probabilidade para classes
            y_pred_classes = np.argmax(y_pred_signal, axis=1)
            
            # Converter y_signal one-hot para classes se necessário
            if y_signal.ndim > 1 and y_signal.shape[1] > 1:
                y_true_classes = np.argmax(y_signal, axis=1)
            else:
                y_true_classes = y_signal
            
            return accuracy_score(y_true_classes, y_pred_classes)
        result, error = retry_operation(operation)()
        return result if result is not None else 0

def calculate_position_size(account_balance: float, risk_per_trade: float, atr: float, current_price: float, pip_value: float, win_rate: float, avg_profit_loss: float, drawdown_recovery: bool, symbol: str) -> float:
    """
    Calcula o tamanho da posição com base no risco e limites de segurança.
    Implementa os limites de segurança do modelo GOLD para evitar lotes altos.
    """
    def operation():
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"Não foi possível obter informações do símbolo {symbol}")
            return CONFIG["TRADING_CONFIG"]["MIN_POSITION_SIZE"]
        
        account_info = mt5.account_info()
        if account_info is None:
            logger.error("Não foi possível obter informações da conta")
            return CONFIG["TRADING_CONFIG"]["MIN_POSITION_SIZE"]
        
        free_margin = account_info.margin_free
        leverage = account_info.leverage or 100
        volume_min = max(symbol_info.volume_min, CONFIG["TRADING_CONFIG"]["MIN_POSITION_SIZE"])
        volume_max = min(symbol_info.volume_max, CONFIG["TRADING_CONFIG"]["MAX_POSITION_SIZE"])
        volume_step = symbol_info.volume_step
        contract_size = symbol_info.trade_contract_size or 100000

        # Limitar o risco máximo por trade
        max_risk_allowed = CONFIG["TRADING_CONFIG"]["MAX_RISK_PERCENTAGE"]
        base_risk = min(max(risk_per_trade, 0.005), max_risk_allowed)  # Entre 0.5% e 2%
        
        if drawdown_recovery:
            base_risk *= 0.5
            logger.info(f"Modo de recuperação de drawdown, risco reduzido para {base_risk:.4f}")
        
        if win_rate > 0.6 and avg_profit_loss > 0:
            risk_adjusted = min(base_risk * 1.2, max_risk_allowed)
            logger.info(f"Win rate alto ({win_rate:.2f}), aumentando risco para {risk_adjusted:.4f}")
        else:
            risk_adjusted = base_risk
        
        # Usar apenas 50% da margem livre para maior segurança
        safe_margin = free_margin * 0.5
        
        # Calcular volume baseado no risco
        risk_amount = account_balance * risk_adjusted
        
        # Limitar stop loss para evitar riscos excessivos
        max_sl_pips = min(atr / pip_value * 2, 100)  # Máximo 100 pips
        sl_pips = max(atr / pip_value, 10)  # Mínimo 10 pips
        sl_pips = min(sl_pips, max_sl_pips)
        
        # Calcular volume baseado no stop loss
        volume_by_risk = risk_amount / (sl_pips * pip_value * contract_size)
        
        # Calcular volume baseado na margem disponível
        margin_required_per_lot = (current_price * contract_size) / leverage
        volume_by_margin = safe_margin / margin_required_per_lot
        
        # Usar o menor dos dois volumes
        volume = min(volume_by_risk, volume_by_margin)
        
        # Aplicar limites de volume do símbolo e configuração
        volume = max(volume_min, min(volume, volume_max))
        
        # Arredondar para o step do volume
        if volume_step > 0:
            volume = round(volume / volume_step) * volume_step
        
        # Verificação final de segurança
        final_margin_required = volume * margin_required_per_lot
        if final_margin_required > safe_margin:
            volume = safe_margin / margin_required_per_lot
            volume = max(volume_min, min(volume, volume_max))
            if volume_step > 0:
                volume = round(volume / volume_step) * volume_step
        
        logger.info(f"Volume calculado para {symbol}: {volume:.2f} lotes (risco: {risk_adjusted:.4f}, margem livre: {free_margin:.2f})")
        return volume
    
    result, error = retry_operation(operation)()
    if error:
        logger.error(f"Erro ao calcular tamanho da posição: {error}")
        return CONFIG["TRADING_CONFIG"]["MIN_POSITION_SIZE"]
    return result if result is not None else CONFIG["TRADING_CONFIG"]["MIN_POSITION_SIZE"]

def prepare_data(df: pd.DataFrame, symbol: str, lookback: int) -> tuple:
    cache_key = (symbol, df.shape[0], lookback)
    if cache_key in preparation_cache:
        logger.info(f"Usando dados preparados em cache para {symbol}")
        return preparation_cache[cache_key]
    cache_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"prepared_data_{symbol}.pkl")
    def operation():
        if df is None or df.empty:
            raise ValueError("DataFrame de entrada é None ou vazio")
        logger.info(f"Preparing data for {symbol}: DataFrame shape={df.shape}")
        if os.path.exists(cache_path):
            cached_data = joblib.load(cache_path)
            last_time = cached_data['df']['time'].iloc[-1]
            new_data = df[df['time'] > last_time]
            if not new_data.empty:
                df_clean = pd.concat([cached_data['df'], new_data]).tail(lookback + 200)
                df_clean = calculate_indicators(df_clean)
            else:
                return (cached_data['X'], cached_data['y_signal'], cached_data['y_sl'],
                        cached_data['y_tp'], cached_data['y_hedge'], cached_data['y_trailing'], cached_data['scaler'])
        else:
            df_clean = df.copy()
        min_bars = max(lookback, 30)
        if len(df_clean) < min_bars:
            logger.warning(f"Dados insuficientes: {len(df_clean)} barras, mínimo {min_bars}. Tentando preencher...")
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        if len(df_clean) < min_bars:
            raise ValueError(f"Dados insuficientes após preenchimento: {len(df_clean)} barras")
        df_clean['price_diff'] = df_clean['close'].shift(-1) - df_clean['close']
        # Criar sinal com 3 classes: 0=venda, 1=neutro, 2=compra
        threshold = df_clean['price_diff'].std() * 0.5
        df_clean['signal'] = np.where(
            df_clean['price_diff'] > threshold, 2,  # Compra
            np.where(df_clean['price_diff'] < -threshold, 0, 1)  # Venda ou Neutro
        )
        df_clean['move_pips'] = abs(df_clean['price_diff']) / 0.0001
        df_clean['sl_pips'] = df_clean['atr'].rolling(window=14).mean() / 0.0001
        df_clean['tp_pips'] = df_clean['sl_pips'] * 2
        df_clean['volatility'] = df_clean['close'].pct_change().rolling(window=14).std()
        df_clean['signal_strength'] = df_clean['signal'].rolling(window=5).mean().abs()
        df_clean['hedge_signal'] = np.where(
            (df_clean['volatility'] > df_clean['volatility'].mean()) &
            (df_clean['signal_strength'] < 0.5), 1, 0
        )
        df_clean['trailing_stop_pips'] = df_clean['atr'].rolling(window=14).mean() / 0.0001 * 1.5
        df_clean['trailing_stop_pips'] = df_clean['trailing_stop_pips'].clip(lower=10, upper=100)
        features = ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi', 'realized_vol']
        for feature in features:
            if feature not in df_clean.columns:
                logger.warning(f"Feature {feature} ausente, preenchendo com 0.0")
                df_clean[feature] = 0.0
            if df_clean[feature].isnull().any() or np.isinf(df_clean[feature]).any():
                logger.warning(f"Indicador {feature} contém nulos ou infinitos")
                df_clean[feature] = df_clean[feature].replace([np.inf, -np.inf], np.nan).ffill().bfill()
        X, y_signal, y_sl, y_tp, y_hedge, y_trailing = [], [], [], [], [], []
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df_clean[features])
        for i in range(lookback, len(df_clean)):
            X.append(scaled_data[i-lookback:i])
            y_signal.append(df_clean['signal'].iloc[i])
            y_sl.append(df_clean['sl_pips'].iloc[i])
            y_tp.append(df_clean['tp_pips'].iloc[i])
            y_hedge.append(df_clean['hedge_signal'].iloc[i])
            y_trailing.append(df_clean['trailing_stop_pips'].iloc[i])
        X = np.array(X)
        y_signal = np.array(y_signal)
        y_sl = np.array(y_sl)
        y_tp = np.array(y_tp)
        y_hedge = np.array(y_hedge)
        y_trailing = np.array(y_trailing)
        
        # Converter y_signal para one-hot encoding (3 classes: 0=venda, 1=neutro, 2=compra)
        from tensorflow.keras.utils import to_categorical
        y_signal = to_categorical(y_signal, num_classes=3)
        if len(X) < 1:
            raise ValueError(f"Nenhum dado de treinamento gerado: {len(X)} amostras")
        cache_data = {
            'df': df_clean,
            'X': X,
            'y_signal': y_signal,
            'y_sl': y_sl,
            'y_tp': y_tp,
            'y_hedge': y_hedge,
            'y_trailing': y_trailing,
            'scaler': scaler
        }
        joblib.dump(cache_data, cache_path)
        logger.info(f"Prepared data for {symbol}: X_shape={X.shape}, y_signal_shape={y_signal.shape}")
        preparation_cache[cache_key] = (X, y_signal, y_sl, y_tp, y_hedge, y_trailing, scaler)
        return X, y_signal, y_sl, y_tp, y_hedge, y_trailing, scaler
    result, error = retry_operation(operation)()
    if error:
        logger.error(f"Erro ao preparar dados: {error}")
        return None, None, None, None, None, None, None
    return result

@retry_operation(session=global_session, expected_errors=["Timeout", "Connection error", "trade disabled", "not enough money", "market closed", "order failed - null result", "symbol not available", "symbol not visible", "MT5 terminal not connected"])
def send_order(symbol: str, action: str, volume: float, price: float, sl: float, tp: float, trade_monitor: TradeMonitor, features: list, signal: float, prediction: int, sl_pips: float, tp_pips: float, trailing_pred: float, config: dict, hedge: bool = False, dqn_agent: DQN_Agent = None) -> tuple:
    # Verificar se o terminal está conectado e o trading está habilitado
    terminal_info = mt5.terminal_info()
    if not terminal_info:
        raise Exception("MT5 terminal not connected")
    
    if not terminal_info.trade_allowed:
        raise Exception("trade disabled")
    
    # Verificar se o mercado está aberto para o símbolo
    symbol_info = mt5.symbol_info(symbol)
    if not symbol_info:
        logger.error(f"Não foi possível obter informações do símbolo {symbol}")
        raise Exception("symbol not available")
    
    # Verificar se o símbolo está visível e disponível para trading
    if not symbol_info.visible:
        logger.error(f"Símbolo {symbol} não está visível no Market Watch")
        raise Exception("symbol not visible")
    
    order_type = mt5.ORDER_TYPE_BUY if action == "buy" else mt5.ORDER_TYPE_SELL
    tick_size = symbol_info.trade_tick_size or symbol_info.point
    if tick_size <= 0:
        logger.error(f"Tick size inválido: {tick_size}, usando valor padrão")
        tick_size = 0.0001
    min_stop_points = max(symbol_info.trade_stops_level, 20)
    min_stop_distance = min_stop_points * symbol_info.point
    logger.debug(f"Symbol info: trade_stops_level={symbol_info.trade_stops_level}, point={symbol_info.point}, min_stop_distance={min_stop_distance:.5f}")

    volume_min = symbol_info.volume_min
    volume_max = symbol_info.volume_max
    volume_step = symbol_info.volume_step
    if volume < volume_min or volume > volume_max:
        logger.error(f"Volume {volume} fora dos limites: min={volume_min}, max={volume_max}")
        return False, 0, False, False, False
    if round(volume / volume_step, 8) % 1 != 0:
        logger.error(f"Volume {volume} não é múltiplo de volume_step={volume_step}")
        return False, 0, False, False, False

    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        logger.error(f"Não foi possível obter tick para {symbol}")
        return False, 0, False, False, False
    current_price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
    logger.info(f"Enviando ordem: {action} {volume:.2f} lotes de {symbol}, price={current_price:.5f}")

    pip_value = get_pip_value(symbol)

    if order_type == mt5.ORDER_TYPE_BUY:
        adjusted_sl = current_price - max(min_stop_distance, sl_pips * pip_value)
        adjusted_tp = current_price + max(min_stop_distance, tp_pips * pip_value)
    else:
        adjusted_sl = current_price + max(min_stop_distance, sl_pips * pip_value)
        adjusted_tp = current_price - max(min_stop_distance, tp_pips * pip_value)

    if order_type == mt5.ORDER_TYPE_BUY:
        if adjusted_sl >= current_price or adjusted_tp <= current_price:
            logger.warning(f"SL ({adjusted_sl:.5f}) ou TP ({adjusted_tp:.5f}) inválido para compra, ajustando")
            adjusted_sl = current_price - min_stop_distance * 1.1
            adjusted_tp = current_price + min_stop_distance * 1.1
    else:
        if adjusted_sl <= current_price or adjusted_tp >= current_price:
            logger.warning(f"SL ({adjusted_sl:.5f}) ou TP ({adjusted_tp:.5f}) inválido para venda, ajustando")
            adjusted_sl = current_price + min_stop_distance * 1.1
            adjusted_tp = current_price - min_stop_distance * 1.1

    def align_to_tick_size(value: float, tick_size: float) -> float:
        if tick_size <= 0:
            logger.error(f"Tick size inválido: {tick_size}, usando valor padrão")
            tick_size = 0.0001
        return round(value / tick_size) * tick_size

    adjusted_sl = align_to_tick_size(adjusted_sl, tick_size)
    adjusted_tp = align_to_tick_size(adjusted_tp, tick_size)

    sl_distance = abs(current_price - adjusted_sl)
    tp_distance = abs(current_price - adjusted_tp)
    if sl_distance < min_stop_distance or tp_distance < min_stop_distance:
        logger.warning(f"SL/TP ajustado inválido: SL={adjusted_sl:.5f}, TP={adjusted_tp:.5f}, distância mínima={min_stop_distance:.5f}")
        if order_type == mt5.ORDER_TYPE_BUY:
            adjusted_sl = current_price - min_stop_distance * 1.1
            adjusted_tp = current_price + min_stop_distance * 1.1
        else:
            adjusted_sl = current_price + min_stop_distance * 1.1
            adjusted_tp = current_price - min_stop_distance * 1.1
        adjusted_sl = align_to_tick_size(adjusted_sl, tick_size)
        adjusted_tp = align_to_tick_size(adjusted_tp, tick_size)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": current_price,
        "sl": adjusted_sl,
        "tp": adjusted_tp,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
        "magic": config['TRADING_CONFIG']['MAGIC_NUMBER']
    }
    logger.debug(f"Order send request: {request}")
    result = mt5.order_send(request)
    
    if result is None:
        last_error = mt5.last_error()
        error_msg = f"Falha ao enviar ordem para {symbol} (resultado nulo). Último erro MT5: {last_error}"
        logger.error(error_msg)
        
        # Verificar se é um erro que não deve ser tentado novamente
        if last_error and (last_error[0] in [10018, 10019, 10020, 10021, 10027]):  # Códigos de erro que não devem ser tentados novamente
            logger.error(f"Erro MT5 não recuperável: {last_error}. Não tentando novamente.")
            raise Exception("market closed")  # Força o decorador a não tentar novamente
        
        # Para outros erros de resultado nulo, também não tentar novamente
        raise Exception("order failed - null result")
        
    logger.debug(f"Order send result: {result._asdict()}")

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(f"Ordem falhou: {result.comment}, retcode={result.retcode}")
        return False, 0, False, False, False
    if not hasattr(result, 'order') or result.order is None:
        logger.error(f"Order result does not contain valid ticket: {result._asdict()}")
        return False, 0, False, False, False

        position_id = result.order
        profit = 0
        sl_hit = False
        tp_hit = False
        trailing_stop_hit = False
        hedge_success = False
        entry_price = current_price
        last_trailing_sl = adjusted_sl
        min_price_change = pip_value * 10
        min_sl_change = tick_size * 2
        last_modify_time = 0

        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 100)
        if rates is None or len(rates) == 0:
            logger.error(f"Erro ao obter dados históricos para cálculo de ATR para {symbol}")
            return False, 0, False, False, False
        atr_df = pd.DataFrame(rates)
        try:
            atr_df = calculate_indicators(atr_df)
            if atr_df is None or 'atr' not in atr_df.columns or atr_df['atr'].isnull().any():
                logger.error(f"Falha ao calcular indicadores para ATR em {symbol}, usando ATR padrão")
                atr = pip_value * 50
            else:
                atr = atr_df['atr'].iloc[-1]
        except Exception as e:
            logger.error(f"Erro ao calcular indicadores para ATR: {e}")
            atr = pip_value * 50

        position = {'price': entry_price, 'sl': adjusted_sl, 'profit': 0}
        state = trade_monitor.get_state(atr_df, current_price, position)
        min_holding_bars = 5
        bars_held = 0
        while True:
            positions = mt5.positions_get(symbol=symbol)
            position_exists = False
            for pos in positions:
                if pos.ticket == position_id:
                    position_exists = True
                    tick = mt5.symbol_info_tick(symbol)
                    if not tick:
                        logger.error(f"Não foi possível obter tick para {symbol}")
                        continue
                    current_price = tick.bid if action == "buy" else tick.ask
                    profit = pos.profit
                    position['profit'] = profit
                    bars_held += 1

                    state = trade_monitor.get_state(atr_df, current_price, position)
                    dqn_action = dqn_agent.act(state) if dqn_agent else None

                    if dqn_action == 1 and bars_held < min_holding_bars:
                        logger.debug(f"Ignorando ação de fechamento precoce: barras_held={bars_held} < {min_holding_bars}")
                        continue

                    if dqn_action == 2 and not trade_monitor.has_active_hedge(position_id) and hedge:
                        hedge_volume = volume * 0.5
                        hedge_volume = max(volume_min, round(hedge_volume / volume_step) * volume_step)
                        if hedge_volume > volume_max:
                            logger.warning(f"Hedge volume ({hedge_volume:.2f}) excede volume máximo ({volume_max}), pulando hedge")
                            hedge_success = False
                            continue
                        if hedge_volume < volume_min:
                            logger.warning(f"Hedge volume ({hedge_volume:.2f}) abaixo de volume mínimo ({volume_min}), ajustando para mínimo")
                            hedge_volume = volume_min
                        hedge_action = "sell" if action == "buy" else "buy"
                        hedge_sl_pips = sl_pips
                        hedge_tp_pips = tp_pips
                        hedge_price = current_price
                        if hedge_action == "buy":
                            hedge_sl = hedge_price - max(min_stop_distance, hedge_sl_pips * pip_value)
                            hedge_tp = hedge_price + max(min_stop_distance, hedge_tp_pips * pip_value)
                        else:
                            hedge_sl = hedge_price + max(min_stop_distance, hedge_sl_pips * pip_value)
                            hedge_tp = hedge_price - max(min_stop_distance, hedge_tp_pips * pip_value)
                        hedge_sl = align_to_tick_size(hedge_sl, tick_size)
                        hedge_tp = align_to_tick_size(hedge_tp, tick_size)
                        if abs(hedge_price - hedge_sl) < min_stop_distance or abs(hedge_price - hedge_tp) < min_stop_distance:
                            logger.warning(f"Hedge SL/TP inválido: ajustando para mínimo ({min_stop_distance:.5f})")
                            if hedge_action == "buy":
                                hedge_sl = hedge_price - min_stop_distance * 1.1
                                hedge_tp = hedge_price + min_stop_distance * 1.1
                            else:
                                hedge_sl = hedge_price + min_stop_distance * 1.1
                                hedge_tp = hedge_price - min_stop_distance * 1.1
                            hedge_sl = align_to_tick_size(hedge_sl, tick_size)
                            hedge_tp = align_to_tick_size(hedge_tp, tick_size)
                        hedge_request = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": symbol,
                            "volume": float(hedge_volume),
                            "type": mt5.ORDER_TYPE_BUY if hedge_action == "buy" else mt5.ORDER_TYPE_SELL,
                            "price": hedge_price,
                            "sl": hedge_sl,
                            "tp": hedge_tp,
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC
                        }
                        logger.debug(f"Hedge request: {hedge_request}")
                        hedge_result = mt5.order_send(hedge_request)
                        if hedge_result.retcode == mt5.TRADE_RETCODE_DONE:
                            logger.info(f"Hedge aberto para {symbol}: {hedge_action} {hedge_volume:.2f} lotes")
                            trade_monitor.add_hedge(position_id)
                            hedge_success = True
                        else:
                            logger.error(f"Falha ao abrir hedge: {hedge_result.comment}, retcode={hedge_result.retcode}")
                            send_email_alert(f"Falha ao Abrir Hedge para {symbol}", f"Erro: {hedge_result.comment}, retcode={hedge_result.retcode}")
                            hedge_success = False

                    new_trailing_sl = calculate_trailing_stop(current_price, entry_price, atr, pip_value, action, config['TRAILING_STOP_FACTOR'], trailing_pred, symbol)
                    if new_trailing_sl is None:
                        logger.error("Trailing stop inválido, mantendo SL atual")
                        continue

                    price_change = abs(current_price - entry_price)
                    if price_change < min_price_change:
                        logger.debug(f"Preço mudou apenas {price_change:.5f}, aguardando movimento maior")
                        continue

                    sl_change = abs(new_trailing_sl - last_trailing_sl)
                    if sl_change < min_sl_change:
                        logger.debug(f"Alteração de SL muito pequena: {sl_change:.5f} < {min_sl_change:.5f}")
                        continue

                    current_sl_distance = abs(current_price - new_trailing_sl)
                    if current_sl_distance < min_stop_distance:
                        logger.warning(f"SL muito próximo do preço atual: {current_sl_distance:.5f} < {min_stop_distance:.5f}")
                        new_trailing_sl = current_price - min_stop_distance if action == "buy" else current_price + min_stop_distance
                        new_trailing_sl = align_to_tick_size(new_trailing_sl, tick_size)

                    if action == "buy" and new_trailing_sl >= current_price:
                        logger.warning(f"SL inválido para compra: {new_trailing_sl:.5f} >= {current_price:.5f}")
                        new_trailing_sl = current_price - min_stop_distance
                        new_trailing_sl = align_to_tick_size(new_trailing_sl, tick_size)
                    elif action == "sell" and new_trailing_sl <= current_price:
                        logger.warning(f"SL inválido para venda: {new_trailing_sl:.5f} <= {current_price:.5f}")
                        new_trailing_sl = current_price + min_stop_distance
                        new_trailing_sl = align_to_tick_size(new_trailing_sl, tick_size)

                    current_time = time.time()
                    if current_time - last_modify_time < 5:
                        logger.debug(f"Aguardando cooldown para modificação de SL: {current_time - last_modify_time:.2f}s")
                        continue

                    if (action == "buy" and new_trailing_sl > last_trailing_sl) or (action == "sell" and new_trailing_sl < last_trailing_sl):
                        positions = mt5.positions_get(symbol=symbol)
                        position_exists = False
                        for p in positions:
                            if p.ticket == position_id:
                                position_exists = True
                                break
                        if not position_exists:
                            logger.warning(f"Posição {position_id} não encontrada para {symbol}, abortando modificação")
                            trade_monitor.remove_hedge(position_id)
                            break

                        modify_request = {
                            "action": mt5.TRADE_ACTION_SLTP,
                            "position": pos.ticket,
                            "sl": new_trailing_sl,
                            "tp": adjusted_tp,
                            "symbol": symbol,
                            "magic": 0,
                            "comment": "Trailing Stop Update"
                        }
                        logger.debug(f"Modify request: {modify_request}, current_price={current_price:.5f}, "
                                     f"sl_distance={abs(current_price - new_trailing_sl):.5f}, "
                                     f"min_stop_distance={min_stop_distance:.5f}")
                        modify_result = mt5.order_send(modify_request)
                        if modify_result.retcode == mt5.TRADE_RETCODE_DONE:
                            last_trailing_sl = new_trailing_sl
                            last_modify_time = current_time
                            logger.info(f" trailing stop atualizado para {new_trailing_sl:.5f}")
                        else:
                            logger.error(f"Falha ao modificar trailing stop: retcode={modify_result.retcode}, "
                                         f"comment={modify_result.comment}, result={modify_result._asdict()}")

                    if action == "buy" and current_price <= adjusted_sl:
                        sl_hit = True
                        break
                    elif action == "sell" and current_price >= adjusted_sl:
                        sl_hit = True
                        break
                    if action == "buy" and current_price >= adjusted_tp:
                        tp_hit = True
                        break
                    elif action == "sell" and current_price <= adjusted_tp:
                        tp_hit = True
                        break
                    if new_trailing_sl and (
                        (action == "buy" and current_price <= new_trailing_sl) or
                        (action == "sell" and current_price >= new_trailing_sl)
                    ):
                        trailing_stop_hit = True
                        break

            if not position_exists:
                logger.info(f"Posição {position_id} não encontrada, provavelmente fechada")
                trade_monitor.remove_hedge(position_id)
                break

            if dqn_agent:
                next_state = trade_monitor.get_state(atr_df, current_price, position)
                volatility = atr_df['realized_vol'].iloc[-1]
                reward = trade_monitor.calculate_reward(profit, sl_hit, tp_hit, trailing_stop_hit, hedge_success, dqn_action, volatility)
                done = not position_exists or sl_hit or tp_hit or trailing_stop_hit
                dqn_agent.remember(state, dqn_action, reward, next_state, done)
                dqn_agent.replay()
                if done:
                    dqn_agent.update_target_model()
                    dqn_agent.save()

            time.sleep(10)

        reward = trade_monitor.calculate_reward(profit, sl_hit, tp_hit, trailing_stop_hit, hedge_success, dqn_action, volatility)
        trade_monitor.add_trade(profit, features, signal, prediction, sl_pips, tp_pips, sl_hit, tp_hit, trailing_stop_hit, hedge, state, reward)
        return True, profit, sl_hit, tp_hit, trailing_stop_hit





def combine_signals(signals: dict, weights: dict) -> float:
    try:
        combined = sum(signals[key] * weights.get(key, 1.0) for key in signals)
        normalized = combined / sum(weights.values())
        return normalized
    except Exception as e:
        logger.error(f"Erro ao combinar sinais: {e}")
        return 0

def should_hedge(df: pd.DataFrame, hedge_prob: float, signal_strength: float, params: dict) -> bool:
    try:
        volatility = df['close'].pct_change().rolling(window=14).std().iloc[-1]
        last_hedge_time = getattr(should_hedge, 'last_hedge_time', None)
        current_time = datetime.now(timezone.utc)
        logger.debug(f"should_hedge: hedge_prob={hedge_prob:.2f}, volatility={volatility:.4f}, signal_strength={signal_strength:.2f}, params={params}")
        if last_hedge_time and (current_time - last_hedge_time).total_seconds() < 300:
            logger.debug("Hedge bloqueado: menos de 5 minutos desde o último hedge")
            return False
        if hedge_prob > params['hedge_threshold'] and volatility > params['volatility_threshold'] and abs(signal_strength) < 0.5:
            logger.info(f"Hedge acionado: hedge_prob={hedge_prob:.2f} > {params['hedge_threshold']}, volatility={volatility:.4f} > {params['volatility_threshold']}, signal_strength={signal_strength:.2f}")
            should_hedge.last_hedge_time = current_time
            return True
        return False
    except Exception as e:
        logger.error(f"Erro ao verificar hedge: {e}")
        return False

def calculate_dynamic_win_rate_limit(symbol: str, config: dict) -> float:
    try:
        base_win_rate = config['TRADING_CONFIG']['MIN_WIN_RATE']
        volatility = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 100)
        if volatility is None:
            return base_win_rate
        df_vol = pd.DataFrame(volatility)
        volatility_std = df_vol['close'].pct_change().std()
        return max(0.3, min(0.7, base_win_rate * (1 + volatility_std)))
    except Exception as e:
        logger.error(f"Erro ao calcular limite de win rate dinâmico: {e}")
        return config['TRADING_CONFIG']['MIN_WIN_RATE']

def retrain_async(X: np.ndarray, y_signal: np.ndarray, y_sl: np.ndarray, y_tp: np.ndarray, y_hedge: np.ndarray, y_trailing: np.ndarray, trade_monitor: TradeMonitor, df: pd.DataFrame, scaler, lookback: int, shared_dict: dict, config: dict) -> None:
    try:
        start_time = time.perf_counter()
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"model_gen{trade_monitor.current_generation}_{trade_monitor.symbol}.h5")
        if os.path.exists(model_path):
            model = load_model(model_path)
            model.compile(
                optimizer=Adam(learning_rate=0.0001),
                loss={
                    'signal': losses.MeanSquaredError(),
                    'sl': losses.MeanSquaredError(),
                    'tp': losses.MeanSquaredError(),
                    'hedge': losses.BinaryCrossentropy(),
                    'trailing': losses.MeanSquaredError()
                },
                loss_weights={'signal': 1.0, 'sl': 0.5, 'tp': 0.5, 'hedge': 0.3, 'trailing': 0.4}
            )
        else:
            model, _ = train_lstm_models(X, y_signal, y_sl, y_tp, y_hedge, y_trailing, config)
        test_size = int(len(X) * 0.2)
        if test_size > 0:
            X_test, y_signal_test = X[-test_size:], y_signal[-test_size:]
            accuracy = trade_monitor.evaluate_model(model, X_test, y_signal_test)
            if accuracy < config['MIN_WIN_RATE']:
                logger.warning(f"Acurácia de validação {accuracy:.2f} abaixo do mínimo, descartando modelo")
                return
        trade_monitor.current_generation += 1
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"model_gen{trade_monitor.current_generation}_{trade_monitor.symbol}.h5")
        model.save(model_path)
        new_model_gen = ModelGeneration(
            generation=trade_monitor.current_generation,
            symbol=trade_monitor.symbol,
            accuracy=accuracy,
            total_return=0.0,
            sharpe_ratio=0.0,
            training_date=datetime.now(),
            model_path=model_path
        )
        global_session.add(new_model_gen)
        global_session.commit()
        shared_dict[trade_monitor.symbol] = {
            'model': model_path,
            'scaler': scaler,
            'accuracy': accuracy
        }
        logger.info(f"Modelo retrreinado para {trade_monitor.symbol}: Geração {trade_monitor.current_generation}, Acurácia {accuracy:.2f}")
        logger.info(f"Retrreinamento concluído em {time.perf_counter() - start_time:.2f} segundos")
        send_email_alert(
            f"Modelo Retrreinado para {trade_monitor.symbol}",
            f"Geração: {trade_monitor.current_generation}, Acurácia: {accuracy:.2f}"
        )
    except Exception as e:
        logger.error(f"Erro no retrreinamento: {e}\n{traceback.format_exc()}")
        send_email_alert("Erro no Retrreinamento", f"Falha no retrreinamento: {e}")

class TradingBot:
    def __init__(self, symbols: list, timeframe_preference: str, account_balance: float, risk_per_trade: float, config: dict):
        self.symbols = symbols
        self.timeframe_preference = timeframe_preference
        self.account_balance = account_balance
        self.risk_per_trade = risk_per_trade
        self.config = config
        self.data_managers = {}
        self.trade_monitors = {}
        self.models = {}
        self.scalers = {}
        self.dqn_agents = {}
        self.concrete_predict_fns = {}  # Cache for concrete prediction functions
        self.strategy_params = {
            symbol: {
                'rsi_overbought': 70,
                'rsi_oversold': 30,
                'adx_threshold': config['TRADING_CONFIG']['ATR_THRESHOLD'],
                'stoch_rsi_overbought': 80,
                'stoch_rsi_oversold': 20,
                'hedge_threshold': 0.7,
                'volatility_threshold': 0.02
            } for symbol in symbols
        }
        self.timeframes = {
            'minuto': mt5.TIMEFRAME_M1,
            'muito_curto': mt5.TIMEFRAME_M5,
            'curto': mt5.TIMEFRAME_M15,
            'médio': mt5.TIMEFRAME_M30,
            'longo': mt5.TIMEFRAME_H1,
            'diário': mt5.TIMEFRAME_D1,
        }
        self.initialize()

    def initialize(self):
        if not connect_mt5():
            raise RuntimeError("Falha ao conectar ao MetaTrader 5")
        
        # Validar símbolos
        valid_symbols = []
        for symbol in self.symbols:
            if mt5.symbol_select(symbol, True):
                symbol_info = mt5.symbol_info(symbol)
                if symbol_info is not None:
                    valid_symbols.append(symbol)
                    logger.info(f"Símbolo {symbol} selecionado com sucesso")
                else:
                    logger.error(f"Símbolo {symbol} selecionado, mas informações não disponíveis")
            else:
                logger.error(f"Símbolo {symbol} não encontrado no MT5. Verifique o nome do símbolo.")
        self.symbols = valid_symbols
        if not self.symbols:
            raise RuntimeError("Nenhum símbolo válido encontrado para trading")
        
        Base.metadata.create_all(engine)
        migrate_database()
        
        expected_features = ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi', 'realized_vol']
        
        for symbol in self.symbols:
            self.data_managers[symbol] = DataManager(symbol, self.timeframes[self.timeframe_preference], self.config["TRADING_CONFIG"]["LOOKBACK"])
            self.trade_monitors[symbol] = TradeMonitor(symbol, self.config)
            self.dqn_agents[symbol] = DQN_Agent(state_size=10, action_size=3, symbol=symbol, config=self.config)
            self.dqn_agents[symbol].load()
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"model_{symbol}.h5")
            scaler_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"scaler_{symbol}.pkl")
            try:
                if os.path.exists(model_path) and os.path.exists(scaler_path):
                    self.models[symbol] = load_model(model_path)
                    self.scalers[symbol] = joblib.load(scaler_path)
                    # Check if scaler feature names match expected features
                    if hasattr(self.scalers[symbol], 'feature_names_in_'):
                        if set(self.scalers[symbol].feature_names_in_) != set(expected_features):
                            logger.warning(f"Scaler para {symbol} tem features incompatíveis: {self.scalers[symbol].feature_names_in_}. Retrainando...")
                            os.remove(scaler_path)  # Remove outdated scaler
                            raise FileNotFoundError("Scaler inválido, será retrainado")
                    logger.info(f"Modelo e scaler carregados para {symbol}")
                else:
                    logger.warning(f"Modelo ou scaler não encontrado para {symbol}, iniciando treinamento inicial")
                    df = get_historical_data(symbol, self.timeframes[self.timeframe_preference], self.config["TRADING_CONFIG"]["LOOKBACK"] + 300)
                    if df is not None and not df.empty:
                        df = calculate_indicators(df)
                        X, y_signal, y_sl, y_tp, y_hedge, y_trailing, scaler = prepare_data(df, symbol, self.config["TRADING_CONFIG"]["LOOKBACK"])
                        if X is not None and len(X) > 0:
                            model, _ = train_lstm_models(X, y_signal, y_sl, y_tp, y_hedge, y_trailing, self.config)
                            if model is not None:
                                model.save(model_path)
                                joblib.dump(scaler, scaler_path)
                                self.models[symbol] = model
                                self.scalers[symbol] = scaler
                                logger.info(f"Modelo inicial treinado e salvo para {symbol}")
                            else:
                                raise RuntimeError(f"Falha ao treinar modelo inicial para {symbol}")
                        else:
                            raise RuntimeError(f"Falha ao preparar dados para treinamento inicial de {symbol}")
                    else:
                        raise RuntimeError(f"Falha ao obter dados históricos para {symbol}")
            except Exception as e:
                logger.error(f"Erro ao carregar modelo ou scaler para {symbol}: {e}\n{traceback.format_exc()}")
                send_email_alert(f"Erro na Inicialização para {symbol}", f"Falha ao carregar modelo ou scaler: {e}")
                self.models[symbol] = None
                self.scalers[symbol] = MinMaxScaler()
                logger.warning(f"Continuando sem modelo para {symbol}, trading desativado até retrreinamento")
            if not connect_mt5():
                raise RuntimeError("Falha ao conectar ao MetaTrader 5")
            
            # Validar símbolos
            valid_symbols = []
            for symbol in self.symbols:
                if mt5.symbol_select(symbol, True):
                    symbol_info = mt5.symbol_info(symbol)
                    if symbol_info is not None:
                        valid_symbols.append(symbol)
                        logger.info(f"Símbolo {symbol} selecionado com sucesso")
                    else:
                        logger.error(f"Símbolo {symbol} selecionado, mas informações não disponíveis")
                else:
                    logger.error(f"Símbolo {symbol} não encontrado no MT5. Verifique o nome do símbolo.")
            self.symbols = valid_symbols
            if not self.symbols:
                raise RuntimeError("Nenhum símbolo válido encontrado para trading")
            
            Base.metadata.create_all(engine)
            migrate_database()
            
            for symbol in self.symbols:
                self.data_managers[symbol] = DataManager(symbol, self.timeframes[self.timeframe_preference], self.config["TRADING_CONFIG"]["LOOKBACK"])
                self.trade_monitors[symbol] = TradeMonitor(symbol, self.config)
                self.dqn_agents[symbol] = DQN_Agent(state_size=10, action_size=3, symbol=symbol, config=self.config)
                self.dqn_agents[symbol].load()
                model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"model_{symbol}.h5")
                scaler_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", f"scaler_{symbol}.pkl")
                try:
                    if os.path.exists(model_path) and os.path.exists(scaler_path):
                        self.models[symbol] = load_model(model_path)
                        self.scalers[symbol] = joblib.load(scaler_path)
                        logger.info(f"Modelo e scaler carregados para {symbol}")
                    else:
                        logger.warning(f"Modelo ou scaler não encontrado para {symbol}, iniciando treinamento inicial")
                        df = get_historical_data(symbol, self.timeframes[self.timeframe_preference], self.config["TRADING_CONFIG"]["LOOKBACK"] + 300)
                        if df is not None and not df.empty:
                            df = calculate_indicators(df)
                            X, y_signal, y_sl, y_tp, y_hedge, y_trailing, scaler = prepare_data(df, symbol, self.config["TRADING_CONFIG"]["LOOKBACK"])
                            if X is not None and len(X) > 0:
                                model, accuracy = train_lstm_models(X, y_signal, y_sl, y_tp, y_hedge, y_trailing, self.config)
                                if model is not None:
                                    model.save(model_path)
                                    joblib.dump(scaler, scaler_path)
                                    self.models[symbol] = model
                                    self.scalers[symbol] = scaler
                                    logger.info(f"Modelo inicial treinado e salvo para {symbol}, acurácia: {accuracy:.2f}")
                                else:
                                    raise RuntimeError(f"Falha ao treinar modelo inicial para {symbol}")
                            else:
                                raise RuntimeError(f"Falha ao preparar dados para treinamento inicial de {symbol}")
                        else:
                            raise RuntimeError(f"Falha ao obter dados históricos para {symbol}")
                except Exception as e:
                    logger.error(f"Erro ao carregar modelo ou scaler para {symbol}: {e}\n{traceback.format_exc()}")
                    send_email_alert(f"Erro na Inicialização para {symbol}", f"Falha ao carregar modelo ou scaler: {e}")
                    self.models[symbol] = None
                    self.scalers[symbol] = MinMaxScaler()
                    logger.warning(f"Continuando sem modelo para {symbol}, trading desativado até retrreinamento")

    def run(self):
        manager = Manager()
        shared_dict = manager.dict()
        last_generations = {symbol: 0 for symbol in self.symbols}
        trading_window = False
        with ProcessPoolExecutor(max_workers=2) as process_executor:
            with ThreadPoolExecutor(max_workers=len(self.symbols)) as thread_executor:
                while True:
                    try:
                        account_info = mt5.account_info()
                        if account_info is None:
                            logger.error("Não foi possível obter informações da conta")
                            send_email_alert("Erro na Conta", "Não foi possível obter informações da conta")
                            time.sleep(60)
                            continue
                        current_balance = account_info.balance
                        logger.info(f"Saldo: {account_info.balance}, Margem Livre: {account_info.margin_free}, Equidade: {account_info.equity}")
                        if account_info.margin_free < 10:
                            logger.error("Margem livre insuficiente para trading")
                            send_email_alert("Margem Insuficiente", f"Margem livre: {account_info.margin_free}")
                            time.sleep(60)
                            continue
                        if not is_trading_window():
                            now = datetime.now(timezone.utc)
                            if now.weekday() >= 5:
                                logger.info("Fim de semana detectado. Bot em modo de espera.")
                            else:
                                logger.info("Fora do horário de negociação. Bot em modo de espera.")
                            time.sleep(3600)  # Espera 1 hora antes de verificar novamente
                            continue
                        
                        # Processar todos os símbolos simultaneamente
                        futures = []
                        for symbol in self.symbols:
                            future = thread_executor.submit(self.process_symbol, symbol, current_balance, process_executor)
                            futures.append(future)
                        
                        # Aguardar conclusão de todos os símbolos
                        timeout_seconds = 60 if CONFIG["DEBUG_MODE"] else 180  # 60s em debug, 3min em produção
                        for i, future in enumerate(futures):
                            symbol_name = self.symbols[i] if i < len(self.symbols) else "desconhecido"
                            try:
                                logger.debug(f"Aguardando conclusão do processamento de {symbol_name}...")
                                future.result(timeout=timeout_seconds)
                                logger.debug(f"Processamento de {symbol_name} concluído com sucesso")
                            except concurrent.futures.TimeoutError:
                                logger.error(f"Timeout no processamento do símbolo {symbol_name} ({timeout_seconds}s)")
                                logger.error(f"O processamento de {symbol_name} está demorando mais que o esperado")
                                # Cancelar o future se possível
                                future.cancel()
                            except Exception as e:
                                logger.error(f"Erro no processamento do símbolo {symbol_name}: {e}")
                                logger.error(f"Traceback: {traceback.format_exc()}")
                                # Verificar se é erro de conexão
                                if "connection" in str(e).lower() or "timeout" in str(e).lower() or "not connected" in str(e).lower():
                                    logger.warning(f"Problema de conexão detectado para {symbol_name}, tentando reconectar...")
                                    if not reconnect_mt5():
                                        logger.error(f"Falha na reconexão para {symbol_name}")
                                        send_email_alert("Falha de Conexão MT5", f"Não foi possível reconectar para processar {symbol_name}")
                        
                        # Aguardar antes da próxima iteração
                        time.sleep(10)  # Reduzido de 60 para 10 segundos
                        
                    except Exception as e:
                        logger.error(f"Erro no loop principal: {e}\n{traceback.format_exc()}")
                        send_email_alert("Erro no Bot de Trading", f"Erro no loop principal: {e}")
                        time.sleep(60)
    
    def process_symbol(self, symbol: str, current_balance: float, executor):
        """Processa um símbolo específico de forma independente"""
        import time
        start_time = time.time()
        try:
            logger.debug(f"Iniciando processamento do símbolo: {symbol} às {time.strftime('%H:%M:%S')}")
            
            # Verificar conexão MT5 antes de processar
            terminal_info = mt5.terminal_info()
            if not terminal_info:
                logger.error(f"MT5 não conectado ao processar {symbol}")
                if not reconnect_mt5():
                    logger.error(f"Falha na reconexão MT5 para {symbol}")
                    return
            
            # Verificar se o trading está habilitado
            if not terminal_info.trade_allowed:
                logger.error(f"Trading não permitido no terminal para {symbol}")
                return
            
            # Validações básicas
            if symbol not in self.trade_monitors:
                logger.error(f"TradeMonitor não inicializado para {symbol}")
                return
            if self.models[symbol] is None:
                logger.warning(f"Modelo não disponível para {symbol}, pulando trading")
                return
            if symbol not in self.data_managers:
                logger.error(f"DataManager não inicializado para {symbol}")
                return
            if not self.data_managers[symbol].update_data():
                logger.warning(f"Falha ao atualizar dados para {symbol}, pulando")
                return
            df = self.data_managers[symbol].get_latest_data()
            if df is None or df.empty:
                logger.warning(f"Dados recentes não disponíveis para {symbol}, pulando")
                return
            
            # Verificar se temos dados suficientes
            if len(df) < self.config["TRADING_CONFIG"]["LOOKBACK"]:
                logger.warning(f"Dados insuficientes para {symbol}: {len(df)} < {self.config['TRADING_CONFIG']['LOOKBACK']}")
                return
            
            # Verificar saldo da conta
            if current_balance <= 0:
                logger.error(f"Saldo inválido para processar {symbol}: {current_balance}")
                return
            
            # Verificar informações do símbolo
            symbol_info = mt5.symbol_info(symbol)
            if not symbol_info:
                logger.error(f"Não foi possível obter informações do símbolo {symbol}")
                return
            
            if not symbol_info.visible:
                logger.warning(f"Símbolo {symbol} não está visível no Market Watch")
                if not mt5.symbol_select(symbol, True):
                    logger.error(f"Falha ao selecionar símbolo {symbol}")
                    return
            win_rate_value, _ = self.trade_monitors[symbol].get_win_rate()
            dynamic_win_rate_limit = calculate_dynamic_win_rate_limit(symbol, self.config)
            if self.trade_monitors[symbol].should_retrain():
                logger.warning(f"Win rate {win_rate_value:.2f} abaixo do limite dinâmico {dynamic_win_rate_limit:.2f} ou estagnado para {symbol}, iniciando retrreinamento")
                send_email_alert(f"Win rate Baixo para {symbol}", f"Win rate {win_rate_value:.2f} abaixo do limite {dynamic_win_rate_limit:.2f}")
                X_new, y_signal_new, y_sl_new, y_tp_new, y_hedge_new, y_trailing_new = self.trade_monitors[symbol].get_training_data(self.config["TRADING_CONFIG"]["LOOKBACK"])
                if len(X_new) > 0:
                    executor.submit(
                        retrain_async,
                        X_new, y_signal_new, y_sl_new, y_tp_new, y_hedge_new, y_trailing_new,
                        self.trade_monitors[symbol], df, self.scalers[symbol], self.config["TRADING_CONFIG"]["LOOKBACK"], self.shared_dict, self.config
                    )
                    self.trade_monitors[symbol].trade_count = 0
                    return
            adx = df['adx'].iloc[-1]
            if adx < self.strategy_params[symbol]['adx_threshold']:
                logger.info(f"ADX ({adx:.2f}) abaixo de {self.strategy_params[symbol]['adx_threshold']} para {symbol}, sem trade")
            latest_data = df.tail(self.config["TRADING_CONFIG"]["LOOKBACK"])[['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi', 'realized_vol']]
            scaled_data = self.scalers[symbol].transform(latest_data)
            X_latest = np.array([scaled_data])
            # Converter para tf.Tensor para potencialmente reduzir o retracing
            X_latest_tf = tf.convert_to_tensor(X_latest, dtype=tf.float32)

            def predict_operation():
                if symbol not in self.concrete_predict_fns:
                    @tf.function(reduce_retracing=True)
                    def _predict(x):
                        return self.models[symbol](x, training=False) # Chamar o modelo diretamente
                    self.concrete_predict_fns[symbol] = _predict
                return self.concrete_predict_fns[symbol](X_latest_tf)
            
            try:
                logger.debug(f"Iniciando previsão do modelo para {symbol}...")
                pred_start = time.time()
                predictions, error = retry_operation(predict_operation)()
                pred_duration = time.time() - pred_start
                logger.debug(f"Previsão para {symbol} concluída em {pred_duration:.2f}s")
                if pred_duration > 10:
                    logger.warning(f"Previsão do modelo para {symbol} demorou {pred_duration:.2f}s - acima do normal")
                if error:
                    logger.error(f"Erro na previsão do modelo para {symbol}: {error}")
                    send_email_alert(f"Erro na Previsão para {symbol}", f"Erro na previsão do modelo: {error}")
                    return
            except Exception as pred_error:
                logger.error(f"Exceção na previsão para {symbol}: {pred_error}")
                return
            
            # O modelo retorna [signal, sl, tp, hedge, trailing]
            if isinstance(predictions, list) and len(predictions) == 5:
                signal_pred, sl_pred, tp_pred, hedge_pred, trailing_pred = predictions
            else:
                # Fallback para compatibilidade
                signal_pred = predictions[0] if isinstance(predictions, list) else predictions
                sl_pred = tp_pred = hedge_pred = trailing_pred = signal_pred
            
            # Converter predição de probabilidade para classe
            signal_class = np.argmax(signal_pred[0])  # 0=venda, 1=neutro, 2=compra
            signal_confidence = np.max(signal_pred[0])  # Confiança da predição
            
            # Converter classe para sinal numérico: 0->-1, 1->0, 2->1
            model_signal = signal_class - 1  # Agora: -1=venda, 0=neutro, 1=compra
            
            strategy_signals = calculate_strategy_signals(df, self.strategy_params[symbol])
            combined_signal = combine_signals(strategy_signals, {
                'rsi': 0.15, 'macd': 0.15, 'ma': 0.15, 'bb': 0.15, 'adx': 0.15, 'stoch_rsi': 0.25
            })
            
            # Só fazer trade se o modelo não for neutro e tiver confiança suficiente
            if signal_class == 1 or signal_confidence < 0.6:  # Neutro ou baixa confiança
                logger.info(f"Sinal neutro ou baixa confiança para {symbol}: classe={signal_class}, confiança={signal_confidence:.2f}")
                return
            
            final_signal = np.sign(model_signal * 0.7 + combined_signal * 0.3) # Dando mais peso ao modelo
            prediction = 1 if final_signal > 0 else -1
            hedge_prob = hedge_pred[0][0]
            
            atr = df['atr'].iloc[-1]
            pip_value = get_pip_value(symbol)
            sl_pips, tp_pips = calculate_dynamic_sl_tp(df, abs(final_signal), atr, pip_value, prediction, symbol, self.config)
            logger.info(f"Previsão para {symbol}: {'Compra' if prediction == 1 else 'Venda'}, SL: {sl_pips:.1f} pips, TP: {tp_pips:.1f} pips, Prob. Hedge: {hedge_prob:.2f}")
            
            try:
                positions = mt5.positions_get(symbol=symbol)
                num_positions = len(positions) if positions else 0
                if num_positions > 0:
                    for pos in positions:
                        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 10)
                        if rates is None or len(rates) < 10:
                            logger.warning(f"Não foi possível verificar tempo da posição para {symbol}")
                            continue
                        current_time = pd.to_datetime(rates[-1]['time'], unit='s')
                        position_time = pd.to_datetime(pos.time, unit='s')
                        rates_range = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M15, position_time, current_time)
                        if rates_range is None:
                            logger.warning(f"Não foi possível obter dados de tempo para posição de {symbol}")
                            continue
                        bars_held = len(rates_range)
                        if bars_held < 5:
                            logger.info(f"Posição para {symbol} ainda não atingiu o tempo mínimo de espera ({bars_held}/5 barras)")
                            continue
            except Exception as pos_error:
                logger.error(f"Erro ao verificar posições para {symbol}: {pos_error}")
                return
            
            current_price = df['close'].iloc[-1]
            sl = current_price - sl_pips * pip_value if prediction == 1 else current_price + sl_pips * pip_value
            tp = current_price + tp_pips * pip_value if prediction == 1 else current_price - tp_pips * pip_value
            avg_profit_loss = np.mean([trade['profit'] for trade in self.trade_monitors[symbol].data_buffer]) if self.trade_monitors[symbol].data_buffer else 0
            
            # --- Lógica de Risco Dinâmico ---
            win_rate_tuple = self.trade_monitors[symbol].get_win_rate()
            win_rate = win_rate_tuple[0]
            trade_count = win_rate_tuple[1]
            base_risk = self.config["TRADING_CONFIG"]["RISK_PER_TRADE"]
            adjusted_risk = base_risk

            if trade_count > 10:  # Só ajusta se tiver um número mínimo de trades
                if win_rate > 0.65:  # Aumenta o risco se a performance for boa
                    adjusted_risk = base_risk * 1.5
                    logger.info(f"[{symbol}] Win rate alto ({win_rate:.2f}). Aumentando risco para {adjusted_risk:.3f}")
                elif win_rate < 0.5:  # Diminui o risco se a performance for ruim
                    adjusted_risk = base_risk * 0.5
                    logger.info(f"[{symbol}] Win rate baixo ({win_rate:.2f}). Diminuindo risco para {adjusted_risk:.3f}")
            
            logger.info(f"[{symbol}] Risco ajustado: {adjusted_risk:.3f} (Base: {base_risk}, WinRate: {win_rate:.2f}, Trades: {trade_count})")

            volume = calculate_position_size(
                current_balance,
                adjusted_risk,  # Usa o risco ajustado
                atr,
                current_price,
                pip_value,
                win_rate,
                avg_profit_loss,
                self.trade_monitors[symbol].drawdown_recovery,
                symbol
            )
            
            action = "buy" if prediction == 1 else "sell"
            hedge_needed = should_hedge(df, hedge_prob, final_signal, self.strategy_params[symbol])
            
            logger.debug(f"Iniciando envio de ordem para {symbol}: {action} {volume:.2f} lotes")
            order_start = time.time()
            result, error = send_order(
                symbol,
                action,
                volume,
                current_price,
                sl,
                tp,
                self.trade_monitors[symbol],
                scaled_data[-1],
                final_signal,
                prediction,
                sl_pips,
                tp_pips,
                trailing_pred[0][0],
                self.config,
                hedge_needed,
                self.dqn_agents[symbol]
            )
            order_duration = time.time() - order_start
            logger.debug(f"Envio de ordem para {symbol} concluído em {order_duration:.2f}s")

            if error:
                logger.error(f"[{symbol}] Falha no envio da ordem após múltiplas tentativas: {error}")
                # A sessão já foi revertida (rollback) pelo decorador, então apenas continuamos
                # Adicionar delay maior para evitar spam de tentativas
                logger.info(f"[{symbol}] Aguardando 300 segundos antes da próxima tentativa devido ao erro")
                time.sleep(300)  # 5 minutos de delay após erro
            elif result:
                success, profit, sl_hit, tp_hit, trailing_stop_hit = result
                if order_duration > 15:
                    logger.warning(f"Envio de ordem para {symbol} demorou {order_duration:.2f}s - acima do normal")
                
                if success:
                    logger.info(f"Ordem enviada com sucesso: {action} {volume:.2f} lotes de {symbol}")
                else:
                    logger.error(f"Falha ao enviar ordem para {symbol} (retorno da função)")
                    # Delay menor para falhas de função
                    logger.info(f"[{symbol}] Aguardando 60 segundos antes da próxima tentativa")
                    time.sleep(60)
            else:
                logger.error(f"Falha ao enviar ordem para {symbol} (resultado nulo)")
                # Delay para resultado nulo
                logger.info(f"[{symbol}] Aguardando 180 segundos antes da próxima tentativa devido ao resultado nulo")
                time.sleep(180)  # 3 minutos de delay para resultado nulo
        except Exception as e:
            logger.error(f"Erro no processamento de {symbol}: {e}")
            logger.error(f"Traceback completo: {traceback.format_exc()}")
            
            # Log de informações de contexto para debug
            try:
                terminal_info = mt5.terminal_info()
                account_info = mt5.account_info()
                symbol_info = mt5.symbol_info(symbol)
                logger.error(f"Debug - Terminal conectado: {terminal_info is not None}")
                logger.error(f"Debug - Conta conectada: {account_info is not None}")
                logger.error(f"Debug - Símbolo válido: {symbol_info is not None}")
                if terminal_info:
                    logger.error(f"Debug - Trading permitido: {terminal_info.trade_allowed}")
                if account_info:
                    logger.error(f"Debug - Saldo: {account_info.balance}, Margem livre: {account_info.margin_free}")
                if symbol_info:
                    logger.error(f"Debug - Símbolo visível: {symbol_info.visible}, Spread: {symbol_info.spread}")
            except Exception as debug_e:
                logger.error(f"Erro ao obter informações de debug: {debug_e}")
            
            # Tentar reconectar se for erro de conexão
            if "connection" in str(e).lower() or "timeout" in str(e).lower() or "not connected" in str(e).lower():
                logger.warning(f"Possível problema de conexão para {symbol}, tentando reconectar...")
                if not reconnect_mt5():
                     logger.error(f"Falha na reconexão MT5 para {symbol}")
                     send_email_alert("Falha de Conexão MT5", f"Não foi possível reconectar após erro no processamento de {symbol}")
        finally:
            end_time = time.time()
            duration = end_time - start_time
            logger.debug(f"Processamento de {symbol} finalizado em {duration:.2f} segundos às {time.strftime('%H:%M:%S')}")
            if duration > 45:  # Alertar se demorar mais que 45 segundos
                logger.warning(f"Processamento de {symbol} demorou {duration:.2f}s - acima do normal")

# Removido: função main duplicada - controle agora está centralizado no main.py