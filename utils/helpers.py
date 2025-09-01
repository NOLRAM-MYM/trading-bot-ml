"""Funções auxiliares e utilitários gerais."""

import logging
import os
import json
import pickle
import hashlib
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union, Callable
from functools import wraps
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

def retry_on_failure(max_retries: int = 3, delay: float = 1.0, 
                    backoff_factor: float = 2.0, 
                    exceptions: tuple = (Exception,)) -> Callable:
    """
    Decorator para retry automático em caso de falha.
    
    Args:
        max_retries: Número máximo de tentativas
        delay: Delay inicial entre tentativas (segundos)
        backoff_factor: Fator de multiplicação do delay
        exceptions: Tupla de exceções para capturar
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        logger.error(f"Função {func.__name__} falhou após {max_retries} tentativas: {e}")
                        raise e
                    
                    logger.warning(f"Tentativa {attempt + 1} falhou para {func.__name__}: {e}. "
                                 f"Tentando novamente em {current_delay:.1f}s")
                    time.sleep(current_delay)
                    current_delay *= backoff_factor
            
            raise last_exception
        return wrapper
    return decorator

def timing_decorator(func: Callable) -> Callable:
    """
    Decorator para medir tempo de execução.
    
    Args:
        func: Função a ser decorada
        
    Returns:
        Função decorada
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        execution_time = end_time - start_time
        logger.debug(f"{func.__name__} executada em {execution_time:.4f} segundos")
        
        return result
    return wrapper

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Divisão segura que evita divisão por zero.
    
    Args:
        numerator: Numerador
        denominator: Denominador
        default: Valor padrão se denominador for zero
        
    Returns:
        Resultado da divisão ou valor padrão
    """
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ValueError):
        return default

def safe_float(value: Any, default: float = 0.0) -> float:
    """
    Converte valor para float de forma segura.
    
    Args:
        value: Valor a ser convertido
        default: Valor padrão se conversão falhar
        
    Returns:
        Valor convertido ou padrão
    """
    try:
        if value is None or value == '':
            return default
        return float(value)
    except (TypeError, ValueError):
        return default

def safe_int(value: Any, default: int = 0) -> int:
    """
    Converte valor para int de forma segura.
    
    Args:
        value: Valor a ser convertido
        default: Valor padrão se conversão falhar
        
    Returns:
        Valor convertido ou padrão
    """
    try:
        if value is None or value == '':
            return default
        return int(float(value))  # Converte via float para lidar com strings como "1.0"
    except (TypeError, ValueError):
        return default

def normalize_symbol(symbol: str) -> str:
    """
    Normaliza nome do símbolo.
    
    Args:
        symbol: Símbolo original
        
    Returns:
        Símbolo normalizado
    """
    if not symbol:
        return ""
    
    # Remove espaços e converte para maiúsculo
    normalized = symbol.strip().upper()
    
    # Remove sufixos comuns
    suffixes = ['.RAW', '_RAW', '.', '#']
    for suffix in suffixes:
        if normalized.endswith(suffix):
            normalized = normalized[:-len(suffix)]
    
    return normalized

def format_currency(value: float, currency: str = "USD", decimals: int = 2) -> str:
    """
    Formata valor monetário.
    
    Args:
        value: Valor a ser formatado
        currency: Moeda
        decimals: Número de casas decimais
        
    Returns:
        Valor formatado
    """
    try:
        if currency.upper() == "USD":
            return f"${value:,.{decimals}f}"
        elif currency.upper() == "EUR":
            return f"€{value:,.{decimals}f}"
        elif currency.upper() == "BRL":
            return f"R${value:,.{decimals}f}"
        else:
            return f"{value:,.{decimals}f} {currency}"
    except (TypeError, ValueError):
        return f"0.00 {currency}"

def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Formata valor como percentual.
    
    Args:
        value: Valor decimal (0.1 = 10%)
        decimals: Número de casas decimais
        
    Returns:
        Valor formatado como percentual
    """
    try:
        return f"{value * 100:.{decimals}f}%"
    except (TypeError, ValueError):
        return "0.00%"

def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """
    Calcula mudança percentual.
    
    Args:
        old_value: Valor antigo
        new_value: Valor novo
        
    Returns:
        Mudança percentual
    """
    if old_value == 0:
        return 0.0 if new_value == 0 else float('inf')
    
    return (new_value - old_value) / old_value

def round_to_tick_size(price: float, tick_size: float) -> float:
    """
    Arredonda preço para o tick size mais próximo.
    
    Args:
        price: Preço original
        tick_size: Tamanho do tick
        
    Returns:
        Preço arredondado
    """
    if tick_size <= 0:
        return price
    
    return round(price / tick_size) * tick_size

def calculate_lot_size(account_balance: float, risk_percent: float, 
                      stop_loss_pips: float, pip_value: float) -> float:
    """
    Calcula tamanho do lote baseado no risco.
    
    Args:
        account_balance: Saldo da conta
        risk_percent: Percentual de risco (0.02 = 2%)
        stop_loss_pips: Stop loss em pips
        pip_value: Valor do pip
        
    Returns:
        Tamanho do lote
    """
    if stop_loss_pips <= 0 or pip_value <= 0:
        return 0.0
    
    risk_amount = account_balance * risk_percent
    lot_size = risk_amount / (stop_loss_pips * pip_value)
    
    return max(0.01, round(lot_size, 2))  # Mínimo 0.01 lote

def validate_timeframe(timeframe: str) -> bool:
    """
    Valida se o timeframe é válido.
    
    Args:
        timeframe: Timeframe a ser validado
        
    Returns:
        True se válido
    """
    valid_timeframes = [
        'M1', 'M5', 'M15', 'M30', 'H1', 'H4', 'D1', 'W1', 'MN1'
    ]
    return timeframe in valid_timeframes

def timeframe_to_minutes(timeframe: str) -> int:
    """
    Converte timeframe para minutos.
    
    Args:
        timeframe: Timeframe (M1, M5, H1, etc.)
        
    Returns:
        Número de minutos
    """
    timeframe_map = {
        'M1': 1,
        'M5': 5,
        'M15': 15,
        'M30': 30,
        'H1': 60,
        'H4': 240,
        'D1': 1440,
        'W1': 10080,
        'MN1': 43200
    }
    return timeframe_map.get(timeframe, 60)

def is_market_open(symbol: str, current_time: Optional[datetime] = None) -> bool:
    """
    Verifica se o mercado está aberto para o símbolo.
    
    Args:
        symbol: Símbolo a verificar
        current_time: Horário atual (opcional)
        
    Returns:
        True se mercado estiver aberto
    """
    if current_time is None:
        current_time = datetime.now()
    
    # Simplificado - assume mercado Forex 24/5
    weekday = current_time.weekday()
    hour = current_time.hour
    
    # Segunda a sexta
    if 0 <= weekday <= 4:
        return True
    
    # Domingo após 17h (abertura do mercado)
    if weekday == 6 and hour >= 17:
        return True
    
    # Sexta antes das 17h (fechamento do mercado)
    if weekday == 4 and hour < 17:
        return True
    
    return False

def get_trading_session(current_time: Optional[datetime] = None) -> str:
    """
    Identifica a sessão de trading atual.
    
    Args:
        current_time: Horário atual (opcional)
        
    Returns:
        Nome da sessão (Sydney, Tokyo, London, New York)
    """
    if current_time is None:
        current_time = datetime.now()
    
    hour = current_time.hour
    
    # Horários aproximados (UTC)
    if 22 <= hour or hour < 6:
        return "Sydney"
    elif 0 <= hour < 9:
        return "Tokyo"
    elif 7 <= hour < 16:
        return "London"
    elif 13 <= hour < 22:
        return "New York"
    else:
        return "Overlap"

def save_to_json(data: Any, filepath: str, indent: int = 2) -> bool:
    """
    Salva dados em arquivo JSON.
    
    Args:
        data: Dados a serem salvos
        filepath: Caminho do arquivo
        indent: Indentação
        
    Returns:
        True se salvou com sucesso
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, default=str, ensure_ascii=False)
        
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar JSON {filepath}: {e}")
        return False

def load_from_json(filepath: str, default: Any = None) -> Any:
    """
    Carrega dados de arquivo JSON.
    
    Args:
        filepath: Caminho do arquivo
        default: Valor padrão se arquivo não existir
        
    Returns:
        Dados carregados ou valor padrão
    """
    try:
        if not os.path.exists(filepath):
            return default
        
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Erro ao carregar JSON {filepath}: {e}")
        return default

def save_to_pickle(data: Any, filepath: str) -> bool:
    """
    Salva dados em arquivo pickle.
    
    Args:
        data: Dados a serem salvos
        filepath: Caminho do arquivo
        
    Returns:
        True se salvou com sucesso
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        return True
    except Exception as e:
        logger.error(f"Erro ao salvar pickle {filepath}: {e}")
        return False

def load_from_pickle(filepath: str, default: Any = None) -> Any:
    """
    Carrega dados de arquivo pickle.
    
    Args:
        filepath: Caminho do arquivo
        default: Valor padrão se arquivo não existir
        
    Returns:
        Dados carregados ou valor padrão
    """
    try:
        if not os.path.exists(filepath):
            return default
        
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        logger.error(f"Erro ao carregar pickle {filepath}: {e}")
        return default

def calculate_hash(data: str) -> str:
    """
    Calcula hash MD5 de uma string.
    
    Args:
        data: String para calcular hash
        
    Returns:
        Hash MD5
    """
    return hashlib.md5(data.encode()).hexdigest()

def clean_dataframe(df: pd.DataFrame, 
                   remove_duplicates: bool = True,
                   fill_na_method: str = 'forward') -> pd.DataFrame:
    """
    Limpa DataFrame removendo duplicatas e tratando NaN.
    
    Args:
        df: DataFrame a ser limpo
        remove_duplicates: Se deve remover duplicatas
        fill_na_method: Método para preencher NaN ('forward', 'backward', 'drop')
        
    Returns:
        DataFrame limpo
    """
    try:
        df_clean = df.copy()
        
        # Remove duplicatas
        if remove_duplicates:
            df_clean = df_clean.drop_duplicates()
        
        # Trata valores NaN
        if fill_na_method == 'forward':
            df_clean = df_clean.fillna(method='ffill')
        elif fill_na_method == 'backward':
            df_clean = df_clean.fillna(method='bfill')
        elif fill_na_method == 'drop':
            df_clean = df_clean.dropna()
        
        return df_clean
    except Exception as e:
        logger.error(f"Erro ao limpar DataFrame: {e}")
        return df

def resample_data(df: pd.DataFrame, timeframe: str, 
                 price_columns: List[str] = ['open', 'high', 'low', 'close'],
                 volume_column: str = 'volume') -> pd.DataFrame:
    """
    Reamostra dados para timeframe diferente.
    
    Args:
        df: DataFrame com dados OHLCV
        timeframe: Novo timeframe (1T, 5T, 1H, 1D, etc.)
        price_columns: Colunas de preço
        volume_column: Coluna de volume
        
    Returns:
        DataFrame reamostrado
    """
    try:
        if df.empty:
            return df
        
        # Garante que o índice é datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Define agregação
        agg_dict = {}
        
        if 'open' in df.columns:
            agg_dict['open'] = 'first'
        if 'high' in df.columns:
            agg_dict['high'] = 'max'
        if 'low' in df.columns:
            agg_dict['low'] = 'min'
        if 'close' in df.columns:
            agg_dict['close'] = 'last'
        if volume_column in df.columns:
            agg_dict[volume_column] = 'sum'
        
        # Adiciona outras colunas numéricas
        for col in df.columns:
            if col not in agg_dict and pd.api.types.is_numeric_dtype(df[col]):
                agg_dict[col] = 'last'
        
        # Reamostra
        resampled = df.resample(timeframe).agg(agg_dict)
        
        # Remove linhas com NaN
        resampled = resampled.dropna()
        
        return resampled
    except Exception as e:
        logger.error(f"Erro ao reamostrar dados: {e}")
        return df

def validate_ohlc_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Valida dados OHLC.
    
    Args:
        df: DataFrame com dados OHLC
        
    Returns:
        Dicionário com resultado da validação
    """
    try:
        issues = []
        
        # Verifica colunas obrigatórias
        required_cols = ['open', 'high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            issues.append(f"Colunas faltando: {missing_cols}")
        
        if not missing_cols:
            # Verifica se high >= low
            invalid_hl = df[df['high'] < df['low']]
            if not invalid_hl.empty:
                issues.append(f"{len(invalid_hl)} linhas com high < low")
            
            # Verifica se open e close estão entre high e low
            invalid_open = df[(df['open'] > df['high']) | (df['open'] < df['low'])]
            if not invalid_open.empty:
                issues.append(f"{len(invalid_open)} linhas com open fora do range high-low")
            
            invalid_close = df[(df['close'] > df['high']) | (df['close'] < df['low'])]
            if not invalid_close.empty:
                issues.append(f"{len(invalid_close)} linhas com close fora do range high-low")
            
            # Verifica valores negativos
            negative_prices = df[(df[required_cols] <= 0).any(axis=1)]
            if not negative_prices.empty:
                issues.append(f"{len(negative_prices)} linhas com preços <= 0")
        
        # Verifica duplicatas no índice
        if df.index.duplicated().any():
            issues.append(f"{df.index.duplicated().sum()} índices duplicados")
        
        # Verifica valores NaN
        nan_count = df.isnull().sum().sum()
        if nan_count > 0:
            issues.append(f"{nan_count} valores NaN encontrados")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'total_rows': len(df),
            'date_range': {
                'start': df.index.min() if not df.empty else None,
                'end': df.index.max() if not df.empty else None
            }
        }
    except Exception as e:
        return {
            'valid': False,
            'issues': [f"Erro na validação: {e}"],
            'total_rows': 0,
            'date_range': {'start': None, 'end': None}
        }

def get_file_size(filepath: str) -> str:
    """
    Obtém tamanho do arquivo formatado.
    
    Args:
        filepath: Caminho do arquivo
        
    Returns:
        Tamanho formatado (ex: "1.5 MB")
    """
    try:
        if not os.path.exists(filepath):
            return "0 B"
        
        size = os.path.getsize(filepath)
        
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size < 1024.0:
                return f"{size:.1f} {unit}"
            size /= 1024.0
        
        return f"{size:.1f} PB"
    except Exception:
        return "Unknown"

def create_backup_filename(original_path: str, suffix: str = "backup") -> str:
    """
    Cria nome de arquivo de backup.
    
    Args:
        original_path: Caminho original
        suffix: Sufixo do backup
        
    Returns:
        Caminho do arquivo de backup
    """
    directory = os.path.dirname(original_path)
    filename = os.path.basename(original_path)
    name, ext = os.path.splitext(filename)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"{name}_{suffix}_{timestamp}{ext}"
    
    return os.path.join(directory, backup_filename)