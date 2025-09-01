"""Funções para cálculo de indicadores técnicos."""

import pandas as pd
import numpy as np
import pandas_ta as ta
import logging
from typing import Optional, Tuple
from config.constants import (
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    ADX_PERIOD, ATR_PERIOD, STOCH_K_PERIOD, STOCH_D_PERIOD, STOCH_SLOWING
)

logger = logging.getLogger(__name__)

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula todos os indicadores técnicos necessários.
    
    Args:
        df: DataFrame com dados OHLCV
        
    Returns:
        DataFrame com indicadores adicionados
    """
    try:
        if df is None or df.empty:
            logger.error("DataFrame vazio ou None")
            return df
        
        df_copy = df.copy()
        
        # RSI
        df_copy['rsi'] = calculate_rsi(df_copy, period=RSI_PERIOD)
        
        # MACD
        macd_line, macd_signal, macd_histogram = calculate_macd(
            df_copy, fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL
        )
        df_copy['macd'] = macd_line
        df_copy['macd_signal'] = macd_signal
        df_copy['macd_histogram'] = macd_histogram
        
        # ADX
        adx_result = calculate_adx(df_copy, period=ADX_PERIOD)
        if isinstance(adx_result, dict):
            df_copy['adx'] = adx_result['adx']
            df_copy['di_plus'] = adx_result['di_plus']
            df_copy['di_minus'] = adx_result['di_minus']
        else:
            df_copy['adx'] = adx_result
        
        # ATR
        df_copy['atr'] = calculate_atr(df_copy, period=ATR_PERIOD)
        
        # Stochastic RSI
        stoch_k, stoch_d = calculate_stoch_rsi(
            df_copy, 
            k_period=STOCH_K_PERIOD,
            d_period=STOCH_D_PERIOD,
            rsi_period=RSI_PERIOD
        )
        df_copy['stoch_k'] = stoch_k
        df_copy['stoch_d'] = stoch_d
        df_copy['stoch_rsi_k'] = stoch_k  # Mantém compatibilidade
        df_copy['stoch_rsi_d'] = stoch_d  # Mantém compatibilidade
        df_copy['stoch_rsi'] = stoch_k  # Coluna principal para compatibilidade com ML
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(df_copy)
        df_copy['bb_upper'] = bb_upper
        df_copy['bb_middle'] = bb_middle
        df_copy['bb_lower'] = bb_lower
        
        # Moving Averages
        df_copy['sma_20'] = calculate_sma(df_copy, period=20)
        df_copy['sma_50'] = calculate_sma(df_copy, period=50)
        df_copy['ema_12'] = calculate_ema(df_copy, period=12)
        df_copy['ema_26'] = calculate_ema(df_copy, period=26)
        
        # Williams %R
        df_copy['williams_r'] = calculate_williams_r(df_copy, period=14)
        
        # Commodity Channel Index
        df_copy['cci'] = calculate_cci(df_copy, period=20)
        
        # Money Flow Index
        df_copy['mfi'] = calculate_mfi(df_copy, period=14)
        
        logger.info(f"Indicadores calculados para {len(df_copy)} barras")
        return df_copy
        
    except Exception as e:
        logger.error(f"Erro ao calcular indicadores: {e}")
        return df

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcula o RSI (Relative Strength Index)."""
    try:
        return ta.rsi(df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular RSI: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calcula o MACD (Moving Average Convergence Divergence)."""
    try:
        macd_data = ta.macd(df['close'], fast=fast, slow=slow, signal=signal)
        if macd_data is not None and not macd_data.empty and macd_data.shape[1] >= 3:
            return macd_data.iloc[:, 0], macd_data.iloc[:, 2], macd_data.iloc[:, 1]  # MACD, Histogram, Signal
        else:
            logger.warning("MACD data is empty or invalid")
            empty_series = pd.Series(index=df.index, dtype=float)
            return empty_series, empty_series, empty_series
    except Exception as e:
        logger.error(f"Erro ao calcular MACD: {e}")
        empty_series = pd.Series(index=df.index, dtype=float)
        return empty_series, empty_series, empty_series

def calculate_adx(df: pd.DataFrame, period: int = 14) -> dict:
    """Calcula o ADX (Average Directional Index) completo com DI+ e DI-.
    
    Args:
        df: DataFrame com colunas 'high', 'low', 'close'
        period: Período para cálculo do ADX (padrão: 14)
        
    Returns:
        Dicionário com chaves 'adx', 'di_plus', 'di_minus' contendo Series pandas
    """
    try:
        logger.debug(f"Calculando ADX com período {period}. DataFrame shape: {df.shape}")
        
        # Verificar se temos dados suficientes
        if len(df) < period + 1:
            logger.warning(f"Dados insuficientes para ADX. Necessário: {period + 1}, disponível: {len(df)}")
            empty_series = pd.Series(index=df.index, dtype=float)
            return {
                'adx': empty_series,
                'di_plus': empty_series,
                'di_minus': empty_series
            }
        
        # Calcular ADX usando pandas_ta
        adx_data = ta.adx(df['high'], df['low'], df['close'], length=period)
        logger.debug(f"ADX data retornado: tipo={type(adx_data)}, shape={getattr(adx_data, 'shape', 'N/A')}")
        
        # ta.adx retorna um DataFrame com colunas ADX_XX, DMP_XX, DMN_XX
        if isinstance(adx_data, pd.DataFrame) and not adx_data.empty:
            logger.debug(f"Colunas ADX disponíveis: {list(adx_data.columns)}")
            
            # Encontrar as colunas corretas (podem ter sufixos diferentes)
            adx_col = None
            dmp_col = None
            dmn_col = None
            
            for col in adx_data.columns:
                col_upper = col.upper()
                if 'ADX' in col_upper and adx_col is None:
                    adx_col = col
                elif 'DMP' in col_upper and dmp_col is None:
                    dmp_col = col
                elif 'DMN' in col_upper and dmn_col is None:
                    dmn_col = col
            
            if adx_col and dmp_col and dmn_col:
                # Garantir que os índices coincidam com o DataFrame original
                adx_series = adx_data[adx_col].reindex(df.index)
                di_plus_series = adx_data[dmp_col].reindex(df.index)
                di_minus_series = adx_data[dmn_col].reindex(df.index)
                
                result = {
                    'adx': adx_series,
                    'di_plus': di_plus_series,
                    'di_minus': di_minus_series
                }
                
                # Log de debug com valores válidos
                valid_adx = adx_series.dropna()
                if len(valid_adx) > 0:
                    logger.debug(f"ADX calculado com sucesso. Valores válidos: {len(valid_adx)}, último ADX: {valid_adx.iloc[-1]:.2f}")
                else:
                    logger.warning("ADX calculado mas sem valores válidos")
                
                return result
            else:
                logger.error(f"Colunas ADX não encontradas. Disponíveis: {list(adx_data.columns)}")
        
        logger.warning("ADX não pôde ser calculado, retornando séries vazias")
        empty_series = pd.Series(index=df.index, dtype=float)
        return {
            'adx': empty_series,
            'di_plus': empty_series,
            'di_minus': empty_series
        }
        
    except Exception as e:
        logger.error(f"Erro ao calcular ADX: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        empty_series = pd.Series(index=df.index, dtype=float)
        return {
            'adx': empty_series,
            'di_plus': empty_series,
            'di_minus': empty_series
        }

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcula o ATR (Average True Range)."""
    try:
        return ta.atr(df['high'], df['low'], df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular ATR: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_stoch_rsi(df: pd.DataFrame, k_period: int = 14, d_period: int = 3, rsi_period: int = 14) -> Tuple[pd.Series, pd.Series]:
    """Calcula o Stochastic RSI."""
    try:
        stoch_rsi = ta.stochrsi(df['close'], length=rsi_period, rsi_length=rsi_period, k=k_period, d=d_period)
        if stoch_rsi is not None and not stoch_rsi.empty and stoch_rsi.shape[1] >= 2:
            return stoch_rsi.iloc[:, 0], stoch_rsi.iloc[:, 1]  # %K, %D
        else:
            logger.warning("Stochastic RSI data is empty or invalid")
            empty_series = pd.Series(index=df.index, dtype=float)
            return empty_series, empty_series
    except Exception as e:
        logger.error(f"Erro ao calcular Stochastic RSI: {e}")
        empty_series = pd.Series(index=df.index, dtype=float)
        return empty_series, empty_series

def calculate_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calcula as Bollinger Bands."""
    try:
        bb = ta.bbands(df['close'], length=period, std=std_dev)
        if bb is not None and not bb.empty and bb.shape[1] >= 3:
            return bb.iloc[:, 0], bb.iloc[:, 1], bb.iloc[:, 2]  # Upper, Middle, Lower
        else:
            logger.warning("Bollinger Bands data is empty or invalid")
            empty_series = pd.Series(index=df.index, dtype=float)
            return empty_series, empty_series, empty_series
    except Exception as e:
        logger.error(f"Erro ao calcular Bollinger Bands: {e}")
        empty_series = pd.Series(index=df.index, dtype=float)
        return empty_series, empty_series, empty_series

def calculate_sma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Calcula a Simple Moving Average."""
    try:
        return ta.sma(df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular SMA: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_ema(df: pd.DataFrame, period: int = 9) -> pd.Series:
    """Calcula a Exponential Moving Average."""
    try:
        return ta.ema(df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular EMA: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_williams_r(df: pd.DataFrame, period: int = 9) -> pd.Series:
    """Calcula o Williams %R."""
    try:
        return ta.willr(df['high'], df['low'], df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular Williams %R: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_cci(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcula o Commodity Channel Index."""
    try:
        return ta.cci(df['high'], df['low'], df['close'], length=period)
    except Exception as e:
        logger.error(f"Erro ao calcular CCI: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcula o Money Flow Index.

    Args:
        df (pd.DataFrame): DataFrame com colunas 'high', 'low', 'close' e 'tick_volume' ou 'volume'.
        period (int): Período para cálculo do MFI (default: 14).

    Returns:
        pd.Series: Série com os valores do MFI para o índice do DataFrame.

    Notas:
        - O pandas-ta realiza operações em ponto flutuante; portanto, fornecemos a série de volume
          como float64 para evitar avisos/erros de dtype incompatível durante atribuições internas.
        - Caso o DataFrame não possua colunas de volume, um volume sintético constante é usado
          apenas para manter a função operável em cenários de teste/dry-run.
    """
    try:
        # Tenta usar tick_volume primeiro, depois volume como fallback
        if 'tick_volume' in df.columns:
            volume = df['tick_volume']
        elif 'volume' in df.columns:
            volume = df['volume']
        else:
            # Se não há coluna de volume, cria uma sintética
            logger.warning("Nenhuma coluna de volume encontrada, usando volume sintético")
            volume = pd.Series(1000, index=df.index)

        # Converte OHLC para float64 para evitar avisos de dtype em operações internas
        high = pd.to_numeric(df['high'], errors='coerce').astype('float64')
        low = pd.to_numeric(df['low'], errors='coerce').astype('float64')
        close = pd.to_numeric(df['close'], errors='coerce').astype('float64')

        # Garante dtype float compatível para volume
        if not pd.api.types.is_float_dtype(volume):
            volume = pd.to_numeric(volume, errors='coerce')
        volume = pd.Series(volume.values, index=df.index, dtype='float64')

        # Implementação própria do MFI para evitar FutureWarning do pandas-ta
        tp = (high + low + close) / 3.0  # Typical Price
        rmf = tp * volume  # Raw Money Flow

        prev_tp = tp.shift(1)
        pos_mf = np.where(tp > prev_tp, rmf, 0.0)
        neg_mf = np.where(tp < prev_tp, rmf, 0.0)

        pos_mf = pd.Series(pos_mf, index=df.index, dtype='float64')
        neg_mf = pd.Series(neg_mf, index=df.index, dtype='float64')

        pos_sum = pos_mf.rolling(window=period, min_periods=period).sum()
        neg_sum = neg_mf.rolling(window=period, min_periods=period).sum()

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = pos_sum / neg_sum
            mfi_vals = 100.0 - (100.0 / (1.0 + ratio))

        mfi_series = pd.Series(mfi_vals, index=df.index, dtype='float64')
        # Caso ambos os fluxos sejam zero, define MFI neutro 50
        both_zero = (pos_sum == 0.0) & (neg_sum == 0.0)
        mfi_series[both_zero] = 50.0

        return mfi_series
    except Exception as e:
        logger.error(f"Erro ao calcular MFI: {e}")
        return pd.Series(index=df.index, dtype=float)

def calculate_support_resistance(df: pd.DataFrame, window: int = 20) -> Tuple[pd.Series, pd.Series]:
    """Calcula níveis de suporte e resistência dinâmicos."""
    try:
        # Suporte: mínima móvel dos mínimos
        support = df['low'].rolling(window=window).min()
        
        # Resistência: máxima móvel dos máximos
        resistance = df['high'].rolling(window=window).max()
        
        return support, resistance
        
    except Exception as e:
        logger.error(f"Erro ao calcular suporte/resistência: {e}")
        empty_series = pd.Series(index=df.index, dtype=float)
        return empty_series, empty_series

def calculate_dynamic_levels(df: pd.DataFrame, atr_multiplier: float = 2.0) -> dict:
    """Calcula níveis dinâmicos baseados no ATR."""
    try:
        if df.empty or 'atr' not in df.columns:
            return {'support': None, 'resistance': None, 'pivot': None}
        
        current_close = df['close'].iloc[-1]
        current_atr = df['atr'].iloc[-1]
        
        if pd.isna(current_atr) or current_atr == 0:
            return {'support': None, 'resistance': None, 'pivot': None}
        
        # Calcula níveis dinâmicos
        pivot = current_close
        support = current_close - (current_atr * atr_multiplier)
        resistance = current_close + (current_atr * atr_multiplier)
        
        return {
            'support': support,
            'resistance': resistance,
            'pivot': pivot,
            'atr': current_atr
        }
        
    except Exception as e:
        logger.error(f"Erro ao calcular níveis dinâmicos: {e}")
        return {'support': None, 'resistance': None, 'pivot': None}

def calculate_trend_strength(df: pd.DataFrame) -> dict:
    """Calcula a força da tendência usando múltiplos indicadores."""
    try:
        if df.empty:
            return {'strength': 0, 'direction': 'neutral'}
        
        # Verifica se os indicadores existem
        required_indicators = ['adx', 'macd', 'rsi', 'sma_20', 'sma_50']
        if not all(indicator in df.columns for indicator in required_indicators):
            return {'strength': 0, 'direction': 'neutral'}
        
        latest = df.iloc[-1]
        
        # ADX para força da tendência
        adx_strength = min(latest['adx'] / 50.0, 1.0) if not pd.isna(latest['adx']) else 0
        
        # MACD para direção
        macd_bullish = latest['macd'] > latest['macd_signal'] if not pd.isna(latest['macd']) else False
        
        # RSI para momentum
        rsi_bullish = latest['rsi'] > 50 if not pd.isna(latest['rsi']) else False
        
        # Moving averages para tendência
        ma_bullish = latest['sma_20'] > latest['sma_50'] if not pd.isna(latest['sma_20']) else False
        
        # Calcula direção geral
        bullish_signals = sum([macd_bullish, rsi_bullish, ma_bullish])
        
        if bullish_signals >= 2:
            direction = 'bullish'
        elif bullish_signals <= 1:
            direction = 'bearish'
        else:
            direction = 'neutral'
        
        return {
            'strength': adx_strength,
            'direction': direction,
            'bullish_signals': bullish_signals,
            'total_signals': 3
        }
        
    except Exception as e:
        logger.error(f"Erro ao calcular força da tendência: {e}")
        return {'strength': 0, 'direction': 'neutral'}