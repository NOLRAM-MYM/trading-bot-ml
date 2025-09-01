import numpy as np
import pandas as pd
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class TechnicalIndicators:
    """
    Classe para cálculo de indicadores técnicos baseada no TradingBot.py
    """
    
    @staticmethod
    def calculate_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Calcula o RSI (Relative Strength Index)
        """
        try:
            if len(prices) < period + 1:
                return np.full(len(prices), 50.0)
            
            deltas = np.diff(prices)
            gains = np.where(deltas > 0, deltas, 0)
            losses = np.where(deltas < 0, -deltas, 0)
            
            avg_gains = np.zeros(len(prices))
            avg_losses = np.zeros(len(prices))
            
            # Primeira média
            avg_gains[period] = np.mean(gains[:period])
            avg_losses[period] = np.mean(losses[:period])
            
            # Médias subsequentes usando EMA
            for i in range(period + 1, len(prices)):
                avg_gains[i] = (avg_gains[i-1] * (period - 1) + gains[i-1]) / period
                avg_losses[i] = (avg_losses[i-1] * (period - 1) + losses[i-1]) / period
            
            # Calcular RSI
            rsi = np.zeros(len(prices))
            for i in range(period, len(prices)):
                if avg_losses[i] == 0:
                    rsi[i] = 100
                else:
                    rs = avg_gains[i] / avg_losses[i]
                    rsi[i] = 100 - (100 / (1 + rs))
            
            # Preencher valores iniciais
            rsi[:period] = 50.0
            
            return rsi
            
        except Exception as e:
            logger.error(f"Erro no cálculo do RSI: {e}")
            return np.full(len(prices), 50.0)
    
    @staticmethod
    def calculate_macd(prices: np.ndarray, fast_period: int = 12, 
                      slow_period: int = 26, signal_period: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula MACD (Moving Average Convergence Divergence)
        Retorna: (macd_line, signal_line, histogram)
        """
        try:
            if len(prices) < slow_period:
                zeros = np.zeros(len(prices))
                return zeros, zeros, zeros
            
            # Calcular EMAs
            ema_fast = TechnicalIndicators.calculate_ema(prices, fast_period)
            ema_slow = TechnicalIndicators.calculate_ema(prices, slow_period)
            
            # MACD line
            macd_line = ema_fast - ema_slow
            
            # Signal line (EMA do MACD)
            signal_line = TechnicalIndicators.calculate_ema(macd_line, signal_period)
            
            # Histogram
            histogram = macd_line - signal_line
            
            return macd_line, signal_line, histogram
            
        except Exception as e:
            logger.error(f"Erro no cálculo do MACD: {e}")
            zeros = np.zeros(len(prices))
            return zeros, zeros, zeros
    
    @staticmethod
    def calculate_ema(prices: np.ndarray, period: int) -> np.ndarray:
        """
        Calcula EMA (Exponential Moving Average)
        """
        try:
            if len(prices) == 0:
                return np.array([])
            
            ema = np.zeros(len(prices))
            multiplier = 2.0 / (period + 1)
            
            # Primeira EMA é a SMA
            if len(prices) >= period:
                ema[period-1] = np.mean(prices[:period])
                
                # Calcular EMA subsequentes
                for i in range(period, len(prices)):
                    ema[i] = (prices[i] * multiplier) + (ema[i-1] * (1 - multiplier))
            
            # Preencher valores iniciais
            for i in range(period-1):
                ema[i] = prices[i] if i < len(prices) else 0
            
            return ema
            
        except Exception as e:
            logger.error(f"Erro no cálculo da EMA: {e}")
            return np.zeros(len(prices))
    
    @staticmethod
    def calculate_sma(prices: np.ndarray, period: int) -> np.ndarray:
        """
        Calcula SMA (Simple Moving Average)
        """
        try:
            if len(prices) < period:
                return np.full(len(prices), np.mean(prices) if len(prices) > 0 else 0)
            
            sma = np.zeros(len(prices))
            
            for i in range(len(prices)):
                if i < period - 1:
                    sma[i] = np.mean(prices[:i+1])
                else:
                    sma[i] = np.mean(prices[i-period+1:i+1])
            
            return sma
            
        except Exception as e:
            logger.error(f"Erro no cálculo da SMA: {e}")
            return np.zeros(len(prices))
    
    @staticmethod
    def calculate_bollinger_bands(prices: np.ndarray, period: int = 20, 
                                 std_dev: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula Bandas de Bollinger
        Retorna: (upper_band, middle_band, lower_band)
        """
        try:
            if len(prices) < period:
                middle = np.full(len(prices), np.mean(prices) if len(prices) > 0 else 0)
                return middle, middle, middle
            
            # Média móvel (banda do meio)
            middle_band = TechnicalIndicators.calculate_sma(prices, period)
            
            # Desvio padrão móvel
            std_values = np.zeros(len(prices))
            for i in range(len(prices)):
                if i < period - 1:
                    std_values[i] = np.std(prices[:i+1])
                else:
                    std_values[i] = np.std(prices[i-period+1:i+1])
            
            # Bandas superior e inferior
            upper_band = middle_band + (std_values * std_dev)
            lower_band = middle_band - (std_values * std_dev)
            
            return upper_band, middle_band, lower_band
            
        except Exception as e:
            logger.error(f"Erro no cálculo das Bandas de Bollinger: {e}")
            middle = np.zeros(len(prices))
            return middle, middle, middle
    
    @staticmethod
    def calculate_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Calcula ATR (Average True Range)
        """
        try:
            if len(high) < 2 or len(low) < 2 or len(close) < 2:
                return np.zeros(len(close))
            
            # Calcular True Range
            tr = np.zeros(len(close))
            for i in range(len(close)):
                if i == 0:
                    tr[i] = high[i] - low[i]
                else:
                    tr[i] = max(high[i] - low[i], 
                              abs(high[i] - close[i-1]), 
                              abs(low[i] - close[i-1]))
        except Exception as e:
            logger.error(f"Erro no cálculo do ATR: {e}")
            return np.zeros(len(close))
    @staticmethod
    def calculate_stoch_rsi(prices: np.ndarray, rsi_period: int = 14, 
                           stoch_period: int = 14, k_period: int = 3, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula o Stochastic RSI
        
        Args:
            prices: Array de preços de fechamento
            rsi_period: Período para cálculo do RSI
            stoch_period: Período para cálculo do estocástico sobre o RSI
            k_period: Período de suavização do %K
            d_period: Período de suavização do %D
            
        Returns:
            Tuple com (%K, %D) do Stochastic RSI
        """
        try:
            if len(prices) < max(rsi_period, stoch_period) + 1:
                zeros = np.zeros(len(prices))
                return zeros, zeros
            
            # Calcular RSI primeiro
            rsi = TechnicalIndicators.calculate_rsi(prices, rsi_period)
            
            # Aplicar estocástico sobre o RSI
            stoch_k = np.zeros(len(prices))
            
            for i in range(len(prices)):
                if i < stoch_period - 1:
                    # Usar todos os valores disponíveis até agora
                    rsi_window = rsi[:i+1]
                else:
                    # Usar janela de período definido
                    rsi_window = rsi[i-stoch_period+1:i+1]
                
                if len(rsi_window) > 0:
                    rsi_min = np.min(rsi_window)
                    rsi_max = np.max(rsi_window)
                    
                    if rsi_max != rsi_min:
                        stoch_k[i] = ((rsi[i] - rsi_min) / (rsi_max - rsi_min)) * 100
                    else:
                        stoch_k[i] = 50.0
                else:
                    stoch_k[i] = 50.0
            
            # Suavizar %K se k_period > 1
            if k_period > 1:
                stoch_k = TechnicalIndicators.calculate_sma(stoch_k, k_period)
            
            # Calcular %D como SMA de %K
            stoch_d = TechnicalIndicators.calculate_sma(stoch_k, d_period)
            
            return stoch_k, stoch_d
            
        except Exception as e:
            logger.error(f"Erro no cálculo do Stochastic RSI: {e}")
            zeros = np.zeros(len(prices))
            return zeros, zeros
    
            # Calcular True Range
            tr = np.zeros(len(close))
            tr[0] = high[0] - low[0]
            
            for i in range(1, len(close)):
                tr1 = high[i] - low[i]
                tr2 = abs(high[i] - close[i-1])
                tr3 = abs(low[i] - close[i-1])
                tr[i] = max(tr1, tr2, tr3)
            
            # Calcular ATR usando EMA
            atr = TechnicalIndicators.calculate_ema(tr, period)
            
            return atr
            
        except Exception as e:
            logger.error(f"Erro no cálculo do ATR: {e}")
            return np.zeros(len(close))
    
    @staticmethod
    def calculate_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Calcula ADX (Average Directional Index)
        """
        try:
            if len(high) < period + 1:
                return np.zeros(len(close))
            
            # Calcular +DM e -DM
            plus_dm = np.zeros(len(close))
            minus_dm = np.zeros(len(close))
            
            for i in range(1, len(close)):
                high_diff = high[i] - high[i-1]
                low_diff = low[i-1] - low[i]
                
                if high_diff > low_diff and high_diff > 0:
                    plus_dm[i] = high_diff
                if low_diff > high_diff and low_diff > 0:
                    minus_dm[i] = low_diff
            
            # Calcular ATR
            atr = TechnicalIndicators.calculate_atr(high, low, close, period)
            
            # Suavizar +DM e -DM
            plus_dm_smooth = TechnicalIndicators.calculate_ema(plus_dm, period)
            minus_dm_smooth = TechnicalIndicators.calculate_ema(minus_dm, period)
            
            # Calcular +DI e -DI
            plus_di = np.zeros(len(close))
            minus_di = np.zeros(len(close))
            
            for i in range(len(close)):
                if atr[i] != 0:
                    plus_di[i] = (plus_dm_smooth[i] / atr[i]) * 100
                    minus_di[i] = (minus_dm_smooth[i] / atr[i]) * 100
            
            # Calcular DX
            dx = np.zeros(len(close))
            for i in range(len(close)):
                di_sum = plus_di[i] + minus_di[i]
                if di_sum != 0:
                    dx[i] = abs(plus_di[i] - minus_di[i]) / di_sum * 100
            
            # Calcular ADX
            adx = TechnicalIndicators.calculate_ema(dx, period)
            
            return adx
            
        except Exception as e:
            logger.error(f"Erro no cálculo do ADX: {e}")
            return np.zeros(len(close))
    
    @staticmethod
    def calculate_stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray, 
                           k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula Oscilador Estocástico
        Retorna: (%K, %D)
        """
        try:
            if len(high) < k_period:
                zeros = np.zeros(len(close))
                return zeros, zeros
            
            k_percent = np.zeros(len(close))
            
            for i in range(len(close)):
                if i < k_period - 1:
                    period_high = np.max(high[:i+1])
                    period_low = np.min(low[:i+1])
                else:
                    period_high = np.max(high[i-k_period+1:i+1])
                    period_low = np.min(low[i-k_period+1:i+1])
                
                if period_high != period_low:
                    k_percent[i] = ((close[i] - period_low) / (period_high - period_low)) * 100
                else:
                    k_percent[i] = 50
            
            # %D é a média móvel de %K
            d_percent = TechnicalIndicators.calculate_sma(k_percent, d_period)
            
            return k_percent, d_percent
            
        except Exception as e:
            logger.error(f"Erro no cálculo do Estocástico: {e}")
            zeros = np.zeros(len(close))
            return zeros, zeros
    
    @staticmethod
    def calculate_williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Calcula Williams %R
        """
        try:
            if len(high) < period:
                return np.full(len(close), -50.0)
            
            williams_r = np.zeros(len(close))
            
            for i in range(len(close)):
                if i < period - 1:
                    period_high = np.max(high[:i+1])
                    period_low = np.min(low[:i+1])
                else:
                    period_high = np.max(high[i-period+1:i+1])
                    period_low = np.min(low[i-period+1:i+1])
                
                if period_high != period_low:
                    williams_r[i] = ((period_high - close[i]) / (period_high - period_low)) * -100
                else:
                    williams_r[i] = -50
            
            return williams_r
            
        except Exception as e:
            logger.error(f"Erro no cálculo do Williams %R: {e}")
            return np.full(len(close), -50.0)
    
    @staticmethod
    def calculate_cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
        """
        Calcula CCI (Commodity Channel Index)
        """
        try:
            if len(high) < period:
                return np.zeros(len(close))
            
            # Calcular Typical Price
            typical_price = (high + low + close) / 3
            
            # Calcular SMA do Typical Price
            sma_tp = TechnicalIndicators.calculate_sma(typical_price, period)
            
            # Calcular Mean Deviation
            cci = np.zeros(len(close))
            
            for i in range(len(close)):
                if i < period - 1:
                    mean_dev = np.mean(np.abs(typical_price[:i+1] - sma_tp[i]))
                else:
                    mean_dev = np.mean(np.abs(typical_price[i-period+1:i+1] - sma_tp[i]))
                
                if mean_dev != 0:
                    cci[i] = (typical_price[i] - sma_tp[i]) / (0.015 * mean_dev)
            
            return cci
            
        except Exception as e:
            logger.error(f"Erro no cálculo do CCI: {e}")
            return np.zeros(len(close))