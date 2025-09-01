import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from .technical_indicators import TechnicalIndicators

logger = logging.getLogger(__name__)

class SignalAnalysis:
    """
    Classe para análise e combinação de sinais de trading baseada no TradingBot.py
    """
    
    def __init__(self):
        self.indicators = TechnicalIndicators()
    
    def calculate_strategy_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Calcula sinais de estratégia usando múltiplos indicadores
        Baseado na função calculate_strategy_signals do TradingBot.py
        """
        try:
            if len(data) < 50:  # Mínimo de dados necessários
                return {
                    'rsi_signal': 0.0,
                    'macd_signal': 0.0,
                    'ma_signal': 0.0,
                    'bb_signal': 0.0,
                    'adx_signal': 0.0,
                    'stoch_signal': 0.0
                }
            
            close_prices = data['close'].values
            high_prices = data['high'].values
            low_prices = data['low'].values
            
            signals = {}
            
            # Sinal RSI
            rsi = self.indicators.calculate_rsi(close_prices, 14)
            current_rsi = rsi[-1]
            
            if current_rsi < 30:
                signals['rsi_signal'] = 1.0  # Compra
            elif current_rsi > 70:
                signals['rsi_signal'] = -1.0  # Venda
            else:
                signals['rsi_signal'] = 0.0  # Neutro
            
            # Sinal MACD
            macd_line, signal_line, histogram = self.indicators.calculate_macd(close_prices)
            
            if len(histogram) >= 2:
                if histogram[-1] > 0 and histogram[-2] <= 0:
                    signals['macd_signal'] = 1.0  # Cruzamento para cima
                elif histogram[-1] < 0 and histogram[-2] >= 0:
                    signals['macd_signal'] = -1.0  # Cruzamento para baixo
                else:
                    signals['macd_signal'] = np.tanh(histogram[-1] * 10)  # Sinal proporcional
            else:
                signals['macd_signal'] = 0.0
            
            # Sinal Médias Móveis
            ema_fast = self.indicators.calculate_ema(close_prices, 12)
            ema_slow = self.indicators.calculate_ema(close_prices, 26)
            
            if len(ema_fast) >= 2 and len(ema_slow) >= 2:
                if ema_fast[-1] > ema_slow[-1] and ema_fast[-2] <= ema_slow[-2]:
                    signals['ma_signal'] = 1.0  # Cruzamento de alta
                elif ema_fast[-1] < ema_slow[-1] and ema_fast[-2] >= ema_slow[-2]:
                    signals['ma_signal'] = -1.0  # Cruzamento de baixa
                else:
                    # Sinal baseado na distância entre as médias
                    distance = (ema_fast[-1] - ema_slow[-1]) / ema_slow[-1]
                    signals['ma_signal'] = np.tanh(distance * 100)
            else:
                signals['ma_signal'] = 0.0
            
            # Sinal Bandas de Bollinger
            upper_bb, middle_bb, lower_bb = self.indicators.calculate_bollinger_bands(close_prices)
            
            if len(upper_bb) > 0:
                current_price = close_prices[-1]
                bb_position = (current_price - lower_bb[-1]) / (upper_bb[-1] - lower_bb[-1])
                
                if bb_position < 0.2:
                    signals['bb_signal'] = 1.0  # Próximo da banda inferior
                elif bb_position > 0.8:
                    signals['bb_signal'] = -1.0  # Próximo da banda superior
                else:
                    signals['bb_signal'] = (0.5 - bb_position) * 2  # Sinal proporcional
            else:
                signals['bb_signal'] = 0.0
            
            # Sinal ADX (força da tendência)
            adx = self.indicators.calculate_adx(high_prices, low_prices, close_prices)
            
            if len(adx) > 0:
                current_adx = adx[-1]
                if current_adx > 25:
                    # Tendência forte - usar direção das médias móveis
                    if len(ema_fast) > 0 and len(ema_slow) > 0:
                        if ema_fast[-1] > ema_slow[-1]:
                            signals['adx_signal'] = min(current_adx / 50, 1.0)
                        else:
                            signals['adx_signal'] = -min(current_adx / 50, 1.0)
                    else:
                        signals['adx_signal'] = 0.0
                else:
                    signals['adx_signal'] = 0.0  # Tendência fraca
            else:
                signals['adx_signal'] = 0.0
            
            # Sinal Estocástico
            k_percent, d_percent = self.indicators.calculate_stochastic(high_prices, low_prices, close_prices)
            
            if len(k_percent) >= 2 and len(d_percent) >= 2:
                if k_percent[-1] < 20 and k_percent[-1] > d_percent[-1] and k_percent[-2] <= d_percent[-2]:
                    signals['stoch_signal'] = 1.0  # Cruzamento em área de sobrevenda
                elif k_percent[-1] > 80 and k_percent[-1] < d_percent[-1] and k_percent[-2] >= d_percent[-2]:
                    signals['stoch_signal'] = -1.0  # Cruzamento em área de sobrecompra
                else:
                    # Sinal baseado na posição do estocástico
                    stoch_signal = (50 - k_percent[-1]) / 50
                    signals['stoch_signal'] = np.tanh(stoch_signal)
            else:
                signals['stoch_signal'] = 0.0
            
            return signals
            
        except Exception as e:
            logger.error(f"Erro no cálculo de sinais de estratégia: {e}")
            return {
                'rsi_signal': 0.0,
                'macd_signal': 0.0,
                'ma_signal': 0.0,
                'bb_signal': 0.0,
                'adx_signal': 0.0,
                'stoch_signal': 0.0
            }
    
    def combine_signals(self, signals: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
        """
        Combina múltiplos sinais com pesos
        Baseado na função combine_signals do TradingBot.py
        """
        try:
            if weights is None:
                # Pesos padrão baseados no TradingBot.py
                weights = {
                    'rsi_signal': 0.15,
                    'macd_signal': 0.25,
                    'ma_signal': 0.20,
                    'bb_signal': 0.15,
                    'adx_signal': 0.15,
                    'stoch_signal': 0.10
                }
            
            combined_signal = 0.0
            total_weight = 0.0
            
            for signal_name, signal_value in signals.items():
                if signal_name in weights:
                    weight = weights[signal_name]
                    combined_signal += signal_value * weight
                    total_weight += weight
            
            # Normalizar pelo peso total
            if total_weight > 0:
                combined_signal /= total_weight
            
            # Aplicar função de ativação para suavizar o sinal
            combined_signal = np.tanh(combined_signal * 2)
            
            logger.debug(f"Sinal combinado: {combined_signal:.4f}")
            return combined_signal
            
        except Exception as e:
            logger.error(f"Erro na combinação de sinais: {e}")
            return 0.0
    
    def calculate_signal_strength(self, signals: Dict[str, float]) -> float:
        """
        Calcula a força do sinal baseado na concordância entre indicadores
        """
        try:
            signal_values = list(signals.values())
            
            if not signal_values:
                return 0.0
            
            # Calcular concordância (quantos sinais apontam na mesma direção)
            positive_signals = sum(1 for s in signal_values if s > 0.1)
            negative_signals = sum(1 for s in signal_values if s < -0.1)
            neutral_signals = len(signal_values) - positive_signals - negative_signals
            
            # Força baseada na concordância
            max_agreement = max(positive_signals, negative_signals)
            total_signals = len(signal_values)
            
            if total_signals > 0:
                agreement_ratio = max_agreement / total_signals
                
                # Calcular intensidade média dos sinais concordantes
                if positive_signals > negative_signals:
                    avg_intensity = np.mean([abs(s) for s in signal_values if s > 0.1])
                elif negative_signals > positive_signals:
                    avg_intensity = np.mean([abs(s) for s in signal_values if s < -0.1])
                else:
                    avg_intensity = 0.0
                
                strength = agreement_ratio * avg_intensity
                return min(strength, 1.0)
            
            return 0.0
            
        except Exception as e:
            logger.error(f"Erro no cálculo da força do sinal: {e}")
            return 0.0
    
    def should_hedge(self, current_signal: float, signal_strength: float, 
                    volatility: float, hedge_probability: float = 0.3) -> bool:
        """
        Determina se deve fazer hedge baseado no TradingBot.py
        """
        try:
            # Condições para hedge baseadas no código original
            weak_signal = abs(current_signal) < 0.3
            low_strength = signal_strength < 0.4
            high_volatility = volatility > 0.02
            
            # Probabilidade de hedge
            hedge_score = 0.0
            
            if weak_signal:
                hedge_score += 0.3
            
            if low_strength:
                hedge_score += 0.3
            
            if high_volatility:
                hedge_score += 0.4
            
            # Adicionar componente aleatório
            random_factor = np.random.random()
            
            should_hedge_decision = (hedge_score > hedge_probability) and (random_factor < hedge_probability)
            
            logger.debug(f"Hedge decision - Score: {hedge_score:.3f}, Random: {random_factor:.3f}, Decision: {should_hedge_decision}")
            
            return should_hedge_decision
            
        except Exception as e:
            logger.error(f"Erro na decisão de hedge: {e}")
            return False
    
    def calculate_dynamic_win_rate_limit(self, base_limit: float = 0.6, 
                                       recent_performance: float = 0.5,
                                       market_volatility: float = 0.01) -> float:
        """
        Calcula limite dinâmico de taxa de vitória baseado no TradingBot.py
        """
        try:
            # Ajustar limite baseado na performance recente
            performance_adjustment = (recent_performance - 0.5) * 0.2
            
            # Ajustar baseado na volatilidade do mercado
            volatility_adjustment = min(market_volatility * 10, 0.1)
            
            # Calcular novo limite
            dynamic_limit = base_limit + performance_adjustment - volatility_adjustment
            
            # Manter dentro de limites razoáveis
            dynamic_limit = max(0.3, min(dynamic_limit, 0.8))
            
            logger.debug(f"Limite dinâmico de win rate: {dynamic_limit:.3f}")
            
            return dynamic_limit
            
        except Exception as e:
            logger.error(f"Erro no cálculo do limite dinâmico: {e}")
            return base_limit
    
    def analyze_market_condition(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Analisa condições do mercado (tendência, volatilidade, momentum)
        """
        try:
            if len(data) < 20:
                return {
                    'trend_strength': 0.0,
                    'volatility': 0.01,
                    'momentum': 0.0,
                    'market_phase': 0.0  # -1: baixa, 0: lateral, 1: alta
                }
            
            close_prices = data['close'].values
            high_prices = data['high'].values
            low_prices = data['low'].values
            
            # Calcular tendência usando ADX
            adx = self.indicators.calculate_adx(high_prices, low_prices, close_prices)
            trend_strength = adx[-1] / 100 if len(adx) > 0 else 0.0
            
            # Calcular volatilidade usando ATR
            atr = self.indicators.calculate_atr(high_prices, low_prices, close_prices)
            current_atr = atr[-1] if len(atr) > 0 else 0.0
            avg_price = np.mean(close_prices[-20:])
            volatility = current_atr / avg_price if avg_price > 0 else 0.01
            
            # Calcular momentum usando taxa de mudança
            if len(close_prices) >= 10:
                momentum = (close_prices[-1] - close_prices[-10]) / close_prices[-10]
            else:
                momentum = 0.0
            
            # Determinar fase do mercado
            ema_short = self.indicators.calculate_ema(close_prices, 10)
            ema_long = self.indicators.calculate_ema(close_prices, 30)
            
            if len(ema_short) > 0 and len(ema_long) > 0:
                if ema_short[-1] > ema_long[-1] * 1.01:
                    market_phase = 1.0  # Alta
                elif ema_short[-1] < ema_long[-1] * 0.99:
                    market_phase = -1.0  # Baixa
                else:
                    market_phase = 0.0  # Lateral
            else:
                market_phase = 0.0
            
            return {
                'trend_strength': min(trend_strength, 1.0),
                'volatility': volatility,
                'momentum': np.tanh(momentum * 10),
                'market_phase': market_phase
            }
            
        except Exception as e:
            logger.error(f"Erro na análise de condições do mercado: {e}")
            return {
                'trend_strength': 0.0,
                'volatility': 0.01,
                'momentum': 0.0,
                'market_phase': 0.0
            }