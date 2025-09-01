"""Cálculo de sinais de estratégias de trading."""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

from config.constants import SIGNAL_TYPES, DEFAULT_RSI_PERIOD, DEFAULT_MACD_PERIODS
from data.indicators import (
    calculate_rsi, calculate_macd, calculate_adx, calculate_atr,
    calculate_stoch_rsi, calculate_bollinger_bands,
    calculate_sma, calculate_ema, calculate_williams_r,
    calculate_cci, calculate_mfi, calculate_support_resistance
)

logger = logging.getLogger(__name__)

class SignalGenerator:
    """Gerador de sinais de trading baseado em indicadores técnicos."""
    
    def __init__(self):
        """
        Inicializa o gerador de sinais.
        """
        self.signal_weights = {
            'rsi': 0.15,
            'macd': 0.20,
            'adx': 0.10,
            'bollinger': 0.15,
            'stochastic': 0.10,
            'williams_r': 0.05,
            'cci': 0.05,
            'mfi': 0.05,
            'support_resistance': 0.15
        }
        
        logger.info("SignalGenerator inicializado")
    
    def calculate_rsi_signal(self, data: pd.DataFrame, period: int = DEFAULT_RSI_PERIOD,
                           oversold: float = 30, overbought: float = 70) -> Dict[str, Any]:
        """
        Calcula sinal baseado no RSI.
        
        Args:
            data: DataFrame com dados OHLCV
            period: Período do RSI
            oversold: Nível de sobrevenda
            overbought: Nível de sobrecompra
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            rsi = calculate_rsi(data, period)
            
            if rsi is None or len(rsi) == 0:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0, 'value': 0.0}
            
            current_rsi = rsi.iloc[-1]
            prev_rsi = rsi.iloc[-2] if len(rsi) > 1 else current_rsi
            
            # Lógica do sinal
            if current_rsi < oversold and prev_rsi >= current_rsi:
                # RSI em sobrevenda e caindo - possível reversão para cima
                signal = SIGNAL_TYPES['BUY']
                strength = min((oversold - current_rsi) / oversold, 1.0)
            elif current_rsi > overbought and prev_rsi <= current_rsi:
                # RSI em sobrecompra e subindo - possível reversão para baixo
                signal = SIGNAL_TYPES['SELL']
                strength = min((current_rsi - overbought) / (100 - overbought), 1.0)
            elif current_rsi < oversold and current_rsi > prev_rsi:
                # RSI saindo da sobrevenda
                signal = SIGNAL_TYPES['BUY']
                strength = 0.5
            elif current_rsi > overbought and current_rsi < prev_rsi:
                # RSI saindo da sobrecompra
                signal = SIGNAL_TYPES['SELL']
                strength = 0.5
            else:
                signal = SIGNAL_TYPES['HOLD']
                strength = 0.0
            
            return {
                'signal': signal,
                'strength': strength,
                'value': current_rsi,
                'oversold': oversold,
                'overbought': overbought
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal RSI: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0, 'value': 0.0}
    
    def calculate_macd_signal(self, data: pd.DataFrame, 
                            fast: int = DEFAULT_MACD_PERIODS[0],
                            slow: int = DEFAULT_MACD_PERIODS[1],
                            signal_period: int = DEFAULT_MACD_PERIODS[2]) -> Dict[str, Any]:
        """
        Calcula sinal baseado no MACD.
        
        Args:
            data: DataFrame com dados OHLCV
            fast: Período da EMA rápida
            slow: Período da EMA lenta
            signal_period: Período da linha de sinal
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            macd_result = calculate_macd(data, fast, slow, signal_period)
            
            # Verificar se o resultado é uma tupla válida
            if not isinstance(macd_result, tuple) or len(macd_result) != 3:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            macd_line, histogram, signal_line = macd_result
            
            if macd_line is None or len(macd_line) < 2 or signal_line is None or len(signal_line) < 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            current_macd = macd_line.iloc[-1]
            current_signal = signal_line.iloc[-1]
            current_histogram = histogram.iloc[-1]
            
            prev_macd = macd_line.iloc[-2]
            prev_signal = signal_line.iloc[-2]
            prev_histogram = histogram.iloc[-2]
            
            # Lógica do sinal
            signal = SIGNAL_TYPES['HOLD']
            strength = 0.0
            
            # Cruzamento da linha MACD com a linha de sinal
            if (current_macd > current_signal) & (prev_macd <= prev_signal):
                # Cruzamento bullish
                signal = SIGNAL_TYPES['BUY']
                strength = min(abs(current_macd - current_signal) / abs(current_macd), 1.0)
            elif (current_macd < current_signal) & (prev_macd >= prev_signal):
                # Cruzamento bearish
                signal = SIGNAL_TYPES['SELL']
                strength = min(abs(current_macd - current_signal) / abs(current_macd), 1.0)
            
            # Confirma com histograma
            if signal != SIGNAL_TYPES['HOLD']:
                if (signal == SIGNAL_TYPES['BUY']) & (current_histogram > prev_histogram):
                    strength *= 1.2  # Aumenta força se histograma confirma
                elif (signal == SIGNAL_TYPES['SELL']) & (current_histogram < prev_histogram):
                    strength *= 1.2
                else:
                    strength *= 0.8  # Reduz força se histograma não confirma
            
            strength = min(strength, 1.0)
            
            return {
                'signal': signal,
                'strength': strength,
                'macd': current_macd,
                'signal_line': current_signal,
                'histogram': current_histogram
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal MACD: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
    
    def calculate_bollinger_signal(self, data: pd.DataFrame, period: int = 20,
                                 std_dev: float = 2.0) -> Dict[str, Any]:
        """
        Calcula sinal baseado nas Bandas de Bollinger.
        
        Args:
            data: DataFrame com dados OHLCV
            period: Período da média móvel
            std_dev: Número de desvios padrão
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            bb_result = calculate_bollinger_bands(data, period, std_dev)
            
            # Verificar se o resultado é uma tupla válida
            if not isinstance(bb_result, tuple) or len(bb_result) != 3:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            upper_band_series, middle_band_series, lower_band_series = bb_result
            
            if upper_band_series is None or len(upper_band_series) < 2 or lower_band_series is None or len(lower_band_series) < 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            current_price = data['close'].iloc[-1]
            prev_price = data['close'].iloc[-2]
            
            upper_band = upper_band_series.iloc[-1]
            lower_band = lower_band_series.iloc[-1]
            middle_band = middle_band_series.iloc[-1]
            
            prev_upper = upper_band_series.iloc[-2]
            prev_lower = lower_band_series.iloc[-2]
            
            # Lógica do sinal
            signal = SIGNAL_TYPES['HOLD']
            strength = 0.0
            
            # Toque na banda inferior (possível compra)
            if (current_price <= lower_band) & (prev_price > prev_lower):
                signal = SIGNAL_TYPES['BUY']
                strength = min((lower_band - current_price) / (middle_band - lower_band), 1.0)
            
            # Toque na banda superior (possível venda)
            elif (current_price >= upper_band) & (prev_price < prev_upper):
                signal = SIGNAL_TYPES['SELL']
                strength = min((current_price - upper_band) / (upper_band - middle_band), 1.0)
            
            # Retorno à média
            elif (prev_price < prev_lower) & (current_price > lower_band):
                signal = SIGNAL_TYPES['BUY']
                strength = 0.6
            elif (prev_price > prev_upper) & (current_price < upper_band):
                signal = SIGNAL_TYPES['SELL']
                strength = 0.6
            
            return {
                'signal': signal,
                'strength': abs(strength),
                'price': current_price,
                'upper_band': upper_band,
                'lower_band': lower_band,
                'middle_band': middle_band,
                'bandwidth': (upper_band - lower_band) / middle_band
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal Bollinger: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
    
    def calculate_adx_signal(self, data: pd.DataFrame, period: int = 14,
                           trend_threshold: float = 25) -> Dict[str, Any]:
        """
        Calcula sinal baseado no ADX (força da tendência).
        
        Args:
            data: DataFrame com dados OHLCV
            period: Período do ADX
            trend_threshold: Limiar para considerar tendência forte
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            adx_data = calculate_adx(data, period)
            
            if adx_data is None or adx_data['adx'] is None or len(adx_data['adx']) < 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            current_adx = adx_data['adx'].iloc[-1]
            current_di_plus = adx_data['di_plus'].iloc[-1]
            current_di_minus = adx_data['di_minus'].iloc[-1]
            
            prev_di_plus = adx_data['di_plus'].iloc[-2]
            prev_di_minus = adx_data['di_minus'].iloc[-2]
            
            # Lógica do sinal
            signal = SIGNAL_TYPES['HOLD']
            strength = 0.0
            
            # Só gera sinais se ADX indicar tendência forte
            if current_adx > trend_threshold:
                # Cruzamento DI+ acima de DI-
                if (current_di_plus > current_di_minus) & (prev_di_plus <= prev_di_minus):
                    signal = SIGNAL_TYPES['BUY']
                    strength = min(current_adx / 50, 1.0)  # Normaliza ADX
                
                # Cruzamento DI- acima de DI+
                elif (current_di_minus > current_di_plus) & (prev_di_minus <= prev_di_plus):
                    signal = SIGNAL_TYPES['SELL']
                    strength = min(current_adx / 50, 1.0)
            
            return {
                'signal': signal,
                'strength': strength,
                'adx': current_adx,
                'di_plus': current_di_plus,
                'di_minus': current_di_minus,
                'trend_strength': 'strong' if current_adx > trend_threshold else 'weak'
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal ADX: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
    
    def calculate_stochastic_signal(self, data: pd.DataFrame, k_period: int = 14,
                                  d_period: int = 3, oversold: float = 20,
                                  overbought: float = 80) -> Dict[str, Any]:
        """
        Calcula sinal baseado no Stochastic RSI.
        
        Args:
            data: DataFrame com dados OHLCV
            k_period: Período do %K
            d_period: Período do %D
            oversold: Nível de sobrevenda
            overbought: Nível de sobrecompra
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            stoch_result = calculate_stoch_rsi(data, k_period, d_period)
            
            # Verificar se o resultado é uma tupla válida
            if not isinstance(stoch_result, tuple) or len(stoch_result) != 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            stoch_k, stoch_d = stoch_result
            
            if stoch_k is None or len(stoch_k) < 2 or stoch_d is None or len(stoch_d) < 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            current_k = stoch_k.iloc[-1] * 100
            current_d = stoch_d.iloc[-1] * 100
            
            prev_k = stoch_k.iloc[-2] * 100
            prev_d = stoch_d.iloc[-2] * 100
            
            # Lógica do sinal
            signal = SIGNAL_TYPES['HOLD']
            strength = 0.0
            
            # Cruzamento em área de sobrevenda
            if (current_k > current_d) & (prev_k <= prev_d) & (current_k < oversold):
                signal = SIGNAL_TYPES['BUY']
                strength = min((oversold - current_k) / oversold, 1.0)
            
            # Cruzamento em área de sobrecompra
            elif (current_k < current_d) & (prev_k >= prev_d) & (current_k > overbought):
                signal = SIGNAL_TYPES['SELL']
                strength = min((current_k - overbought) / (100 - overbought), 1.0)
            
            return {
                'signal': signal,
                'strength': strength,
                'stoch_k': current_k,
                'stoch_d': current_d,
                'oversold': oversold,
                'overbought': overbought
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal Stochastic: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
    
    def calculate_support_resistance_signal(self, data: pd.DataFrame,
                                          window: int = 20) -> Dict[str, Any]:
        """
        Calcula sinal baseado em suporte e resistência.
        
        Args:
            data: DataFrame com dados OHLCV
            window: Janela para cálculo de S/R
            
        Returns:
            Dicionário com sinal e informações
        """
        try:
            sr_result = calculate_support_resistance(data, window)
            
            # Verificar se o resultado é uma tupla válida
            if not isinstance(sr_result, tuple) or len(sr_result) != 2:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            support_levels, resistance_levels = sr_result
            
            if support_levels is None or resistance_levels is None or len(support_levels) == 0 or len(resistance_levels) == 0:
                return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            current_price = data['close'].iloc[-1]
            support = support_levels.iloc[-1]
            resistance = resistance_levels.iloc[-1]
            
            # Lógica do sinal
            signal = SIGNAL_TYPES['HOLD']
            strength = 0.0
            
            # Distância percentual do preço aos níveis
            if (not pd.isna(support)) & (support > 0):
                support_distance = (current_price - support) / support
                
                # Próximo ao suporte (possível compra)
                if 0 <= support_distance <= 0.02:  # Dentro de 2% do suporte
                    signal = SIGNAL_TYPES['BUY']
                    strength = 1.0 - (support_distance / 0.02)
            
            if (not pd.isna(resistance)) & (resistance > 0):
                resistance_distance = (resistance - current_price) / current_price
                
                # Próximo à resistência (possível venda)
                if 0 <= resistance_distance <= 0.02:  # Dentro de 2% da resistência
                    if signal == SIGNAL_TYPES['HOLD']:  # Só se não há sinal de suporte
                        signal = SIGNAL_TYPES['SELL']
                        strength = 1.0 - (resistance_distance / 0.02)
            
            return {
                'signal': signal,
                'strength': strength,
                'current_price': current_price,
                'support': support,
                'resistance': resistance,
                'support_distance': (current_price - support) / support if (not pd.isna(support)) & (support > 0) else None,
                'resistance_distance': (resistance - current_price) / current_price if (not pd.isna(resistance)) & (resistance > 0) else None
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal S/R: {e}")
            return {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
    
    def calculate_composite_signal(self, data: pd.DataFrame,
                                 custom_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Calcula sinal composto baseado em múltiplos indicadores.
        
        Args:
            data: DataFrame com dados OHLCV
            custom_weights: Pesos customizados para indicadores
            
        Returns:
            Dicionário com sinal composto e detalhes
        """
        try:
            weights = custom_weights if custom_weights else self.signal_weights
            
            # Calcula sinais individuais
            signals = {
                'rsi': self.calculate_rsi_signal(data),
                'macd': self.calculate_macd_signal(data),
                'adx': self.calculate_adx_signal(data),
                'bollinger': self.calculate_bollinger_signal(data),
                'stochastic': self.calculate_stochastic_signal(data),
                'support_resistance': self.calculate_support_resistance_signal(data)
            }
            
            # Adiciona sinais de outros indicadores se disponíveis
            try:
                williams_r = calculate_williams_r(data)
                if williams_r is not None and len(williams_r) > 0:
                    current_wr = williams_r.iloc[-1]
                    if current_wr < -80:
                        signals['williams_r'] = {'signal': SIGNAL_TYPES['BUY'], 'strength': 0.7}
                    elif current_wr > -20:
                        signals['williams_r'] = {'signal': SIGNAL_TYPES['SELL'], 'strength': 0.7}
                    else:
                        signals['williams_r'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
                else:
                    signals['williams_r'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            except:
                signals['williams_r'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            try:
                cci = calculate_cci(data)
                if cci is not None and len(cci) > 0:
                    current_cci = cci.iloc[-1]
                    if current_cci < -100:
                        signals['cci'] = {'signal': SIGNAL_TYPES['BUY'], 'strength': 0.6}
                    elif current_cci > 100:
                        signals['cci'] = {'signal': SIGNAL_TYPES['SELL'], 'strength': 0.6}
                    else:
                        signals['cci'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
                else:
                    signals['cci'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            except:
                signals['cci'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            try:
                mfi = calculate_mfi(data)
                if mfi is not None and len(mfi) > 0:
                    current_mfi = mfi.iloc[-1]
                    if current_mfi < 20:
                        signals['mfi'] = {'signal': SIGNAL_TYPES['BUY'], 'strength': 0.6}
                    elif current_mfi > 80:
                        signals['mfi'] = {'signal': SIGNAL_TYPES['SELL'], 'strength': 0.6}
                    else:
                        signals['mfi'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
                else:
                    signals['mfi'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            except:
                signals['mfi'] = {'signal': SIGNAL_TYPES['HOLD'], 'strength': 0.0}
            
            # Calcula sinal ponderado
            buy_score = 0.0
            sell_score = 0.0
            total_weight = 0.0
            
            for indicator, signal_data in signals.items():
                if indicator in weights:
                    weight = weights[indicator]
                    strength = signal_data.get('strength', 0.0)
                    signal_type = signal_data.get('signal', SIGNAL_TYPES['HOLD'])
                    
                    if signal_type == SIGNAL_TYPES['BUY']:
                        buy_score += weight * strength
                    elif signal_type == SIGNAL_TYPES['SELL']:
                        sell_score += weight * strength
                    
                    total_weight += weight
            
            # Normaliza scores
            if total_weight > 0:
                buy_score /= total_weight
                sell_score /= total_weight
            
            # Determina sinal final
            if buy_score > sell_score and buy_score > 0.2:
                final_signal = SIGNAL_TYPES['BUY']
                final_strength = buy_score
            elif sell_score > buy_score and sell_score > 0.2:
                final_signal = SIGNAL_TYPES['SELL']
                final_strength = sell_score
            else:
                final_signal = SIGNAL_TYPES['HOLD']
                final_strength = 0.0
            
            # Calcula confiança baseada na concordância dos indicadores
            buy_count = sum(1 for s in signals.values() if s.get('signal') == SIGNAL_TYPES['BUY'])
            sell_count = sum(1 for s in signals.values() if s.get('signal') == SIGNAL_TYPES['SELL'])
            total_signals = len(signals)
            
            if final_signal == SIGNAL_TYPES['BUY']:
                confidence = buy_count / total_signals
            elif final_signal == SIGNAL_TYPES['SELL']:
                confidence = sell_count / total_signals
            else:
                confidence = 0.0
            
            return {
                'signal': final_signal,
                'strength': final_strength,
                'confidence': confidence,
                'buy_score': buy_score,
                'sell_score': sell_score,
                'individual_signals': signals,
                'signal_counts': {
                    'buy': buy_count,
                    'sell': sell_count,
                    'hold': total_signals - buy_count - sell_count
                }
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo do sinal composto: {e}")
            return {
                'signal': SIGNAL_TYPES['HOLD'],
                'strength': 0.0,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def update_signal_weights(self, new_weights: Dict[str, float]) -> bool:
        """
        Atualiza os pesos dos sinais.
        
        Args:
            new_weights: Novos pesos para os indicadores
            
        Returns:
            True se atualizou com sucesso
        """
        try:
            # Valida se os pesos somam aproximadamente 1.0
            total_weight = sum(new_weights.values())
            if abs(total_weight - 1.0) > 0.1:
                logger.warning(f"Soma dos pesos não é 1.0: {total_weight}")
                # Normaliza os pesos
                new_weights = {k: v/total_weight for k, v in new_weights.items()}
            
            self.signal_weights.update(new_weights)
            logger.info(f"Pesos dos sinais atualizados: {self.signal_weights}")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao atualizar pesos dos sinais: {e}")
            return False
    
    def get_signal_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Obtém resumo completo dos sinais.
        
        Args:
            data: DataFrame com dados OHLCV
            
        Returns:
            Resumo dos sinais
        """
        try:
            composite = self.calculate_composite_signal(data)
            
            summary = {
                'timestamp': datetime.now(),
                'current_price': data['close'].iloc[-1],
                'composite_signal': composite,
                'recommendation': self._get_recommendation(composite),
                'risk_level': self._assess_risk_level(composite)
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro no resumo dos sinais: {e}")
            return {'error': str(e)}
    
    def _get_recommendation(self, composite_signal: Dict[str, Any]) -> str:
        """
        Gera recomendação baseada no sinal composto.
        
        Args:
            composite_signal: Sinal composto
            
        Returns:
            Recomendação textual
        """
        signal = composite_signal.get('signal', SIGNAL_TYPES['HOLD'])
        strength = composite_signal.get('strength', 0.0)
        confidence = composite_signal.get('confidence', 0.0)
        
        if signal == SIGNAL_TYPES['BUY']:
            if strength > 0.7 and confidence > 0.6:
                return "COMPRA FORTE - Alta confiança"
            elif strength > 0.5:
                return "COMPRA MODERADA"
            else:
                return "COMPRA FRACA - Aguardar confirmação"
        
        elif signal == SIGNAL_TYPES['SELL']:
            if strength > 0.7 and confidence > 0.6:
                return "VENDA FORTE - Alta confiança"
            elif strength > 0.5:
                return "VENDA MODERADA"
            else:
                return "VENDA FRACA - Aguardar confirmação"
        
        else:
            return "AGUARDAR - Sem sinal claro"
    
    def _assess_risk_level(self, composite_signal: Dict[str, Any]) -> str:
        """
        Avalia nível de risco baseado no sinal.
        
        Args:
            composite_signal: Sinal composto
            
        Returns:
            Nível de risco
        """
        confidence = composite_signal.get('confidence', 0.0)
        strength = composite_signal.get('strength', 0.0)
        
        # Calcula score de risco
        risk_score = 1.0 - (confidence * strength)
        
        if risk_score < 0.3:
            return "BAIXO"
        elif risk_score < 0.6:
            return "MÉDIO"
        else:
            return "ALTO"
    
    def generate_signal(self, data: pd.DataFrame, strategy_params: Dict[str, Any] = None) -> int:
        """
        Gera sinal de trading baseado nos indicadores técnicos.
        
        Args:
            data: DataFrame com dados OHLCV e indicadores
            strategy_params: Parâmetros da estratégia (opcional)
            
        Returns:
            Sinal de trading: 1 (BUY), -1 (SELL), 0 (HOLD)
        """
        try:
            # Usa o método calculate_composite_signal existente
            composite_signal = self.calculate_composite_signal(data)
            
            # Extrai o sinal do resultado
            signal_type = composite_signal.get('signal', SIGNAL_TYPES['HOLD'])
            strength = composite_signal.get('strength', 0.0)
            confidence = composite_signal.get('confidence', 0.0)
            
            # Define threshold mínimo baseado nos parâmetros da estratégia
            min_strength = 0.3
            min_confidence = 0.3
            
            if strategy_params:
                min_strength = strategy_params.get('min_signal_strength', 0.3)
                min_confidence = strategy_params.get('min_signal_confidence', 0.3)
            
            # Converte para formato esperado pelo bot
            if (signal_type == SIGNAL_TYPES['BUY'] and 
                strength >= min_strength and confidence >= min_confidence):
                return 1  # BUY
            elif (signal_type == SIGNAL_TYPES['SELL'] and 
                  strength >= min_strength and confidence >= min_confidence):
                return -1  # SELL
            else:
                return 0  # HOLD
                
        except Exception as e:
            logger.error(f"Erro ao gerar sinal: {e}")
            return 0  # HOLD em caso de erro