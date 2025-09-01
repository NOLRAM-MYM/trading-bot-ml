"""Cálculo de tamanho de posição e gerenciamento de capital."""

import logging
import MetaTrader5 as mt5
from typing import Optional, Dict, Any
from dataclasses import dataclass

from config.constants import DEFAULT_LOT_SIZE, MAX_RISK_PER_TRADE
from config.settings import TRADING_CONFIG

logger = logging.getLogger(__name__)

@dataclass
class PositionSizeResult:
    """Resultado do cálculo de tamanho de posição."""
    lot_size: float
    risk_amount: float
    risk_percentage: float
    stop_loss_pips: float
    pip_value: float
    max_lot_size: float
    recommended: bool
    reason: str = ""

class PositionSizeCalculator:
    """Calculadora de tamanho de posição baseada em risco."""
    
    def __init__(self, max_risk_percent: float = MAX_RISK_PER_TRADE,
                 default_lot_size: float = DEFAULT_LOT_SIZE):
        """
        Inicializa o calculador de posição.
        
        Args:
            max_risk_percent: Risco máximo por trade (em %)
            default_lot_size: Tamanho padrão do lote
        """
        self.max_risk_percent = max_risk_percent
        self.default_lot_size = default_lot_size
        logger.info(f"PositionSizeCalculator inicializado - Risco máximo: {max_risk_percent}%")
    
    def calculate_position_size(self, symbol: str, entry_price: float,
                              stop_loss: float = None, account_balance: Optional[float] = None,
                              risk_percent: Optional[float] = None, 
                              stop_loss_pips: Optional[float] = None) -> PositionSizeResult:
        """
        Calcula o tamanho da posição baseado no risco.
        
        Args:
            symbol: Símbolo do ativo
            entry_price: Preço de entrada
            stop_loss: Preço de stop loss (opcional se stop_loss_pips for fornecido)
            account_balance: Saldo da conta (None para obter automaticamente)
            risk_percent: Percentual de risco (None para usar padrão)
            stop_loss_pips: Distância do stop loss em pips (alternativa ao stop_loss)
            
        Returns:
            PositionSizeResult com detalhes do cálculo
        """
        try:
            # Usa valores padrão se não especificados
            if account_balance is None:
                account_info = mt5.account_info()
                if account_info is None:
                    logger.error("Não foi possível obter informações da conta")
                    return self._create_default_result("Erro ao obter saldo da conta")
                account_balance = account_info.balance
            
            if risk_percent is None:
                risk_percent = self.max_risk_percent
            
            # Valida parâmetros
            if not self._validate_parameters(symbol, entry_price, stop_loss, account_balance, risk_percent):
                return self._create_default_result("Parâmetros inválidos")
            
            # Obtém informações do símbolo
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Informações do símbolo não encontradas: {symbol}")
                return self._create_default_result("Símbolo não encontrado")
            
            # Calcula valor do pip
            pip_value = self._calculate_pip_value(symbol, symbol_info)
            if pip_value <= 0:
                logger.error(f"Valor do pip inválido para {symbol}: {pip_value}")
                return self._create_default_result("Valor do pip inválido")
            
            # Calcula distância do stop loss em pips
            if stop_loss_pips is None:
                if stop_loss is None:
                    logger.error("Deve fornecer stop_loss ou stop_loss_pips")
                    return self._create_default_result("Stop loss não especificado")
                stop_loss_pips = abs(entry_price - stop_loss) / symbol_info.point
            else:
                # Se stop_loss_pips foi fornecido, calcula o preço do stop_loss
                if stop_loss is None:
                    stop_loss = entry_price - (stop_loss_pips * symbol_info.point)
            
            # Calcula valor em risco
            risk_amount = account_balance * (risk_percent / 100)
            
            # Calcula tamanho da posição
            if stop_loss_pips > 0:
                lot_size = risk_amount / (stop_loss_pips * pip_value)
            else:
                logger.warning("Stop loss muito próximo do preço de entrada")
                lot_size = self.default_lot_size
            
            # Ajusta para limites do símbolo
            lot_size = self._adjust_lot_size(lot_size, symbol_info)
            
            # Calcula risco real com o tamanho ajustado
            actual_risk = lot_size * stop_loss_pips * pip_value
            actual_risk_percent = (actual_risk / account_balance) * 100
            
            # Verifica se é recomendado
            recommended = self._is_position_recommended(
                lot_size, actual_risk_percent, stop_loss_pips, symbol_info
            )
            
            reason = self._get_recommendation_reason(
                lot_size, actual_risk_percent, stop_loss_pips, symbol_info
            )
            
            return PositionSizeResult(
                lot_size=lot_size,
                risk_amount=actual_risk,
                risk_percentage=actual_risk_percent,
                stop_loss_pips=stop_loss_pips,
                pip_value=pip_value,
                max_lot_size=symbol_info.volume_max,
                recommended=recommended,
                reason=reason
            )
            
        except Exception as e:
            logger.error(f"Erro no cálculo de posição: {e}")
            return self._create_default_result(f"Erro no cálculo: {str(e)}")
    
    def calculate_kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float,
                                account_balance: float) -> float:
        """
        Calcula o tamanho da posição usando o critério de Kelly.
        
        Args:
            win_rate: Taxa de vitória (0-1)
            avg_win: Ganho médio por trade vencedor
            avg_loss: Perda média por trade perdedor
            account_balance: Saldo da conta
            
        Returns:
            Percentual recomendado para apostar
        """
        try:
            if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
                logger.warning("Parâmetros inválidos para Kelly Criterion")
                return self.max_risk_percent / 100
            
            # Fórmula de Kelly: f = (bp - q) / b
            # onde: b = avg_win/avg_loss, p = win_rate, q = 1-win_rate
            b = avg_win / abs(avg_loss)
            p = win_rate
            q = 1 - win_rate
            
            kelly_fraction = (b * p - q) / b
            
            # Limita o resultado para evitar over-leverage
            kelly_fraction = max(0, min(kelly_fraction, self.max_risk_percent / 100))
            
            # Aplica fator de segurança (geralmente 25-50% do Kelly)
            safe_kelly = kelly_fraction * 0.25
            
            logger.info(f"Kelly Criterion: {kelly_fraction:.4f}, Safe Kelly: {safe_kelly:.4f}")
            
            return safe_kelly
            
        except Exception as e:
            logger.error(f"Erro no cálculo de Kelly: {e}")
            return self.max_risk_percent / 100
    
    def calculate_fixed_fractional(self, account_balance: float, 
                                 risk_percent: float = None) -> float:
        """
        Calcula tamanho de posição usando método de fração fixa.
        
        Args:
            account_balance: Saldo da conta
            risk_percent: Percentual de risco
            
        Returns:
            Valor em dinheiro para arriscar
        """
        if risk_percent is None:
            risk_percent = self.max_risk_percent
        
        return account_balance * (risk_percent / 100)
    
    def calculate_volatility_adjusted_size(self, symbol: str, base_lot_size: float,
                                         lookback_periods: int = 20) -> float:
        """
        Ajusta o tamanho da posição baseado na volatilidade.
        
        Args:
            symbol: Símbolo do ativo
            base_lot_size: Tamanho base da posição
            lookback_periods: Períodos para cálculo de volatilidade
            
        Returns:
            Tamanho ajustado da posição
        """
        try:
            # Obtém dados históricos
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, lookback_periods)
            if rates is None or len(rates) < lookback_periods:
                logger.warning(f"Dados insuficientes para cálculo de volatilidade: {symbol}")
                return base_lot_size
            
            # Calcula volatilidade (desvio padrão dos retornos)
            import numpy as np
            closes = [rate['close'] for rate in rates]
            returns = np.diff(np.log(closes))
            volatility = np.std(returns)
            
            # Volatilidade de referência (pode ser ajustada)
            reference_volatility = 0.01  # 1%
            
            # Ajusta tamanho baseado na volatilidade
            volatility_factor = reference_volatility / max(volatility, 0.001)
            adjusted_size = base_lot_size * volatility_factor
            
            # Limita o ajuste
            adjusted_size = max(adjusted_size, base_lot_size * 0.5)
            adjusted_size = min(adjusted_size, base_lot_size * 2.0)
            
            logger.info(f"Volatilidade {symbol}: {volatility:.4f}, Fator: {volatility_factor:.4f}")
            
            return adjusted_size
            
        except Exception as e:
            logger.error(f"Erro no ajuste por volatilidade: {e}")
            return base_lot_size
    
    def get_max_positions_allowed(self, account_balance: float, 
                                risk_per_position: float) -> int:
        """
        Calcula número máximo de posições simultâneas.
        
        Args:
            account_balance: Saldo da conta
            risk_per_position: Risco por posição (em valor)
            
        Returns:
            Número máximo de posições
        """
        try:
            # Risco total máximo (ex: 20% da conta)
            max_total_risk = account_balance * 0.20
            
            if risk_per_position <= 0:
                return 1
            
            max_positions = int(max_total_risk / risk_per_position)
            
            # Limita entre 1 e 10 posições
            max_positions = max(1, min(max_positions, 10))
            
            return max_positions
            
        except Exception as e:
            logger.error(f"Erro no cálculo de posições máximas: {e}")
            return 1
    
    def _calculate_pip_value(self, symbol: str, symbol_info: Any) -> float:
        """
        Calcula o valor do pip para o símbolo.
        
        Args:
            symbol: Símbolo do ativo
            symbol_info: Informações do símbolo
            
        Returns:
            Valor do pip por lote
        """
        try:
            # Para pares de forex
            if symbol_info.trade_contract_size == 100000:  # Forex padrão
                # Se a moeda da conta é a segunda moeda do par
                account_currency = mt5.account_info().currency
                
                if symbol.endswith(account_currency):
                    # Ex: EURUSD para conta USD
                    pip_value = symbol_info.point * symbol_info.trade_contract_size
                else:
                    # Precisa converter
                    # Para simplificar, usa valor aproximado
                    pip_value = 10.0  # USD por pip para lote padrão
            else:
                # Para outros instrumentos (índices, commodities, etc.)
                pip_value = symbol_info.point * symbol_info.trade_contract_size
            
            return pip_value
            
        except Exception as e:
            logger.error(f"Erro no cálculo do valor do pip: {e}")
            return 10.0  # Valor padrão
    
    def _adjust_lot_size(self, lot_size: float, symbol_info: Any) -> float:
        """
        Ajusta o tamanho do lote para os limites do símbolo.
        
        Args:
            lot_size: Tamanho calculado
            symbol_info: Informações do símbolo
            
        Returns:
            Tamanho ajustado
        """
        try:
            # Ajusta para o step do volume
            if symbol_info.volume_step > 0:
                lot_size = round(lot_size / symbol_info.volume_step) * symbol_info.volume_step
            
            # Aplica limites mínimo e máximo
            lot_size = max(lot_size, symbol_info.volume_min)
            lot_size = min(lot_size, symbol_info.volume_max)
            
            return lot_size
            
        except Exception as e:
            logger.error(f"Erro no ajuste do lote: {e}")
            return self.default_lot_size
    
    def _validate_parameters(self, symbol: str, entry_price: float, 
                           stop_loss: float, account_balance: float,
                           risk_percent: float) -> bool:
        """Valida parâmetros de entrada."""
        try:
            if not symbol or len(symbol) == 0:
                logger.error("Símbolo inválido")
                return False
            
            if entry_price <= 0:
                logger.error(f"Preço de entrada inválido: {entry_price}")
                return False
            
            if stop_loss <= 0:
                logger.error(f"Stop loss inválido: {stop_loss}")
                return False
            
            if entry_price == stop_loss:
                logger.error("Preço de entrada igual ao stop loss")
                return False
            
            if account_balance <= 0:
                logger.error(f"Saldo da conta inválido: {account_balance}")
                return False
            
            if risk_percent <= 0 or risk_percent > 100:
                logger.error(f"Percentual de risco inválido: {risk_percent}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Erro na validação: {e}")
            return False
    
    def _is_position_recommended(self, lot_size: float, risk_percent: float,
                               stop_loss_pips: float, symbol_info: Any) -> bool:
        """Verifica se a posição é recomendada."""
        try:
            # Verifica se o risco está dentro do limite
            if risk_percent > self.max_risk_percent:
                return False
            
            # Verifica se o lote não é muito pequeno
            if lot_size < symbol_info.volume_min:
                return False
            
            # Verifica se o stop loss não é muito apertado
            if stop_loss_pips < 10:  # Menos de 10 pips
                return False
            
            # Verifica se o stop loss não é muito largo
            if stop_loss_pips > 500:  # Mais de 500 pips
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Erro na verificação de recomendação: {e}")
            return False
    
    def _get_recommendation_reason(self, lot_size: float, risk_percent: float,
                                 stop_loss_pips: float, symbol_info: Any) -> str:
        """Retorna razão da recomendação."""
        try:
            reasons = []
            
            if risk_percent > self.max_risk_percent:
                reasons.append(f"Risco muito alto: {risk_percent:.2f}%")
            
            if lot_size < symbol_info.volume_min:
                reasons.append(f"Lote muito pequeno: {lot_size}")
            
            if stop_loss_pips < 10:
                reasons.append(f"Stop loss muito apertado: {stop_loss_pips:.1f} pips")
            
            if stop_loss_pips > 500:
                reasons.append(f"Stop loss muito largo: {stop_loss_pips:.1f} pips")
            
            if not reasons:
                return "Posição dentro dos parâmetros recomendados"
            
            return "; ".join(reasons)
            
        except Exception as e:
            logger.error(f"Erro ao gerar razão: {e}")
            return "Erro na análise"
    
    def _create_default_result(self, reason: str) -> PositionSizeResult:
        """Cria resultado padrão em caso de erro."""
        return PositionSizeResult(
            lot_size=self.default_lot_size,
            risk_amount=0.0,
            risk_percentage=0.0,
            stop_loss_pips=0.0,
            pip_value=0.0,
            max_lot_size=0.0,
            recommended=False,
            reason=reason
        )
    
    def get_position_summary(self, results: list) -> dict:
        """
        Gera resumo de múltiplos cálculos de posição.
        
        Args:
            results: Lista de PositionSizeResult
            
        Returns:
            Dict com resumo
        """
        try:
            if not results:
                return {}
            
            total_risk = sum(r.risk_amount for r in results)
            total_risk_percent = sum(r.risk_percentage for r in results)
            recommended_count = sum(1 for r in results if r.recommended)
            
            return {
                'total_positions': len(results),
                'recommended_positions': recommended_count,
                'total_risk_amount': total_risk,
                'total_risk_percentage': total_risk_percent,
                'avg_lot_size': sum(r.lot_size for r in results) / len(results),
                'avg_stop_loss_pips': sum(r.stop_loss_pips for r in results) / len(results),
                'recommendation_rate': (recommended_count / len(results)) * 100
            }
            
        except Exception as e:
            logger.error(f"Erro no resumo de posições: {e}")
            return {}


# Alias para compatibilidade
PositionSizer = PositionSizeCalculator