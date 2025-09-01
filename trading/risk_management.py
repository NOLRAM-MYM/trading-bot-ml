"""Gerenciamento de risco e controle de drawdown."""

import logging
import MetaTrader5 as mt5
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np

from config.constants import (
    MAX_DRAWDOWN_PERCENT, DEFAULT_STOP_LOSS_PIPS, DEFAULT_TAKE_PROFIT_PIPS,
    MAX_RISK_PER_TRADE
)
from config.settings import TRADING_CONFIG

logger = logging.getLogger(__name__)

@dataclass
class RiskMetrics:
    """Métricas de risco da conta."""
    current_drawdown: float
    max_drawdown: float
    daily_pnl: float
    weekly_pnl: float
    monthly_pnl: float
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_consecutive_losses: int
    current_consecutive_losses: int
    risk_reward_ratio: float
    account_balance: float
    account_equity: float
    margin_level: float
    free_margin: float

@dataclass
class TradeRisk:
    """Análise de risco para um trade específico."""
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    risk_amount: float
    reward_amount: float
    risk_reward_ratio: float
    risk_percentage: float
    max_loss_pips: float
    approved: bool
    rejection_reason: str = ""

class RiskManager:
    """Gerenciador de risco para trading automatizado."""
    
    def __init__(self, max_drawdown: float = MAX_DRAWDOWN_PERCENT,
                 max_risk_per_trade: float = MAX_RISK_PER_TRADE,
                 max_daily_loss: float = 5.0):
        """
        Inicializa o gerenciador de risco.
        
        Args:
            max_drawdown: Drawdown máximo permitido (%)
            max_risk_per_trade: Risco máximo por trade (%)
            max_daily_loss: Perda máxima diária (%)
        """
        self.max_drawdown = max_drawdown
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_loss = max_daily_loss
        self.daily_start_balance = None
        self.peak_balance = None
        
        logger.info(f"RiskManager inicializado - Max DD: {max_drawdown}%, "
                   f"Max Risk/Trade: {max_risk_per_trade}%, Max Daily Loss: {max_daily_loss}%")
    
    def check_trading_allowed(self) -> Tuple[bool, str]:
        """
        Verifica se o trading está permitido baseado nas regras de risco.
        
        Returns:
            Tuple (permitido, razão)
        """
        try:
            # Obtém informações da conta
            account_info = mt5.account_info()
            if account_info is None:
                return False, "Não foi possível obter informações da conta"
            
            # Verifica drawdown
            drawdown_ok, dd_reason = self._check_drawdown(account_info)
            if not drawdown_ok:
                return False, dd_reason
            
            # Verifica perda diária
            daily_loss_ok, daily_reason = self._check_daily_loss(account_info)
            if not daily_loss_ok:
                return False, daily_reason
            
            # Verifica margem
            margin_ok, margin_reason = self._check_margin_level(account_info)
            if not margin_ok:
                return False, margin_reason
            
            # Verifica horário de trading
            time_ok, time_reason = self._check_trading_hours()
            if not time_ok:
                return False, time_reason
            
            return True, "Trading permitido"
            
        except Exception as e:
            logger.error(f"Erro na verificação de risco: {e}")
            return False, f"Erro na verificação: {str(e)}"
    
    def can_open_position(self, symbol: str, lot_size: float = None) -> bool:
        """
        Verifica se pode abrir uma nova posição para o símbolo especificado.
        
        Args:
            symbol: Símbolo do ativo
            lot_size: Tamanho da posição (opcional)
            
        Returns:
            True se pode abrir posição, False caso contrário
        """
        try:
            # Verifica se trading está permitido
            trading_allowed, reason = self.check_trading_allowed()
            if not trading_allowed:
                logger.info(f"Trading não permitido para {symbol}: {reason}")
                return False
            
            # Verifica se há posições abertas demais
            positions = mt5.positions_get(symbol=symbol)
            if positions is not None and len(positions) >= 3:  # Máximo 3 posições por símbolo
                logger.info(f"Muitas posições abertas para {symbol}: {len(positions)}")
                return False
            
            # Verifica margem livre suficiente
            account_info = mt5.account_info()
            if account_info and account_info.margin_free < 1000:  # Margem mínima
                logger.info(f"Margem livre insuficiente: {account_info.margin_free}")
                return False
            
            # Verifica se não está em parada de emergência
            if self.emergency_stop_trading():
                logger.info(f"Parada de emergência ativa para {symbol}")
                return False
            
            logger.debug(f"Pode abrir posição para {symbol}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao verificar se pode abrir posição para {symbol}: {e}")
            return False
    
    def calculate_position_size(self, symbol: str, account_balance: float, 
                              risk_percent: float, stop_loss_pips: float,
                              win_rate: float = 0.5, avg_profit_loss: float = 0.0,
                              drawdown_recovery: bool = False) -> float:
        """
        Calcula o tamanho da posição baseado no risco com ajustes dinâmicos.
        
        Args:
            symbol: Símbolo do ativo
            account_balance: Saldo da conta
            risk_percent: Percentual de risco (ex: 0.02 para 2%)
            stop_loss_pips: Distância do stop loss em pips
            win_rate: Taxa de vitória histórica
            avg_profit_loss: P&L médio histórico
            drawdown_recovery: Se está em recuperação de drawdown
            
        Returns:
            Tamanho da posição em lotes
        """
        try:
            # Obtém informações do símbolo
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Informações do símbolo não encontradas: {symbol}")
                return 0.01  # Retorna tamanho mínimo
            
            # Calcula valor do pip
            pip_value = self._calculate_pip_value(symbol, symbol_info, 1.0)
            if pip_value <= 0:
                logger.error(f"Valor do pip inválido para {symbol}: {pip_value}")
                return 0.01
            
            # Cálculo base do risco
            base_risk_amount = account_balance * risk_percent
            
            # Ajuste baseado na win rate
            win_rate_multiplier = 1.0
            if win_rate < 0.4:
                win_rate_multiplier = 0.5  # Reduz posição se win rate baixo
            elif win_rate > 0.6:
                win_rate_multiplier = 1.2  # Aumenta posição se win rate alto
            
            # Ajuste para recuperação de drawdown
            drawdown_multiplier = 0.7 if drawdown_recovery else 1.0
            
            # Ajuste baseado no histórico de P&L
            pnl_multiplier = 1.0
            if avg_profit_loss < 0:
                pnl_multiplier = 0.8  # Reduz se histórico negativo
            elif avg_profit_loss > 0:
                pnl_multiplier = 1.1  # Aumenta se histórico positivo
            
            # Aplicar todos os multiplicadores
            adjusted_risk_amount = base_risk_amount * win_rate_multiplier * drawdown_multiplier * pnl_multiplier
            
            # Calcula tamanho da posição
            if stop_loss_pips > 0:
                lot_size = adjusted_risk_amount / (stop_loss_pips * pip_value)
            else:
                logger.warning("Stop loss muito próximo do preço de entrada")
                lot_size = 0.01
            
            # Ajusta para limites do símbolo
            lot_size = max(symbol_info.volume_min, lot_size)
            lot_size = min(symbol_info.volume_max, lot_size)
            
            # Arredonda para o step do símbolo
            if symbol_info.volume_step > 0:
                lot_size = round(lot_size / symbol_info.volume_step) * symbol_info.volume_step
            
            logger.info(f"Posição calculada para {symbol}: {lot_size:.2f} lotes (win_rate: {win_rate:.2f}, drawdown_recovery: {drawdown_recovery})")
            return lot_size
            
        except Exception as e:
            logger.error(f"Erro no cálculo de posição: {e}")
            return 0.01  # Retorna tamanho mínimo em caso de erro
    
    def analyze_trade_risk(self, symbol: str, order_type: int, lot_size: float,
                          entry_price: float, stop_loss: Optional[float] = None,
                          take_profit: Optional[float] = None) -> TradeRisk:
        """
        Analisa o risco de um trade específico.
        
        Args:
            symbol: Símbolo do ativo
            order_type: Tipo da ordem (BUY/SELL)
            lot_size: Tamanho da posição
            entry_price: Preço de entrada
            stop_loss: Preço de stop loss
            take_profit: Preço de take profit
            
        Returns:
            TradeRisk com análise completa
        """
        try:
            # Obtém informações da conta e símbolo
            account_info = mt5.account_info()
            symbol_info = mt5.symbol_info(symbol)
            
            if account_info is None or symbol_info is None:
                return TradeRisk(
                    symbol=symbol, entry_price=entry_price, stop_loss=0,
                    take_profit=0, lot_size=lot_size, risk_amount=0,
                    reward_amount=0, risk_reward_ratio=0, risk_percentage=0,
                    max_loss_pips=0, approved=False,
                    rejection_reason="Informações da conta/símbolo indisponíveis"
                )
            
            # Define SL/TP padrão se não especificados
            if stop_loss is None:
                sl_pips = DEFAULT_STOP_LOSS_PIPS
                if order_type == mt5.ORDER_TYPE_BUY:
                    stop_loss = entry_price - (sl_pips * symbol_info.point)
                else:
                    stop_loss = entry_price + (sl_pips * symbol_info.point)
            
            if take_profit is None:
                tp_pips = DEFAULT_TAKE_PROFIT_PIPS
                if order_type == mt5.ORDER_TYPE_BUY:
                    take_profit = entry_price + (tp_pips * symbol_info.point)
                else:
                    take_profit = entry_price - (tp_pips * symbol_info.point)
            
            # Calcula valores de risco e recompensa
            pip_value = self._calculate_pip_value(symbol, symbol_info, lot_size)
            
            risk_pips = abs(entry_price - stop_loss) / symbol_info.point
            reward_pips = abs(take_profit - entry_price) / symbol_info.point
            
            risk_amount = risk_pips * pip_value
            reward_amount = reward_pips * pip_value
            
            risk_percentage = (risk_amount / account_info.balance) * 100
            risk_reward_ratio = reward_amount / max(risk_amount, 0.01)
            
            # Verifica aprovação do trade
            approved, rejection_reason = self._approve_trade(
                risk_percentage, risk_reward_ratio, risk_pips, account_info
            )
            
            return TradeRisk(
                symbol=symbol,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                lot_size=lot_size,
                risk_amount=risk_amount,
                reward_amount=reward_amount,
                risk_reward_ratio=risk_reward_ratio,
                risk_percentage=risk_percentage,
                max_loss_pips=risk_pips,
                approved=approved,
                rejection_reason=rejection_reason
            )
            
        except Exception as e:
            logger.error(f"Erro na análise de risco do trade: {e}")
            return TradeRisk(
                symbol=symbol, entry_price=entry_price, stop_loss=0,
                take_profit=0, lot_size=lot_size, risk_amount=0,
                reward_amount=0, risk_reward_ratio=0, risk_percentage=0,
                max_loss_pips=0, approved=False,
                rejection_reason=f"Erro na análise: {str(e)}"
            )
    
    def calculate_optimal_stop_loss(self, symbol: str, entry_price: float,
                                  order_type: int, atr_value: Optional[float] = None,
                                  volatility_multiplier: float = 2.0,
                                  signal_strength: float = 1.0) -> float:
        """
        Calcula stop loss ótimo baseado em volatilidade e força do sinal.
        
        Args:
            symbol: Símbolo do ativo
            entry_price: Preço de entrada
            order_type: Tipo da ordem
            atr_value: Valor do ATR (calculado se None)
            volatility_multiplier: Multiplicador da volatilidade
            signal_strength: Força do sinal (0.0 a 1.0)
            
        Returns:
            Preço de stop loss recomendado
        """
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Informações do símbolo não encontradas: {symbol}")
                return self._calculate_fixed_stop_loss(symbol, entry_price, order_type)
            
            # Calcula ATR se não fornecido
            if atr_value is None:
                atr_value = self._calculate_atr(symbol, 14)
            
            if atr_value <= 0:
                return self._calculate_fixed_stop_loss(symbol, entry_price, order_type)
            
            # Ajustar multiplicador baseado na força do sinal
            adjusted_multiplier = volatility_multiplier * (2.0 - abs(signal_strength))
            adjusted_multiplier = max(1.0, min(adjusted_multiplier, 3.0))  # Limitar entre 1.0 e 3.0
            
            # Calcula stop loss baseado no ATR
            stop_distance = atr_value * adjusted_multiplier
            
            if order_type == mt5.ORDER_TYPE_BUY:
                stop_loss = entry_price - stop_distance
            else:
                stop_loss = entry_price + stop_distance
            
            # Garante que o stop loss seja válido
            stop_loss = max(stop_loss, symbol_info.bid * 0.95)  # Não mais que 5% de distância
            
            logger.debug(f"Stop loss calculado para {symbol}: {stop_loss:.5f} (multiplier ajustado: {adjusted_multiplier:.2f})")
            return stop_loss
            
        except Exception as e:
            logger.error(f"Erro no cálculo de stop loss ótimo: {e}")
            return self._calculate_fixed_stop_loss(symbol, entry_price, order_type)
    
    def calculate_optimal_take_profit(self, symbol: str, entry_price: float,
                                    stop_loss: float, order_type: int,
                                    risk_reward_ratio: float = 2.0,
                                    signal_strength: float = 1.0,
                                    atr_value: Optional[float] = None) -> float:
        """
        Calcula take profit ótimo baseado na relação risco/recompensa e força do sinal.
        
        Args:
            symbol: Símbolo do ativo
            entry_price: Preço de entrada
            stop_loss: Preço de stop loss
            order_type: Tipo da ordem
            risk_reward_ratio: Relação risco/recompensa desejada
            signal_strength: Força do sinal (0.0 a 1.0)
            atr_value: Valor do ATR para ajuste adicional
            
        Returns:
            Preço de take profit recomendado
        """
        try:
            # Calcula distância do stop loss
            stop_distance = abs(entry_price - stop_loss)
            
            # Ajustar ratio baseado na força do sinal
            adjusted_ratio = risk_reward_ratio * abs(signal_strength)
            adjusted_ratio = max(1.5, min(adjusted_ratio, 4.0))  # Limitar entre 1.5 e 4.0
            
            # Calcula take profit baseado na relação R:R
            profit_distance = stop_distance * adjusted_ratio
            
            # Ajuste adicional baseado no ATR se disponível
            if atr_value is not None:
                min_profit = atr_value * 1.5  # Mínimo baseado na volatilidade
                profit_distance = max(profit_distance, min_profit)
            
            if order_type == mt5.ORDER_TYPE_BUY:
                take_profit = entry_price + profit_distance
            else:
                take_profit = entry_price - profit_distance
            
            logger.debug(f"Take profit calculado para {symbol}: {take_profit:.5f} (ratio ajustado: {adjusted_ratio:.2f})")
            return take_profit
            
        except Exception as e:
            logger.error(f"Erro no cálculo de take profit: {e}")
            # Fallback para TP fixo
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info:
                tp_pips = DEFAULT_TAKE_PROFIT_PIPS
                if order_type == mt5.ORDER_TYPE_BUY:
                    return entry_price + (tp_pips * symbol_info.point)
                else:
                    return entry_price - (tp_pips * symbol_info.point)
            return entry_price
    
    def get_risk_metrics(self, lookback_days: int = 30) -> RiskMetrics:
        """
        Calcula métricas de risco da conta.
        
        Args:
            lookback_days: Dias para análise histórica
            
        Returns:
            RiskMetrics com todas as métricas
        """
        try:
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Não foi possível obter informações da conta")
                return self._create_empty_metrics()
            
            # Obtém histórico de trades
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days)
            
            deals = mt5.history_deals_get(start_date, end_date)
            if deals is None:
                deals = []
            
            # Calcula métricas
            current_dd = self._calculate_current_drawdown(account_info)
            max_dd = self._calculate_max_drawdown(deals)
            daily_pnl = self._calculate_daily_pnl(deals)
            weekly_pnl = self._calculate_weekly_pnl(deals)
            monthly_pnl = self._calculate_monthly_pnl(deals)
            win_rate = self._calculate_win_rate(deals)
            profit_factor = self._calculate_profit_factor(deals)
            sharpe_ratio = self._calculate_sharpe_ratio(deals)
            max_consec_losses, current_consec_losses = self._calculate_consecutive_losses(deals)
            risk_reward = self._calculate_avg_risk_reward(deals)
            
            return RiskMetrics(
                current_drawdown=current_dd,
                max_drawdown=max_dd,
                daily_pnl=daily_pnl,
                weekly_pnl=weekly_pnl,
                monthly_pnl=monthly_pnl,
                win_rate=win_rate,
                profit_factor=profit_factor,
                sharpe_ratio=sharpe_ratio,
                max_consecutive_losses=max_consec_losses,
                current_consecutive_losses=current_consec_losses,
                risk_reward_ratio=risk_reward,
                account_balance=account_info.balance,
                account_equity=account_info.equity,
                margin_level=account_info.margin_level,
                free_margin=account_info.margin_free
            )
            
        except Exception as e:
            logger.error(f"Erro no cálculo de métricas de risco: {e}")
            return self._create_empty_metrics()
    
    def should_reduce_position_size(self, consecutive_losses: int = None) -> Tuple[bool, float]:
        """
        Determina se deve reduzir o tamanho da posição após perdas.
        
        Args:
            consecutive_losses: Número de perdas consecutivas
            
        Returns:
            Tuple (deve_reduzir, fator_reducao)
        """
        try:
            if consecutive_losses is None:
                metrics = self.get_risk_metrics()
                consecutive_losses = metrics.current_consecutive_losses
            
            # Reduz posição após 3 perdas consecutivas
            if consecutive_losses >= 3:
                reduction_factor = 0.5  # Reduz pela metade
                return True, reduction_factor
            
            # Reduz posição se drawdown alto
            account_info = mt5.account_info()
            if account_info:
                current_dd = self._calculate_current_drawdown(account_info)
                if current_dd > self.max_drawdown * 0.7:  # 70% do DD máximo
                    reduction_factor = 0.7
                    return True, reduction_factor
            
            return False, 1.0
            
        except Exception as e:
            logger.error(f"Erro na verificação de redução de posição: {e}")
            return False, 1.0
    
    def calculate_trailing_stop(self, current_price: float, entry_price: float, 
                               atr: float, pip_value: float, trade_direction: str,
                               trailing_factor: float = 2.0, trailing_prediction: float = None) -> float:
        """
        Calcula trailing stop dinâmico baseado no ATR e previsão de ML
        """
        try:
            if atr <= 0 or pip_value <= 0:
                logger.warning("ATR ou pip value inválido para trailing stop")
                return None
            
            # Fator base do trailing stop
            base_trailing_distance = atr * trailing_factor
            
            # Ajustar baseado na previsão de ML se disponível
            if trailing_prediction is not None:
                # Normalizar previsão entre 0.5 e 2.0
                ml_multiplier = 0.5 + (abs(trailing_prediction) * 1.5)
                ml_multiplier = max(0.5, min(ml_multiplier, 2.0))
                base_trailing_distance *= ml_multiplier
            
            # Calcular novo trailing stop
            if trade_direction.lower() == 'buy':
                trailing_stop = current_price - base_trailing_distance
            else:  # sell
                trailing_stop = current_price + base_trailing_distance
            
            # Garantir que o trailing stop não seja pior que a entrada
            if trade_direction.lower() == 'buy':
                trailing_stop = max(trailing_stop, entry_price * 0.99)  # Pelo menos 1% de proteção
            else:
                trailing_stop = min(trailing_stop, entry_price * 1.01)  # Pelo menos 1% de proteção
            
            logger.debug(f"Trailing stop calculado: {trailing_stop:.5f} (distância: {base_trailing_distance:.5f})")
            return round(trailing_stop, 5)
            
        except Exception as e:
            logger.error(f"Erro ao calcular trailing stop: {e}")
            return None
    
    def should_update_trailing_stop(self, current_price: float, entry_price: float,
                                   current_trailing: float, new_trailing: float,
                                   trade_direction: str, min_movement_pips: float = 10.0) -> bool:
        """
        Determina se o trailing stop deve ser atualizado
        """
        try:
            # Verificar movimento mínimo do preço
            price_movement_pips = abs(current_price - entry_price) * 10000  # Assumindo 4 casas decimais
            if price_movement_pips < min_movement_pips:
                return False
            
            # Verificar se o novo trailing é melhor
            if trade_direction.lower() == 'buy':
                return new_trailing > current_trailing
            else:  # sell
                return new_trailing < current_trailing
            
        except Exception as e:
            logger.error(f"Erro ao verificar atualização de trailing stop: {e}")
            return False
    
    def calculate_dynamic_sl_tp(self, df, signal_strength: float, atr: float, 
                               pip_value: float, prediction: int, symbol: str) -> tuple:
        """
        Calcula SL e TP dinâmicos baseados em múltiplos fatores
        """
        try:
            # Parâmetros base
            base_sl_multiplier = 2.0
            base_tp_multiplier = 2.5
            
            # Ajustar baseado na força do sinal
            sl_multiplier = base_sl_multiplier * (2.0 - abs(signal_strength))
            tp_multiplier = base_tp_multiplier * abs(signal_strength)
            
            # Limitar multiplicadores
            sl_multiplier = max(1.0, min(sl_multiplier, 3.0))
            tp_multiplier = max(1.5, min(tp_multiplier, 4.0))
            
            # Calcular em pips
            sl_pips = (atr / pip_value) * sl_multiplier
            tp_pips = (atr / pip_value) * tp_multiplier
            
            # Ajustes baseados na volatilidade recente
            if len(df) >= 20:
                recent_volatility = df['close'].pct_change().tail(20).std()
                if recent_volatility > 0.02:  # Alta volatilidade
                    sl_pips *= 1.2
                    tp_pips *= 1.1
                elif recent_volatility < 0.01:  # Baixa volatilidade
                    sl_pips *= 0.8
                    tp_pips *= 0.9
            
            # Limites mínimos e máximos
            sl_pips = max(10, min(sl_pips, 100))  # Entre 10 e 100 pips
            tp_pips = max(15, min(tp_pips, 200))  # Entre 15 e 200 pips
            
            logger.debug(f"SL/TP dinâmico para {symbol}: SL={sl_pips:.1f} pips, TP={tp_pips:.1f} pips")
            return sl_pips, tp_pips
            
        except Exception as e:
            logger.error(f"Erro ao calcular SL/TP dinâmico: {e}")
            return 20.0, 40.0  # Valores padrão seguros
    
    def emergency_stop_trading(self) -> bool:
        """
        Verifica se deve parar o trading por emergência.
        
        Returns:
            True se deve parar o trading
        """
        try:
            account_info = mt5.account_info()
            if account_info is None:
                return True
            
            # Para se drawdown muito alto
            current_dd = self._calculate_current_drawdown(account_info)
            if current_dd > self.max_drawdown:
                logger.critical(f"EMERGENCY STOP: Drawdown {current_dd:.2f}% > {self.max_drawdown}%")
                return True
            
            # Para se margem muito baixa
            if account_info.margin_level < 200:  # Menos de 200%
                logger.critical(f"EMERGENCY STOP: Margin level {account_info.margin_level:.2f}%")
                return True
            
            # Para se perda diária muito alta
            daily_loss_ok, _ = self._check_daily_loss(account_info)
            if not daily_loss_ok:
                logger.critical("EMERGENCY STOP: Daily loss limit exceeded")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Erro na verificação de parada de emergência: {e}")
            return True  # Para por segurança
    
    # Métodos privados auxiliares
    
    def _check_drawdown(self, account_info) -> Tuple[bool, str]:
        """Verifica drawdown atual."""
        try:
            current_dd = self._calculate_current_drawdown(account_info)
            
            if current_dd > self.max_drawdown:
                return False, f"Drawdown muito alto: {current_dd:.2f}% > {self.max_drawdown}%"
            
            return True, "Drawdown OK"
            
        except Exception as e:
            return False, f"Erro na verificação de drawdown: {e}"
    
    def _check_daily_loss(self, account_info) -> Tuple[bool, str]:
        """Verifica perda diária."""
        try:
            if self.daily_start_balance is None:
                self.daily_start_balance = account_info.balance
                return True, "Primeiro check do dia"
            
            daily_change = ((account_info.balance - self.daily_start_balance) / 
                           self.daily_start_balance) * 100
            
            if daily_change < -self.max_daily_loss:
                return False, f"Perda diária muito alta: {daily_change:.2f}% < -{self.max_daily_loss}%"
            
            return True, "Perda diária OK"
            
        except Exception as e:
            return False, f"Erro na verificação de perda diária: {e}"
    
    def _check_margin_level(self, account_info) -> Tuple[bool, str]:
        """Verifica nível de margem."""
        try:
            if account_info.margin_level < 300:  # Menos de 300%
                return False, f"Nível de margem baixo: {account_info.margin_level:.2f}%"
            
            return True, "Margem OK"
            
        except Exception as e:
            return False, f"Erro na verificação de margem: {e}"
    
    def _check_trading_hours(self) -> Tuple[bool, str]:
        """Verifica horário de trading."""
        try:
            now = datetime.now()
            
            # Evita trading em finais de semana
            if now.weekday() >= 5:  # Sábado ou domingo
                return False, "Final de semana - mercado fechado"
            
            # Evita trading em horários de baixa liquidez
            hour = now.hour
            if hour < 6 or hour > 22:  # Fora do horário principal
                return False, f"Horário de baixa liquidez: {hour}h"
            
            return True, "Horário OK"
            
        except Exception as e:
            return False, f"Erro na verificação de horário: {e}"
    
    def _approve_trade(self, risk_percentage: float, risk_reward_ratio: float,
                      risk_pips: float, account_info) -> Tuple[bool, str]:
        """Aprova ou rejeita um trade baseado nos critérios de risco."""
        try:
            reasons = []
            
            # Verifica risco por trade
            if risk_percentage > self.max_risk_per_trade:
                reasons.append(f"Risco muito alto: {risk_percentage:.2f}%")
            
            # Verifica relação risco/recompensa
            if risk_reward_ratio < 1.5:  # Mínimo 1.5:1
                reasons.append(f"R:R muito baixo: {risk_reward_ratio:.2f}")
            
            # Verifica se stop loss não é muito apertado
            if risk_pips < 10:
                reasons.append(f"Stop loss muito apertado: {risk_pips:.1f} pips")
            
            # Verifica se stop loss não é muito largo
            if risk_pips > 200:
                reasons.append(f"Stop loss muito largo: {risk_pips:.1f} pips")
            
            if reasons:
                return False, "; ".join(reasons)
            
            return True, "Trade aprovado"
            
        except Exception as e:
            return False, f"Erro na aprovação: {e}"
    
    def _calculate_current_drawdown(self, account_info) -> float:
        """Calcula drawdown atual."""
        try:
            if self.peak_balance is None:
                self.peak_balance = account_info.balance
            
            if account_info.balance > self.peak_balance:
                self.peak_balance = account_info.balance
            
            drawdown = ((self.peak_balance - account_info.balance) / self.peak_balance) * 100
            return max(0, drawdown)
            
        except Exception as e:
            logger.error(f"Erro no cálculo de drawdown: {e}")
            return 0.0
    
    def _calculate_pip_value(self, symbol: str, symbol_info, lot_size: float) -> float:
        """Calcula valor do pip."""
        try:
            if symbol_info.trade_contract_size == 100000:  # Forex
                pip_value = symbol_info.point * symbol_info.trade_contract_size * lot_size
            else:
                pip_value = symbol_info.point * symbol_info.trade_contract_size * lot_size
            
            return pip_value
            
        except Exception as e:
            logger.error(f"Erro no cálculo do valor do pip: {e}")
            return 10.0 * lot_size  # Valor padrão
    
    def _calculate_fixed_stop_loss(self, symbol: str, entry_price: float, order_type: int) -> float:
        """Calcula stop loss fixo."""
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return entry_price
            
            sl_pips = DEFAULT_STOP_LOSS_PIPS
            
            if order_type == mt5.ORDER_TYPE_BUY:
                return entry_price - (sl_pips * symbol_info.point)
            else:
                return entry_price + (sl_pips * symbol_info.point)
                
        except Exception as e:
            logger.error(f"Erro no cálculo de SL fixo: {e}")
            return entry_price
    
    def _calculate_atr(self, symbol: str, period: int = 14) -> float:
        """Calcula Average True Range."""
        try:
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, period + 1)
            if rates is None or len(rates) < period:
                return 0.0
            
            true_ranges = []
            for i in range(1, len(rates)):
                high_low = rates[i]['high'] - rates[i]['low']
                high_close = abs(rates[i]['high'] - rates[i-1]['close'])
                low_close = abs(rates[i]['low'] - rates[i-1]['close'])
                
                true_range = max(high_low, high_close, low_close)
                true_ranges.append(true_range)
            
            return np.mean(true_ranges) if true_ranges else 0.0
            
        except Exception as e:
            logger.error(f"Erro no cálculo do ATR: {e}")
            return 0.0
    
    def _calculate_max_drawdown(self, deals) -> float:
        """Calcula drawdown máximo histórico."""
        try:
            if not deals:
                return 0.0
            
            balance = 10000  # Balance inicial assumido
            peak = balance
            max_dd = 0.0
            
            for deal in deals:
                balance += deal.profit
                if balance > peak:
                    peak = balance
                
                current_dd = ((peak - balance) / peak) * 100
                max_dd = max(max_dd, current_dd)
            
            return max_dd
            
        except Exception as e:
            logger.error(f"Erro no cálculo de DD máximo: {e}")
            return 0.0
    
    def _calculate_daily_pnl(self, deals) -> float:
        """Calcula P&L diário."""
        try:
            today = datetime.now().date()
            daily_profit = sum(deal.profit for deal in deals 
                             if datetime.fromtimestamp(deal.time).date() == today)
            return daily_profit
            
        except Exception as e:
            logger.error(f"Erro no cálculo de P&L diário: {e}")
            return 0.0
    
    def _calculate_weekly_pnl(self, deals) -> float:
        """Calcula P&L semanal."""
        try:
            week_start = datetime.now().date() - timedelta(days=7)
            weekly_profit = sum(deal.profit for deal in deals 
                              if datetime.fromtimestamp(deal.time).date() >= week_start)
            return weekly_profit
            
        except Exception as e:
            logger.error(f"Erro no cálculo de P&L semanal: {e}")
            return 0.0
    
    def _calculate_monthly_pnl(self, deals) -> float:
        """Calcula P&L mensal."""
        try:
            month_start = datetime.now().date() - timedelta(days=30)
            monthly_profit = sum(deal.profit for deal in deals 
                               if datetime.fromtimestamp(deal.time).date() >= month_start)
            return monthly_profit
            
        except Exception as e:
            logger.error(f"Erro no cálculo de P&L mensal: {e}")
            return 0.0
    
    def _calculate_win_rate(self, deals) -> float:
        """Calcula taxa de vitória."""
        try:
            if not deals:
                return 0.0
            
            winning_trades = sum(1 for deal in deals if deal.profit > 0)
            return (winning_trades / len(deals)) * 100
            
        except Exception as e:
            logger.error(f"Erro no cálculo de win rate: {e}")
            return 0.0
    
    def _calculate_profit_factor(self, deals) -> float:
        """Calcula fator de lucro."""
        try:
            if not deals:
                return 0.0
            
            gross_profit = sum(deal.profit for deal in deals if deal.profit > 0)
            gross_loss = abs(sum(deal.profit for deal in deals if deal.profit < 0))
            
            return gross_profit / max(gross_loss, 0.01)
            
        except Exception as e:
            logger.error(f"Erro no cálculo de profit factor: {e}")
            return 0.0
    
    def _calculate_sharpe_ratio(self, deals) -> float:
        """Calcula índice de Sharpe."""
        try:
            if not deals or len(deals) < 2:
                return 0.0
            
            returns = [deal.profit for deal in deals]
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            
            return avg_return / max(std_return, 0.01)
            
        except Exception as e:
            logger.error(f"Erro no cálculo de Sharpe: {e}")
            return 0.0
    
    def _calculate_consecutive_losses(self, deals) -> Tuple[int, int]:
        """Calcula perdas consecutivas máximas e atuais."""
        try:
            if not deals:
                return 0, 0
            
            max_consecutive = 0
            current_consecutive = 0
            consecutive_count = 0
            
            # Ordena deals por tempo
            sorted_deals = sorted(deals, key=lambda x: x.time)
            
            for deal in sorted_deals:
                if deal.profit < 0:
                    consecutive_count += 1
                    max_consecutive = max(max_consecutive, consecutive_count)
                else:
                    consecutive_count = 0
            
            # Calcula perdas consecutivas atuais
            for deal in reversed(sorted_deals):
                if deal.profit < 0:
                    current_consecutive += 1
                else:
                    break
            
            return max_consecutive, current_consecutive
            
        except Exception as e:
            logger.error(f"Erro no cálculo de perdas consecutivas: {e}")
            return 0, 0
    
    def _calculate_avg_risk_reward(self, deals) -> float:
        """Calcula relação risco/recompensa média."""
        try:
            if not deals:
                return 0.0
            
            winning_trades = [deal.profit for deal in deals if deal.profit > 0]
            losing_trades = [abs(deal.profit) for deal in deals if deal.profit < 0]
            
            if not winning_trades or not losing_trades:
                return 0.0
            
            avg_win = np.mean(winning_trades)
            avg_loss = np.mean(losing_trades)
            
            return avg_win / max(avg_loss, 0.01)
            
        except Exception as e:
            logger.error(f"Erro no cálculo de R:R médio: {e}")
            return 0.0
    
    def _create_empty_metrics(self) -> RiskMetrics:
        """Cria métricas vazias em caso de erro."""
        return RiskMetrics(
            current_drawdown=0.0, max_drawdown=0.0, daily_pnl=0.0,
            weekly_pnl=0.0, monthly_pnl=0.0, win_rate=0.0,
            profit_factor=0.0, sharpe_ratio=0.0, max_consecutive_losses=0,
            current_consecutive_losses=0, risk_reward_ratio=0.0,
            account_balance=0.0, account_equity=0.0, margin_level=0.0,
            free_margin=0.0
        )
    
    def get_pip_value(self, symbol: str) -> float:
        """
        Calcula o valor do pip para um símbolo
        """
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Não foi possível obter informações do símbolo {symbol}")
                return 0.0001  # Valor padrão para pares de moedas
            
            # Para a maioria dos pares de moedas, o pip é a 4ª casa decimal
            if symbol_info.digits == 5:
                pip_value = 0.00001
            elif symbol_info.digits == 3:
                pip_value = 0.001
            elif symbol_info.digits == 2:
                pip_value = 0.01
            else:
                pip_value = 0.0001  # Padrão para 4 casas decimais
            
            # Ajustar para o tamanho do contrato
            contract_size = symbol_info.trade_contract_size
            if contract_size > 0:
                pip_value = pip_value * contract_size
            
            logger.debug(f"Valor do pip para {symbol}: {pip_value}")
            return pip_value
            
        except Exception as e:
            logger.error(f"Erro ao calcular valor do pip para {symbol}: {e}")
            return 0.0001  # Valor padrão seguro
    
    def calculate_position_size_advanced(self, symbol: str, balance: float, risk_percent: float,
                                        atr: float, current_price: float, win_rate: float = 0.5,
                                        avg_profit_loss: float = 0.0, drawdown_recovery: bool = False) -> float:
        """
        Calcula tamanho da posição usando método avançado do TradingBot.py
        """
        try:
            pip_value = self.get_pip_value(symbol)
            if pip_value <= 0:
                logger.error(f"Valor do pip inválido para {symbol}")
                return 0.01
            
            # Cálculo base do risco
            base_risk_amount = balance * risk_percent
            
            # Ajustes dinâmicos
            win_rate_multiplier = 1.0
            if win_rate < 0.4:
                win_rate_multiplier = 0.5
            elif win_rate > 0.6:
                win_rate_multiplier = 1.2
            
            drawdown_multiplier = 0.7 if drawdown_recovery else 1.0
            
            pnl_multiplier = 1.0
            if avg_profit_loss < 0:
                pnl_multiplier = 0.8
            elif avg_profit_loss > 0:
                pnl_multiplier = 1.1
            
            # Aplicar multiplicadores
            adjusted_risk_amount = base_risk_amount * win_rate_multiplier * drawdown_multiplier * pnl_multiplier
            
            # Usar ATR para calcular stop loss em pips
            atr_pips = atr / pip_value
            stop_loss_pips = atr_pips * 2.0  # 2x ATR como stop loss
            
            # Calcular tamanho da posição
            if stop_loss_pips > 0:
                position_size = adjusted_risk_amount / (stop_loss_pips * pip_value)
            else:
                position_size = 0.01
            
            # Ajustar para limites do símbolo
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info:
                min_lot = symbol_info.volume_min
                max_lot = symbol_info.volume_max
                lot_step = symbol_info.volume_step
                
                position_size = round(position_size / lot_step) * lot_step
                position_size = max(min_lot, min(position_size, max_lot))
            
            logger.info(f"Posição avançada calculada para {symbol}: {position_size:.2f} lotes")
            return position_size
            
        except Exception as e:
            logger.error(f"Erro no cálculo avançado de posição para {symbol}: {e}")
            return 0.01