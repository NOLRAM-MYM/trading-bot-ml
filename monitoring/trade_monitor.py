"""Monitor de trades e performance em tempo real."""

import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
import json

import MetaTrader5 as mt5
import pandas as pd

from config.settings import EMAIL_CONFIG, TRADING_CONFIG
from config.constants import ORDER_TYPES, SIGNAL_TYPES
from database.operations import (
    save_trade_history, get_recent_trades, save_win_rate_history, get_winrate_history
)
from monitoring.alerts import AlertManager

logger = logging.getLogger(__name__)

@dataclass
class TradeMetrics:
    """Métricas de trading."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_profit: float = 0.0
    total_loss: float = 0.0
    net_profit: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    current_consecutive_wins: int = 0
    current_consecutive_losses: int = 0
    max_drawdown: float = 0.0
    current_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    last_updated: datetime = None

@dataclass
class PositionInfo:
    """Informações de posição."""
    ticket: int
    symbol: str
    type: str
    volume: float
    open_price: float
    current_price: float
    sl: float
    tp: float
    profit: float
    swap: float
    commission: float
    open_time: datetime
    duration: timedelta
    unrealized_pnl: float

class TradeMonitor:
    """Monitor de trades e performance."""
    
    def __init__(self, alert_manager: Optional[AlertManager] = None):
        """
        Inicializa o monitor de trades.
        
        Args:
            alert_manager: Gerenciador de alertas
        """
        self.alert_manager = alert_manager or AlertManager()
        self.is_monitoring = False
        self.monitor_thread = None
        self.metrics = TradeMetrics()
        self.positions = {}
        self.closed_trades = []
        
        # Configurações de monitoramento
        self.update_interval = 5  # segundos
        self.max_drawdown_alert = 0.10  # 10%
        self.consecutive_losses_alert = 5
        self.daily_loss_limit = 1000.0  # USD
        
        # Callbacks
        self.on_trade_opened: Optional[Callable] = None
        self.on_trade_closed: Optional[Callable] = None
        self.on_drawdown_alert: Optional[Callable] = None
        self.on_daily_limit_reached: Optional[Callable] = None
        
        logger.info("TradeMonitor inicializado")
    
    def start_monitoring(self) -> bool:
        """
        Inicia o monitoramento de trades.
        
        Returns:
            True se iniciou com sucesso
        """
        try:
            if self.is_monitoring:
                logger.warning("Monitoramento já está ativo")
                return True
            
            if not mt5.initialize():
                logger.error("Falha ao inicializar MT5 para monitoramento")
                return False
            
            self.is_monitoring = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            
            logger.info("Monitoramento de trades iniciado")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao iniciar monitoramento: {e}")
            return False
    
    def stop_monitoring(self) -> bool:
        """
        Para o monitoramento de trades.
        
        Returns:
            True se parou com sucesso
        """
        try:
            self.is_monitoring = False
            
            if self.monitor_thread and self.monitor_thread.is_alive():
                self.monitor_thread.join(timeout=10)
            
            logger.info("Monitoramento de trades parado")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao parar monitoramento: {e}")
            return False
    
    def _monitor_loop(self) -> None:
        """
        Loop principal de monitoramento.
        """
        logger.info("Loop de monitoramento iniciado")
        
        while self.is_monitoring:
            try:
                # Atualiza posições
                self._update_positions()
                
                # Atualiza métricas
                self._update_metrics()
                
                # Verifica alertas
                self._check_alerts()
                
                # Salva dados no banco
                self._save_monitoring_data()
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                logger.error(f"Erro no loop de monitoramento: {e}")
                time.sleep(self.update_interval)
        
        logger.info("Loop de monitoramento finalizado")
    
    def _update_positions(self) -> None:
        """
        Atualiza informações das posições abertas.
        """
        try:
            # Obtém posições do MT5
            positions = mt5.positions_get()
            
            if positions is None:
                positions = []
            
            current_tickets = set()
            
            for pos in positions:
                ticket = pos.ticket
                current_tickets.add(ticket)
                
                # Calcula duração
                open_time = datetime.fromtimestamp(pos.time)
                duration = datetime.now() - open_time
                
                # Cria/atualiza informação da posição
                # Nota: commission não está disponível em posições abertas, apenas em deals fechados
                position_info = PositionInfo(
                    ticket=ticket,
                    symbol=pos.symbol,
                    type='BUY' if pos.type == mt5.ORDER_TYPE_BUY else 'SELL',
                    volume=pos.volume,
                    open_price=pos.price_open,
                    current_price=pos.price_current,
                    sl=pos.sl,
                    tp=pos.tp,
                    profit=pos.profit,
                    swap=pos.swap,
                    commission=0.0,  # Commission não disponível em posições abertas
                    open_time=open_time,
                    duration=duration,
                    unrealized_pnl=pos.profit + pos.swap  # Sem commission para posições abertas
                )
                
                # Verifica se é nova posição
                if ticket not in self.positions:
                    logger.info(f"Nova posição detectada: {ticket} {pos.symbol} {position_info.type}")
                    if self.on_trade_opened:
                        self.on_trade_opened(position_info)
                
                self.positions[ticket] = position_info
            
            # Remove posições fechadas
            closed_tickets = set(self.positions.keys()) - current_tickets
            for ticket in closed_tickets:
                closed_position = self.positions.pop(ticket)
                logger.info(f"Posição fechada detectada: {ticket} P&L: {closed_position.unrealized_pnl:.2f}")
                
                # Adiciona aos trades fechados
                self.closed_trades.append(closed_position)
                
                # Salva no banco de dados
                self._save_closed_trade(closed_position)
                
                if self.on_trade_closed:
                    self.on_trade_closed(closed_position)
            
        except Exception as e:
            logger.error(f"Erro ao atualizar posições: {e}")
    
    def _update_metrics(self) -> None:
        """
        Atualiza métricas de performance.
        """
        try:
            # Obtém trades recentes do banco
            from database.operations import get_db_session
            session = get_db_session()
            recent_trades_objs = get_recent_trades(session, limit=100)
            session.close()
            
            # Converte para dicionários
            recent_trades = []
            for trade in recent_trades_objs:
                recent_trades.append({
                    'profit': trade.profit,
                    'close_time': trade.close_time,
                    'symbol': trade.symbol,
                    'type': trade.type
                })
            
            if not recent_trades:
                return
            
            # Calcula métricas básicas
            total_trades = len(recent_trades)
            winning_trades = sum(1 for trade in recent_trades if trade.get('profit', 0) > 0)
            losing_trades = total_trades - winning_trades
            
            win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
            
            # P&L
            profits = [trade.get('profit', 0) for trade in recent_trades if trade.get('profit', 0) > 0]
            losses = [abs(trade.get('profit', 0)) for trade in recent_trades if trade.get('profit', 0) < 0]
            
            total_profit = sum(profits)
            total_loss = sum(losses)
            net_profit = total_profit - total_loss
            
            profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
            
            avg_win = total_profit / winning_trades if winning_trades > 0 else 0.0
            avg_loss = total_loss / losing_trades if losing_trades > 0 else 0.0
            
            # Sequências consecutivas
            consecutive_wins, consecutive_losses = self._calculate_consecutive_streaks(recent_trades)
            
            # Drawdown
            current_drawdown, max_drawdown = self._calculate_drawdown(recent_trades)
            
            # Sharpe ratio (simplificado)
            if len(recent_trades) > 1:
                returns = [trade.get('profit', 0) for trade in recent_trades]
                returns_series = pd.Series(returns)
                if returns_series.std() > 0:
                    sharpe_ratio = returns_series.mean() / returns_series.std() * (252 ** 0.5)
                else:
                    sharpe_ratio = 0.0
            else:
                sharpe_ratio = 0.0
            
            # Atualiza métricas
            self.metrics = TradeMetrics(
                total_trades=total_trades,
                winning_trades=winning_trades,
                losing_trades=losing_trades,
                win_rate=win_rate,
                total_profit=total_profit,
                total_loss=total_loss,
                net_profit=net_profit,
                profit_factor=profit_factor,
                avg_win=avg_win,
                avg_loss=avg_loss,
                max_consecutive_wins=consecutive_wins['max_wins'],
                max_consecutive_losses=consecutive_losses['max_losses'],
                current_consecutive_wins=consecutive_wins['current_wins'],
                current_consecutive_losses=consecutive_losses['current_losses'],
                max_drawdown=max_drawdown,
                current_drawdown=current_drawdown,
                sharpe_ratio=sharpe_ratio,
                last_updated=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Erro ao atualizar métricas: {e}")
    
    def _calculate_consecutive_streaks(self, trades: List[Dict]) -> tuple:
        """
        Calcula sequências consecutivas de vitórias e derrotas.
        
        Args:
            trades: Lista de trades
            
        Returns:
            Tupla com informações de sequências
        """
        try:
            if not trades:
                return ({'max_wins': 0, 'current_wins': 0}, 
                       {'max_losses': 0, 'current_losses': 0})
            
            # Ordena por data
            sorted_trades = sorted(trades, key=lambda x: x.get('close_time', datetime.now()))
            
            max_wins = 0
            max_losses = 0
            current_wins = 0
            current_losses = 0
            
            consecutive_wins = 0
            consecutive_losses = 0
            
            for trade in sorted_trades:
                profit = trade.get('profit', 0)
                
                if profit > 0:
                    consecutive_wins += 1
                    consecutive_losses = 0
                    max_wins = max(max_wins, consecutive_wins)
                elif profit < 0:
                    consecutive_losses += 1
                    consecutive_wins = 0
                    max_losses = max(max_losses, consecutive_losses)
            
            # Sequências atuais são as últimas
            current_wins = consecutive_wins
            current_losses = consecutive_losses
            
            return ({'max_wins': max_wins, 'current_wins': current_wins},
                   {'max_losses': max_losses, 'current_losses': current_losses})
            
        except Exception as e:
            logger.error(f"Erro ao calcular sequências: {e}")
            return ({'max_wins': 0, 'current_wins': 0}, 
                   {'max_losses': 0, 'current_losses': 0})
    
    def _calculate_drawdown(self, trades: List[Dict]) -> tuple:
        """
        Calcula drawdown atual e máximo.
        
        Args:
            trades: Lista de trades
            
        Returns:
            Tupla com (drawdown_atual, drawdown_máximo)
        """
        try:
            if not trades:
                return 0.0, 0.0
            
            # Ordena por data e calcula equity curve
            sorted_trades = sorted(trades, key=lambda x: x.get('close_time', datetime.now()))
            
            equity = [10000.0]  # Capital inicial
            for trade in sorted_trades:
                profit = trade.get('profit', 0)
                equity.append(equity[-1] + profit)
            
            equity_series = pd.Series(equity)
            
            # Calcula drawdown
            running_max = equity_series.expanding().max()
            drawdown = (equity_series - running_max) / running_max
            
            current_drawdown = abs(drawdown.iloc[-1])
            max_drawdown = abs(drawdown.min())
            
            return current_drawdown, max_drawdown
            
        except Exception as e:
            logger.error(f"Erro ao calcular drawdown: {e}")
            return 0.0, 0.0
    
    def _check_alerts(self) -> None:
        """
        Verifica condições de alerta.
        """
        try:
            # Alerta de drawdown
            if self.metrics.current_drawdown > self.max_drawdown_alert:
                message = f"ALERTA: Drawdown atual ({self.metrics.current_drawdown:.2%}) excedeu o limite ({self.max_drawdown_alert:.2%})"
                logger.warning(message)
                self.alert_manager.send_alert(
                    subject="Alerta de Drawdown",
                    message=message,
                    alert_type="drawdown"
                )
                
                if self.on_drawdown_alert:
                    self.on_drawdown_alert(self.metrics.current_drawdown)
            
            # Alerta de perdas consecutivas
            if self.metrics.current_consecutive_losses >= self.consecutive_losses_alert:
                message = f"ALERTA: {self.metrics.current_consecutive_losses} perdas consecutivas detectadas"
                logger.warning(message)
                self.alert_manager.send_alert(
                    subject="Alerta de Perdas Consecutivas",
                    message=message,
                    alert_type="consecutive_losses"
                )
            
            # Alerta de limite diário
            daily_loss = self._calculate_daily_loss()
            if daily_loss > self.daily_loss_limit:
                message = f"ALERTA: Perda diária ({daily_loss:.2f}) excedeu o limite ({self.daily_loss_limit:.2f})"
                logger.warning(message)
                self.alert_manager.send_alert(
                    subject="Alerta de Limite Diário",
                    message=message,
                    alert_type="daily_limit"
                )
                
                if self.on_daily_limit_reached:
                    self.on_daily_limit_reached(daily_loss)
            
        except Exception as e:
            logger.error(f"Erro ao verificar alertas: {e}")
    
    def _calculate_daily_loss(self) -> float:
        """
        Calcula perda do dia atual.
        
        Returns:
            Perda do dia em USD
        """
        try:
            today = datetime.now().date()
            from database.operations import get_db_session
            session = get_db_session()
            daily_trades_objs = get_recent_trades(session, limit=50)
            session.close()
            
            # Converte para dicionários
            daily_trades = []
            for trade in daily_trades_objs:
                daily_trades.append({
                    'profit': trade.profit,
                    'close_time': trade.close_time
                })
            
            daily_loss = 0.0
            for trade in daily_trades:
                close_time = trade.get('close_time')
                if close_time and close_time.date() == today:
                    profit = trade.get('profit', 0)
                    if profit < 0:
                        daily_loss += abs(profit)
            
            return daily_loss
            
        except Exception as e:
            logger.error(f"Erro ao calcular perda diária: {e}")
            return 0.0
    
    def _save_closed_trade(self, position: PositionInfo) -> bool:
        """
        Salva trade fechado no banco de dados.
        
        Args:
            position: Informações da posição
            
        Returns:
            True se salvou com sucesso
        """
        try:
            trade_data = {
                'ticket': position.ticket,
                'symbol': position.symbol,
                'type': position.type,
                'volume': position.volume,
                'open_price': position.open_price,
                'close_price': position.current_price,
                'sl': position.sl,
                'tp': position.tp,
                'open_time': position.open_time,
                'close_time': datetime.now(),
                'profit': position.unrealized_pnl,
                'swap': position.swap,
                'commission': position.commission,
                'duration_minutes': int(position.duration.total_seconds() / 60)
            }
            
            return save_trade_history(**trade_data)
            
        except Exception as e:
            logger.error(f"Erro ao salvar trade fechado: {e}")
            return False
    
    def _save_monitoring_data(self) -> None:
        """
        Salva dados de monitoramento no banco.
        """
        try:
            # Salva win rate atual
            save_win_rate_history(
                win_rate=self.metrics.win_rate,
                total_trades=self.metrics.total_trades,
                profit_factor=self.metrics.profit_factor,
                max_drawdown=self.metrics.max_drawdown,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Erro ao salvar dados de monitoramento: {e}")
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """
        Obtém métricas atuais.
        
        Returns:
            Dicionário com métricas
        """
        return asdict(self.metrics)
    
    def get_open_positions(self) -> List[Dict[str, Any]]:
        """
        Obtém posições abertas.
        
        Returns:
            Lista de posições abertas
        """
        return [asdict(pos) for pos in self.positions.values()]
    
    def get_performance_summary(self, days: int = 30) -> Dict[str, Any]:
        """
        Obtém resumo de performance.
        
        Args:
            days: Número de dias para análise
            
        Returns:
            Resumo de performance
        """
        try:
            from database.operations import get_db_session
            session = get_db_session()
            recent_trades_objs = get_recent_trades(session, limit=100)
            session.close()
            
            # Converte para dicionários
            recent_trades = []
            for trade in recent_trades_objs:
                recent_trades.append({
                    'profit': trade.profit,
                    'close_time': trade.close_time,
                    'symbol': trade.symbol,
                    'type': trade.type
                })
            
            if not recent_trades:
                return {'error': 'Nenhum trade encontrado'}
            
            # Calcula estatísticas
            profits = [t.get('profit', 0) for t in recent_trades if t.get('profit', 0) > 0]
            losses = [t.get('profit', 0) for t in recent_trades if t.get('profit', 0) < 0]
            
            summary = {
                'period_days': days,
                'total_trades': len(recent_trades),
                'winning_trades': len(profits),
                'losing_trades': len(losses),
                'win_rate': len(profits) / len(recent_trades) if recent_trades else 0.0,
                'total_profit': sum(profits),
                'total_loss': abs(sum(losses)),
                'net_profit': sum(profits) + sum(losses),
                'profit_factor': sum(profits) / abs(sum(losses)) if losses else float('inf'),
                'avg_win': sum(profits) / len(profits) if profits else 0.0,
                'avg_loss': abs(sum(losses)) / len(losses) if losses else 0.0,
                'largest_win': max(profits) if profits else 0.0,
                'largest_loss': min(losses) if losses else 0.0,
                'current_metrics': asdict(self.metrics),
                'open_positions_count': len(self.positions),
                'total_unrealized_pnl': sum(pos.unrealized_pnl for pos in self.positions.values())
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao gerar resumo de performance: {e}")
            return {'error': str(e)}
    
    def set_alert_thresholds(self, max_drawdown: Optional[float] = None,
                           consecutive_losses: Optional[int] = None,
                           daily_loss_limit: Optional[float] = None) -> bool:
        """
        Define limites de alerta.
        
        Args:
            max_drawdown: Drawdown máximo (percentual)
            consecutive_losses: Número máximo de perdas consecutivas
            daily_loss_limit: Limite de perda diária
            
        Returns:
            True se configurou com sucesso
        """
        try:
            if max_drawdown is not None:
                self.max_drawdown_alert = max_drawdown
            
            if consecutive_losses is not None:
                self.consecutive_losses_alert = consecutive_losses
            
            if daily_loss_limit is not None:
                self.daily_loss_limit = daily_loss_limit
            
            logger.info(f"Limites de alerta atualizados: DD={self.max_drawdown_alert:.2%}, "
                       f"Perdas={self.consecutive_losses_alert}, Limite diário={self.daily_loss_limit}")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao definir limites de alerta: {e}")
            return False
    
    def export_metrics_to_json(self, filepath: str) -> bool:
        """
        Exporta métricas para arquivo JSON.
        
        Args:
            filepath: Caminho do arquivo
            
        Returns:
            True se exportou com sucesso
        """
        try:
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'current_metrics': asdict(self.metrics),
                'open_positions': self.get_open_positions(),
                'performance_summary': self.get_performance_summary()
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, default=str)
            
            logger.info(f"Métricas exportadas para {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao exportar métricas: {e}")
            return False