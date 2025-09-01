"""Otimização de parâmetros de estratégias de trading."""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
from dataclasses import dataclass

from config.constants import (
    DEFAULT_RSI_PERIOD, DEFAULT_MACD_PERIODS, DEFAULT_ADX_PERIOD,
    DEFAULT_ATR_PERIOD, DEFAULT_STOCHRSI_PERIODS
)
from strategies.signals import SignalGenerator
from data.manager import DataManager
from database.operations import (
    get_strategy_parameters, save_strategy_parameters,
    get_winrate_history, save_winrate_history
)

logger = logging.getLogger(__name__)

@dataclass
class OptimizationResult:
    """Resultado de uma otimização de parâmetros."""
    parameters: Dict[str, Any]
    performance_metrics: Dict[str, float]
    trades_count: int
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown: float
    total_return: float
    score: float

@dataclass
class BacktestResult:
    """Resultado de um backtest."""
    trades: List[Dict[str, Any]]
    equity_curve: pd.Series
    metrics: Dict[str, float]
    parameters: Dict[str, Any]

class ParameterOptimizer:
    """Otimizador de parâmetros para estratégias de trading."""
    
    def __init__(self, data_manager: DataManager):
        """
        Inicializa o otimizador.
        
        Args:
            data_manager: Gerenciador de dados
        """
        self.data_manager = data_manager
        self.signal_generator = SignalGenerator()
        
        # Parâmetros padrão para otimização
        self.default_parameter_ranges = {
            'rsi_period': range(10, 25, 2),
            'rsi_oversold': range(20, 35, 5),
            'rsi_overbought': range(65, 85, 5),
            'macd_fast': range(8, 16, 2),
            'macd_slow': range(20, 30, 2),
            'macd_signal': range(7, 12, 1),
            'bb_period': range(15, 25, 2),
            'bb_std': [1.5, 2.0, 2.5],
            'adx_period': range(10, 20, 2),
            'adx_threshold': range(20, 35, 5),
            'stoch_k': range(10, 20, 2),
            'stoch_d': range(3, 7, 1),
            'stoch_oversold': range(15, 25, 5),
            'stoch_overbought': range(75, 85, 5)
        }
        
        logger.info("ParameterOptimizer inicializado")
    
    def optimize_strategy(self, symbol: str, timeframe: str,
                         start_date: datetime, end_date: datetime,
                         parameter_ranges: Optional[Dict[str, Any]] = None,
                         optimization_metric: str = 'sharpe_ratio',
                         max_workers: int = 4) -> OptimizationResult:
        """
        Otimiza parâmetros de uma estratégia.
        
        Args:
            symbol: Símbolo para otimização
            timeframe: Timeframe dos dados
            start_date: Data de início
            end_date: Data de fim
            parameter_ranges: Ranges de parâmetros para testar
            optimization_metric: Métrica para otimização
            max_workers: Número máximo de workers paralelos
            
        Returns:
            Melhor resultado de otimização
        """
        try:
            logger.info(f"Iniciando otimização para {symbol} {timeframe}")
            
            # Usa ranges padrão se não fornecidos
            if parameter_ranges is None:
                parameter_ranges = self.default_parameter_ranges
            
            # Obtém dados históricos
            data = self.data_manager.get_historical_data(
                symbol, timeframe, start_date, end_date
            )
            
            if data is None or len(data) < 100:
                logger.error(f"Dados insuficientes para {symbol}")
                return None
            
            # Gera combinações de parâmetros
            parameter_combinations = self._generate_parameter_combinations(parameter_ranges)
            
            logger.info(f"Testando {len(parameter_combinations)} combinações de parâmetros")
            
            # Executa otimização em paralelo
            results = []
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._backtest_parameters,
                        data, params, optimization_metric
                    ): params for params in parameter_combinations
                }
                
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if result is not None:
                            results.append(result)
                    except Exception as e:
                        logger.error(f"Erro no backtest: {e}")
            
            if not results:
                logger.error("Nenhum resultado válido obtido")
                return None
            
            # Encontra melhor resultado
            best_result = max(results, key=lambda x: x.score)
            
            logger.info(f"Melhor resultado - Score: {best_result.score:.4f}, "
                       f"Win Rate: {best_result.win_rate:.2%}, "
                       f"Sharpe: {best_result.sharpe_ratio:.4f}")
            
            # Salva parâmetros otimizados
            self._save_optimized_parameters(symbol, timeframe, best_result)
            
            return best_result
            
        except Exception as e:
            logger.error(f"Erro na otimização: {e}")
            return None
    
    def _generate_parameter_combinations(self, parameter_ranges: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Gera todas as combinações de parâmetros.
        
        Args:
            parameter_ranges: Ranges de parâmetros
            
        Returns:
            Lista de combinações de parâmetros
        """
        try:
            # Converte ranges em listas
            param_lists = {}
            for param, values in parameter_ranges.items():
                if isinstance(values, range):
                    param_lists[param] = list(values)
                elif isinstance(values, (list, tuple)):
                    param_lists[param] = list(values)
                else:
                    param_lists[param] = [values]
            
            # Gera produto cartesiano
            keys = list(param_lists.keys())
            values = list(param_lists.values())
            
            combinations = []
            for combination in itertools.product(*values):
                param_dict = dict(zip(keys, combination))
                combinations.append(param_dict)
            
            return combinations
            
        except Exception as e:
            logger.error(f"Erro ao gerar combinações: {e}")
            return []
    
    def _backtest_parameters(self, data: pd.DataFrame, parameters: Dict[str, Any],
                           optimization_metric: str) -> Optional[OptimizationResult]:
        """
        Executa backtest com parâmetros específicos.
        
        Args:
            data: Dados históricos
            parameters: Parâmetros para testar
            optimization_metric: Métrica de otimização
            
        Returns:
            Resultado do backtest
        """
        try:
            # Configura gerador de sinais com parâmetros
            signal_generator = SignalGenerator()
            
            # Executa backtest
            backtest_result = self._run_backtest(data, parameters, signal_generator)
            
            if backtest_result is None:
                return None
            
            # Calcula métricas de performance
            metrics = self._calculate_performance_metrics(backtest_result)
            
            # Calcula score baseado na métrica de otimização
            score = metrics.get(optimization_metric, 0.0)
            
            # Aplica penalizações
            score = self._apply_penalties(score, metrics, backtest_result)
            
            return OptimizationResult(
                parameters=parameters,
                performance_metrics=metrics,
                trades_count=len(backtest_result.trades),
                win_rate=metrics.get('win_rate', 0.0),
                profit_factor=metrics.get('profit_factor', 0.0),
                sharpe_ratio=metrics.get('sharpe_ratio', 0.0),
                max_drawdown=metrics.get('max_drawdown', 0.0),
                total_return=metrics.get('total_return', 0.0),
                score=score
            )
            
        except Exception as e:
            logger.error(f"Erro no backtest de parâmetros: {e}")
            return None
    
    def _run_backtest(self, data: pd.DataFrame, parameters: Dict[str, Any],
                     signal_generator: SignalGenerator) -> Optional[BacktestResult]:
        """
        Executa backtest simples.
        
        Args:
            data: Dados históricos
            parameters: Parâmetros da estratégia
            signal_generator: Gerador de sinais
            
        Returns:
            Resultado do backtest
        """
        try:
            trades = []
            equity = [10000.0]  # Capital inicial
            position = None
            
            # Atualiza pesos dos sinais se fornecidos
            if 'signal_weights' in parameters:
                signal_generator.update_signal_weights(parameters['signal_weights'])
            
            for i in range(50, len(data)):  # Começa após período de aquecimento
                current_data = data.iloc[:i+1]
                current_price = data.iloc[i]['close']
                
                # Calcula sinal
                signal_result = signal_generator.calculate_composite_signal(current_data)
                signal = signal_result.get('signal', 'HOLD')
                strength = signal_result.get('strength', 0.0)
                
                # Lógica de entrada/saída
                if position is None and signal in ['BUY', 'SELL'] and strength > 0.5:
                    # Abre posição
                    position = {
                        'type': signal,
                        'entry_price': current_price,
                        'entry_time': data.index[i],
                        'size': 1.0  # Tamanho fixo para simplicidade
                    }
                
                elif position is not None:
                    # Verifica saída
                    should_exit = False
                    exit_reason = ''
                    
                    # Sinal oposto
                    if (position['type'] == 'BUY' and signal == 'SELL' and strength > 0.3) or \
                       (position['type'] == 'SELL' and signal == 'BUY' and strength > 0.3):
                        should_exit = True
                        exit_reason = 'signal_reversal'
                    
                    # Stop loss simples (5%)
                    elif position['type'] == 'BUY' and current_price < position['entry_price'] * 0.95:
                        should_exit = True
                        exit_reason = 'stop_loss'
                    elif position['type'] == 'SELL' and current_price > position['entry_price'] * 1.05:
                        should_exit = True
                        exit_reason = 'stop_loss'
                    
                    # Take profit simples (10%)
                    elif position['type'] == 'BUY' and current_price > position['entry_price'] * 1.10:
                        should_exit = True
                        exit_reason = 'take_profit'
                    elif position['type'] == 'SELL' and current_price < position['entry_price'] * 0.90:
                        should_exit = True
                        exit_reason = 'take_profit'
                    
                    if should_exit:
                        # Fecha posição
                        if position['type'] == 'BUY':
                            pnl = (current_price - position['entry_price']) * position['size']
                        else:
                            pnl = (position['entry_price'] - current_price) * position['size']
                        
                        trade = {
                            'entry_time': position['entry_time'],
                            'exit_time': data.index[i],
                            'type': position['type'],
                            'entry_price': position['entry_price'],
                            'exit_price': current_price,
                            'size': position['size'],
                            'pnl': pnl,
                            'exit_reason': exit_reason
                        }
                        
                        trades.append(trade)
                        equity.append(equity[-1] + pnl)
                        position = None
                
                # Atualiza equity mesmo sem trades
                if len(equity) <= i - 49:
                    equity.append(equity[-1])
            
            # Fecha posição aberta se houver
            if position is not None:
                current_price = data.iloc[-1]['close']
                if position['type'] == 'BUY':
                    pnl = (current_price - position['entry_price']) * position['size']
                else:
                    pnl = (position['entry_price'] - current_price) * position['size']
                
                trade = {
                    'entry_time': position['entry_time'],
                    'exit_time': data.index[-1],
                    'type': position['type'],
                    'entry_price': position['entry_price'],
                    'exit_price': current_price,
                    'size': position['size'],
                    'pnl': pnl,
                    'exit_reason': 'end_of_data'
                }
                
                trades.append(trade)
                equity.append(equity[-1] + pnl)
            
            equity_series = pd.Series(equity, index=data.index[50:50+len(equity)])
            
            return BacktestResult(
                trades=trades,
                equity_curve=equity_series,
                metrics={},
                parameters=parameters
            )
            
        except Exception as e:
            logger.error(f"Erro no backtest: {e}")
            return None
    
    def _calculate_performance_metrics(self, backtest_result: BacktestResult) -> Dict[str, float]:
        """
        Calcula métricas de performance do backtest.
        
        Args:
            backtest_result: Resultado do backtest
            
        Returns:
            Métricas de performance
        """
        try:
            trades = backtest_result.trades
            equity_curve = backtest_result.equity_curve
            
            if not trades or len(equity_curve) < 2:
                return {}
            
            # Métricas básicas
            total_trades = len(trades)
            winning_trades = sum(1 for t in trades if t['pnl'] > 0)
            losing_trades = total_trades - winning_trades
            
            win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
            
            # P&L
            total_pnl = sum(t['pnl'] for t in trades)
            winning_pnl = sum(t['pnl'] for t in trades if t['pnl'] > 0)
            losing_pnl = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
            
            profit_factor = winning_pnl / losing_pnl if losing_pnl > 0 else float('inf')
            
            # Retorno total
            initial_capital = equity_curve.iloc[0]
            final_capital = equity_curve.iloc[-1]
            total_return = (final_capital - initial_capital) / initial_capital
            
            # Drawdown máximo
            running_max = equity_curve.expanding().max()
            drawdown = (equity_curve - running_max) / running_max
            max_drawdown = abs(drawdown.min())
            
            # Sharpe ratio (simplificado)
            returns = equity_curve.pct_change().dropna()
            if len(returns) > 1 and returns.std() > 0:
                sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)  # Anualizado
            else:
                sharpe_ratio = 0.0
            
            # Outras métricas
            avg_win = winning_pnl / winning_trades if winning_trades > 0 else 0.0
            avg_loss = losing_pnl / losing_trades if losing_trades > 0 else 0.0
            
            return {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'win_rate': win_rate,
                'total_pnl': total_pnl,
                'profit_factor': profit_factor,
                'total_return': total_return,
                'max_drawdown': max_drawdown,
                'sharpe_ratio': sharpe_ratio,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'expectancy': (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
            }
            
        except Exception as e:
            logger.error(f"Erro no cálculo de métricas: {e}")
            return {}
    
    def _apply_penalties(self, score: float, metrics: Dict[str, float],
                        backtest_result: BacktestResult) -> float:
        """
        Aplica penalizações ao score baseado em critérios de qualidade.
        
        Args:
            score: Score original
            metrics: Métricas de performance
            backtest_result: Resultado do backtest
            
        Returns:
            Score penalizado
        """
        try:
            penalized_score = score
            
            # Penaliza poucos trades
            total_trades = metrics.get('total_trades', 0)
            if total_trades < 10:
                penalized_score *= 0.5
            elif total_trades < 20:
                penalized_score *= 0.8
            
            # Penaliza win rate muito baixa
            win_rate = metrics.get('win_rate', 0.0)
            if win_rate < 0.3:
                penalized_score *= 0.6
            elif win_rate < 0.4:
                penalized_score *= 0.8
            
            # Penaliza drawdown alto
            max_drawdown = metrics.get('max_drawdown', 0.0)
            if max_drawdown > 0.3:
                penalized_score *= 0.5
            elif max_drawdown > 0.2:
                penalized_score *= 0.7
            elif max_drawdown > 0.1:
                penalized_score *= 0.9
            
            # Penaliza profit factor baixo
            profit_factor = metrics.get('profit_factor', 0.0)
            if profit_factor < 1.0:
                penalized_score *= 0.3
            elif profit_factor < 1.2:
                penalized_score *= 0.7
            
            return max(penalized_score, 0.0)
            
        except Exception as e:
            logger.error(f"Erro ao aplicar penalizações: {e}")
            return score
    
    def _save_optimized_parameters(self, symbol: str, timeframe: str,
                                 result: OptimizationResult) -> bool:
        """
        Salva parâmetros otimizados no banco de dados.
        
        Args:
            symbol: Símbolo
            timeframe: Timeframe
            result: Resultado da otimização
            
        Returns:
            True se salvou com sucesso
        """
        try:
            # Salva parâmetros
            success = save_strategy_parameters(
                symbol=symbol,
                timeframe=timeframe,
                parameters=result.parameters,
                performance_metrics=result.performance_metrics,
                optimization_date=datetime.now()
            )
            
            if success:
                logger.info(f"Parâmetros otimizados salvos para {symbol} {timeframe}")
            
            return success
            
        except Exception as e:
            logger.error(f"Erro ao salvar parâmetros otimizados: {e}")
            return False
    
    def get_optimized_parameters(self, symbol: str, timeframe: str,
                               max_age_days: int = 30) -> Optional[Dict[str, Any]]:
        """
        Obtém parâmetros otimizados salvos.
        
        Args:
            symbol: Símbolo
            timeframe: Timeframe
            max_age_days: Idade máxima em dias
            
        Returns:
            Parâmetros otimizados ou None
        """
        try:
            parameters = get_strategy_parameters(
                symbol=symbol,
                timeframe=timeframe,
                max_age_days=max_age_days
            )
            
            if parameters:
                logger.info(f"Parâmetros otimizados encontrados para {symbol} {timeframe}")
            
            return parameters
            
        except Exception as e:
            logger.error(f"Erro ao obter parâmetros otimizados: {e}")
            return None
    
    def run_walk_forward_optimization(self, symbol: str, timeframe: str,
                                    start_date: datetime, end_date: datetime,
                                    optimization_window_days: int = 90,
                                    reoptimization_frequency_days: int = 30) -> List[OptimizationResult]:
        """
        Executa otimização walk-forward.
        
        Args:
            symbol: Símbolo
            timeframe: Timeframe
            start_date: Data de início
            end_date: Data de fim
            optimization_window_days: Janela de otimização em dias
            reoptimization_frequency_days: Frequência de reotimização em dias
            
        Returns:
            Lista de resultados de otimização
        """
        try:
            logger.info(f"Iniciando walk-forward optimization para {symbol}")
            
            results = []
            current_date = start_date
            
            while current_date < end_date:
                # Define janela de otimização
                opt_start = current_date
                opt_end = current_date + timedelta(days=optimization_window_days)
                
                if opt_end > end_date:
                    break
                
                logger.info(f"Otimizando período: {opt_start} a {opt_end}")
                
                # Executa otimização
                result = self.optimize_strategy(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_date=opt_start,
                    end_date=opt_end
                )
                
                if result:
                    results.append(result)
                
                # Avança para próximo período
                current_date += timedelta(days=reoptimization_frequency_days)
            
            logger.info(f"Walk-forward optimization concluída. {len(results)} períodos otimizados")
            
            return results
            
        except Exception as e:
            logger.error(f"Erro na walk-forward optimization: {e}")
            return []
    
    def analyze_parameter_stability(self, optimization_results: List[OptimizationResult]) -> Dict[str, Any]:
        """
        Analisa estabilidade dos parâmetros otimizados.
        
        Args:
            optimization_results: Lista de resultados de otimização
            
        Returns:
            Análise de estabilidade
        """
        try:
            if not optimization_results:
                return {}
            
            # Coleta todos os parâmetros
            all_parameters = {}
            for result in optimization_results:
                for param, value in result.parameters.items():
                    if param not in all_parameters:
                        all_parameters[param] = []
                    all_parameters[param].append(value)
            
            # Calcula estatísticas de estabilidade
            stability_analysis = {}
            for param, values in all_parameters.items():
                if len(values) > 1:
                    values_array = np.array(values)
                    stability_analysis[param] = {
                        'mean': float(np.mean(values_array)),
                        'std': float(np.std(values_array)),
                        'min': float(np.min(values_array)),
                        'max': float(np.max(values_array)),
                        'coefficient_of_variation': float(np.std(values_array) / np.mean(values_array)) if np.mean(values_array) != 0 else 0.0,
                        'stability_score': 1.0 / (1.0 + np.std(values_array) / np.mean(values_array)) if np.mean(values_array) != 0 else 0.0
                    }
            
            # Score geral de estabilidade
            stability_scores = [data['stability_score'] for data in stability_analysis.values()]
            overall_stability = np.mean(stability_scores) if stability_scores else 0.0
            
            return {
                'parameter_stability': stability_analysis,
                'overall_stability_score': overall_stability,
                'total_optimizations': len(optimization_results),
                'analysis_date': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Erro na análise de estabilidade: {e}")
            return {}