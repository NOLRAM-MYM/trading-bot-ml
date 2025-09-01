"""Gerenciamento de ordens de trading."""

import MetaTrader5 as mt5
import logging
from typing import Optional, Dict, Any
from datetime import datetime
from dataclasses import dataclass
import sys
import os

# Sistema de fallback para importação relativa/absoluta
try:
    from config.constants import (
        ORDER_TYPE_BUY, ORDER_TYPE_SELL, ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT,
        ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP, FILLING_FOK, FILLING_IOC
    )
except ImportError:
    # Fallback para importação absoluta quando executado diretamente
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config.constants import (
        ORDER_TYPE_BUY, ORDER_TYPE_SELL, ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT,
        ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP, FILLING_FOK, FILLING_IOC
    )

logger = logging.getLogger(__name__)

@dataclass
class OrderRequest:
    """Estrutura para requisição de ordem."""
    symbol: str
    order_type: int
    lot_size: float
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    deviation: int = 20
    magic_number: int = 234000
    comment: str = "TradingBot"
    type_filling: int = FILLING_FOK

class OrderManager:
    """Gerenciador de ordens de trading."""
    
    def __init__(self, magic_number: int = 234000, dry_run: bool = False):
        """
        Inicializa o gerenciador de ordens.
        
        Args:
            magic_number: Número mágico para identificar ordens do bot
            dry_run: Se True, simula ordens sem executar no MT5
        """
        self.magic_number = magic_number
        self.dry_run = dry_run
        logger.info(f"OrderManager inicializado com magic number: {magic_number}, dry_run: {dry_run}")
    
    def send_order(self, symbol: str, order_type: int, lot_size: float,
                   price: Optional[float] = None, stop_loss: Optional[float] = None,
                   take_profit: Optional[float] = None, comment: str = "TradingBot") -> Optional[Any]:
        """
        Envia uma ordem para o mercado.
        
        Args:
            symbol: Símbolo do ativo
            order_type: Tipo da ordem (BUY/SELL)
            lot_size: Tamanho da posição em lotes
            price: Preço da ordem (None para ordem a mercado)
            stop_loss: Preço de stop loss
            take_profit: Preço de take profit
            comment: Comentário da ordem
            
        Returns:
            Resultado da ordem ou None se falhou
        """
        try:
            # Modo simulação - retorna resultado simulado
            if self.dry_run:
                return self._simulate_order(symbol, order_type, lot_size, price, stop_loss, take_profit, comment)
            
            # Valida parâmetros
            if not self._validate_order_params(symbol, order_type, lot_size):
                return None
            
            # Obtém preço atual se não especificado
            if price is None:
                tick = mt5.symbol_info_tick(symbol)
                if tick is None:
                    logger.error(f"Não foi possível obter tick para {symbol}")
                    return None
                
                price = tick.ask if order_type == ORDER_TYPE_BUY else tick.bid
            
            # Cria requisição de ordem
            request = self._create_order_request(
                symbol=symbol,
                order_type=order_type,
                lot_size=lot_size,
                price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                comment=comment
            )
            
            # Envia ordem
            result = mt5.order_send(request)
            
            if result is None:
                logger.error("Falha ao enviar ordem - resultado None")
                return None
            
            # Verifica resultado
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Ordem rejeitada: {result.retcode} - {result.comment}")
                return None
            
            logger.info(f"Ordem executada: {symbol} {self._get_order_type_name(order_type)} "
                       f"{lot_size} lotes a {price} (Ticket: {result.order})")
            
            return result
            
        except Exception as e:
            logger.error(f"Erro ao enviar ordem: {e}")
            return None
    
    def send_buy_order(self, symbol: str, lot_size: float, 
                       stop_loss: Optional[float] = None,
                       take_profit: Optional[float] = None) -> Optional[Any]:
        """Envia ordem de compra a mercado."""
        return self.send_order(
            symbol=symbol,
            order_type=ORDER_TYPE_BUY,
            lot_size=lot_size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            comment="Bot Buy Order"
        )
    
    def send_sell_order(self, symbol: str, lot_size: float,
                        stop_loss: Optional[float] = None,
                        take_profit: Optional[float] = None) -> Optional[Any]:
        """Envia ordem de venda a mercado."""
        return self.send_order(
            symbol=symbol,
            order_type=ORDER_TYPE_SELL,
            lot_size=lot_size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            comment="Bot Sell Order"
        )
    
    def send_pending_order(self, symbol: str, order_type: int, lot_size: float,
                          price: float, stop_loss: Optional[float] = None,
                          take_profit: Optional[float] = None) -> Optional[Any]:
        """
        Envia ordem pendente (limit/stop).
        
        Args:
            symbol: Símbolo do ativo
            order_type: Tipo da ordem pendente
            lot_size: Tamanho da posição
            price: Preço da ordem pendente
            stop_loss: Stop loss
            take_profit: Take profit
            
        Returns:
            Resultado da ordem
        """
        try:
            if order_type not in [ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT,
                                 ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP]:
                logger.error(f"Tipo de ordem pendente inválido: {order_type}")
                return None
            
            return self.send_order(
                symbol=symbol,
                order_type=order_type,
                lot_size=lot_size,
                price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                comment="Bot Pending Order"
            )
            
        except Exception as e:
            logger.error(f"Erro ao enviar ordem pendente: {e}")
            return None
    
    def modify_position(self, ticket: int, stop_loss: Optional[float] = None,
                       take_profit: Optional[float] = None) -> bool:
        """
        Modifica uma posição existente.
        
        Args:
            ticket: Ticket da posição
            stop_loss: Novo stop loss
            take_profit: Novo take profit
            
        Returns:
            True se modificação bem-sucedida
        """
        try:
            # Obtém informações da posição
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Posição não encontrada: {ticket}")
                return False
            
            position = position[0]
            
            # Cria requisição de modificação
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": position.symbol,
                "position": ticket,
                "sl": stop_loss if stop_loss is not None else position.sl,
                "tp": take_profit if take_profit is not None else position.tp,
                "magic": self.magic_number,
                "comment": "Bot Modify"
            }
            
            # Envia modificação
            result = mt5.order_send(request)
            
            if result is None:
                logger.error("Falha ao modificar posição - resultado None")
                return False
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Modificação rejeitada: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"Posição modificada: {ticket} SL={stop_loss} TP={take_profit}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao modificar posição: {e}")
            return False
    
    def close_position(self, ticket: int, lot_size: Optional[float] = None) -> bool:
        """
        Fecha uma posição.
        
        Args:
            ticket: Ticket da posição
            lot_size: Tamanho a fechar (None para fechar tudo)
            
        Returns:
            True se fechamento bem-sucedido
        """
        try:
            # Obtém informações da posição
            position = mt5.positions_get(ticket=ticket)
            if not position:
                logger.error(f"Posição não encontrada: {ticket}")
                return False
            
            position = position[0]
            
            # Define tamanho a fechar
            close_volume = lot_size if lot_size is not None else position.volume
            
            # Define tipo de ordem para fechamento
            if position.type == mt5.POSITION_TYPE_BUY:
                order_type = ORDER_TYPE_SELL
            else:
                order_type = ORDER_TYPE_BUY
            
            # Obtém preço atual
            tick = mt5.symbol_info_tick(position.symbol)
            if tick is None:
                logger.error(f"Não foi possível obter tick para {position.symbol}")
                return False
            
            price = tick.bid if position.type == mt5.POSITION_TYPE_BUY else tick.ask
            
            # Cria requisição de fechamento
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": position.symbol,
                "volume": close_volume,
                "type": order_type,
                "position": ticket,
                "price": price,
                "deviation": 20,
                "magic": self.magic_number,
                "comment": "Bot Close",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": FILLING_FOK
            }
            
            # Envia ordem de fechamento
            result = mt5.order_send(request)
            
            if result is None:
                logger.error("Falha ao fechar posição - resultado None")
                return False
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Fechamento rejeitado: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"Posição fechada: {ticket} Volume={close_volume}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao fechar posição: {e}")
            return False
    
    def close_all_positions(self, symbol: Optional[str] = None) -> int:
        """
        Fecha todas as posições.
        
        Args:
            symbol: Símbolo específico (None para todos)
            
        Returns:
            Número de posições fechadas
        """
        try:
            # Obtém todas as posições
            if symbol:
                positions = mt5.positions_get(symbol=symbol)
            else:
                positions = mt5.positions_get()
            
            if not positions:
                logger.info("Nenhuma posição aberta encontrada")
                return 0
            
            closed_count = 0
            
            # Fecha cada posição
            for position in positions:
                if position.magic == self.magic_number:
                    if self.close_position(position.ticket):
                        closed_count += 1
            
            logger.info(f"Fechadas {closed_count} posições")
            return closed_count
            
        except Exception as e:
            logger.error(f"Erro ao fechar todas as posições: {e}")
            return 0
    
    def cancel_pending_order(self, ticket: int) -> bool:
        """
        Cancela uma ordem pendente.
        
        Args:
            ticket: Ticket da ordem
            
        Returns:
            True se cancelamento bem-sucedido
        """
        try:
            # Cria requisição de cancelamento
            request = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order": ticket,
                "magic": self.magic_number,
                "comment": "Bot Cancel"
            }
            
            # Envia cancelamento
            result = mt5.order_send(request)
            
            if result is None:
                logger.error("Falha ao cancelar ordem - resultado None")
                return False
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Cancelamento rejeitado: {result.retcode} - {result.comment}")
                return False
            
            logger.info(f"Ordem cancelada: {ticket}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao cancelar ordem: {e}")
            return False
    
    def get_positions(self, symbol: Optional[str] = None) -> list:
        """
        Obtém posições abertas.
        
        Args:
            symbol: Símbolo específico (None para todos)
            
        Returns:
            Lista de posições
        """
        try:
            if symbol:
                positions = mt5.positions_get(symbol=symbol)
            else:
                positions = mt5.positions_get()
            
            if not positions:
                return []
            
            # Filtra por magic number
            bot_positions = [pos for pos in positions if pos.magic == self.magic_number]
            
            return bot_positions
            
        except Exception as e:
            logger.error(f"Erro ao obter posições: {e}")
            return []
    
    def get_pending_orders(self, symbol: Optional[str] = None) -> list:
        """
        Obtém ordens pendentes.
        
        Args:
            symbol: Símbolo específico (None para todos)
            
        Returns:
            Lista de ordens pendentes
        """
        try:
            if symbol:
                orders = mt5.orders_get(symbol=symbol)
            else:
                orders = mt5.orders_get()
            
            if not orders:
                return []
            
            # Filtra por magic number
            bot_orders = [order for order in orders if order.magic == self.magic_number]
            
            return bot_orders
            
        except Exception as e:
            logger.error(f"Erro ao obter ordens pendentes: {e}")
            return []
    
    def _validate_order_params(self, symbol: str, order_type: int, lot_size: float) -> bool:
        """Valida parâmetros da ordem."""
        try:
            # No modo dry_run, faz validações básicas sem MT5
            if self.dry_run:
                return self._validate_basic_params(symbol, order_type, lot_size)
            
            # Verifica se o símbolo existe
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Símbolo não encontrado: {symbol}")
                return False
            
            # Verifica se o símbolo está selecionado
            if not symbol_info.select:
                if not mt5.symbol_select(symbol, True):
                    logger.error(f"Falha ao selecionar símbolo: {symbol}")
                    return False
            
            # Verifica tipo de ordem
            valid_types = [ORDER_TYPE_BUY, ORDER_TYPE_SELL, ORDER_TYPE_BUY_LIMIT,
                          ORDER_TYPE_SELL_LIMIT, ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP]
            if order_type not in valid_types:
                logger.error(f"Tipo de ordem inválido: {order_type}")
                return False
            
            # Verifica tamanho do lote
            if lot_size <= 0:
                logger.error(f"Tamanho de lote inválido: {lot_size}")
                return False
            
            # Verifica limites de volume
            if lot_size < symbol_info.volume_min:
                logger.error(f"Volume menor que o mínimo: {lot_size} < {symbol_info.volume_min}")
                return False
            
            if lot_size > symbol_info.volume_max:
                logger.error(f"Volume maior que o máximo: {lot_size} > {symbol_info.volume_max}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Erro na validação de parâmetros: {e}")
            return False
    
    def _create_order_request(self, symbol: str, order_type: int, lot_size: float,
                             price: float, stop_loss: Optional[float] = None,
                             take_profit: Optional[float] = None,
                             comment: str = "TradingBot") -> dict:
        """Cria requisição de ordem."""
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot_size,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": self.magic_number,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": FILLING_FOK
        }
        
        # Adiciona SL/TP se especificados
        if stop_loss is not None:
            request["sl"] = stop_loss
        
        if take_profit is not None:
            request["tp"] = take_profit
        
        # Para ordens pendentes, muda a ação
        if order_type in [ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT,
                         ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP]:
            request["action"] = mt5.TRADE_ACTION_PENDING
        
        return request
    
    def _get_order_type_name(self, order_type: int) -> str:
        """Retorna nome do tipo de ordem."""
        type_names = {
            ORDER_TYPE_BUY: "BUY",
            ORDER_TYPE_SELL: "SELL",
            ORDER_TYPE_BUY_LIMIT: "BUY_LIMIT",
            ORDER_TYPE_SELL_LIMIT: "SELL_LIMIT",
            ORDER_TYPE_BUY_STOP: "BUY_STOP",
            ORDER_TYPE_SELL_STOP: "SELL_STOP"
        }
        return type_names.get(order_type, "UNKNOWN")
    
    def _simulate_order(self, symbol: str, order_type: int, lot_size: float,
                       price: Optional[float] = None, stop_loss: Optional[float] = None,
                       take_profit: Optional[float] = None, comment: str = "TradingBot") -> dict:
        """Simula execução de ordem para modo dry_run."""
        import random
        from datetime import datetime
        
        # Simula preço se não fornecido
        if price is None:
            price = 1.1000 + random.uniform(-0.01, 0.01)  # Preço simulado para EURUSD
        
        # Simula resultado de ordem bem-sucedida
        simulated_result = {
            'retcode': 10009,  # TRADE_RETCODE_DONE
            'order': random.randint(100000, 999999),  # Ticket simulado
            'deal': random.randint(100000, 999999),   # Deal simulado
            'volume': lot_size,
            'price': price,
            'comment': f"SIMULATED: {comment}",
            'request_id': random.randint(1, 1000),
            'retcode_external': 0
        }
        
        logger.info(f"[DRY_RUN] Ordem simulada: {symbol} {self._get_order_type_name(order_type)} "
                   f"{lot_size} lotes a {price} (Ticket: {simulated_result['order']})")
        
        return type('SimulatedResult', (), simulated_result)()
    
    def _validate_basic_params(self, symbol: str, order_type: int, lot_size: float) -> bool:
        """Validações básicas sem MT5 para modo dry_run."""
        try:
            # Verifica tipo de ordem
            valid_types = [ORDER_TYPE_BUY, ORDER_TYPE_SELL, ORDER_TYPE_BUY_LIMIT,
                          ORDER_TYPE_SELL_LIMIT, ORDER_TYPE_BUY_STOP, ORDER_TYPE_SELL_STOP]
            if order_type not in valid_types:
                logger.error(f"Tipo de ordem inválido: {order_type}")
                return False
            
            # Verifica tamanho do lote
            if lot_size <= 0:
                logger.error(f"Tamanho de lote inválido: {lot_size}")
                return False
            
            # Verifica símbolo básico
            if not symbol or len(symbol) < 3:
                logger.error(f"Símbolo inválido: {symbol}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Erro na validação básica: {e}")
            return False
     
    def place_order(self, symbol: str, order_type: str, lot_size: float, 
                   price: Optional[float] = None, stop_loss: Optional[float] = None,
                   take_profit: Optional[float] = None) -> Dict[str, Any]:
        """
        Coloca uma ordem no mercado.
        
        Args:
            symbol: Símbolo para negociar
            order_type: Tipo de ordem ('buy', 'sell', 'buy_limit', 'sell_limit', etc.)
            lot_size: Tamanho do lote
            price: Preço da ordem (None para ordens de mercado)
            stop_loss: Nível de stop loss
            take_profit: Nível de take profit
            
        Returns:
            Dict com resultado da ordem
        """
        try:
            # Mapeia string para constante MT5
            order_type_map = {
                'buy': ORDER_TYPE_BUY,
                'sell': ORDER_TYPE_SELL,
                'buy_limit': ORDER_TYPE_BUY_LIMIT,
                'sell_limit': ORDER_TYPE_SELL_LIMIT,
                'buy_stop': ORDER_TYPE_BUY_STOP,
                'sell_stop': ORDER_TYPE_SELL_STOP
            }
            
            mt5_order_type = order_type_map.get(order_type.lower())
            if mt5_order_type is None:
                logger.error(f"Tipo de ordem inválido: {order_type}")
                return {'success': False, 'error': f'Tipo de ordem inválido: {order_type}'}
            
            # Para ordens de mercado, usa send_order
            if mt5_order_type in [ORDER_TYPE_BUY, ORDER_TYPE_SELL]:
                result = self.send_order(symbol, mt5_order_type, lot_size, 
                                       stop_loss=stop_loss, take_profit=take_profit)
                if result:
                    return {'success': True, 'ticket': getattr(result, 'order', 'SIMULATED')}
                else:
                    return {'success': False, 'error': 'Falha ao enviar ordem'}
            
            # Para ordens pendentes, usa send_pending_order
            else:
                if price is None:
                    logger.error("Preço é obrigatório para ordens pendentes")
                    return {'success': False, 'error': 'Preço é obrigatório para ordens pendentes'}
                result = self.send_pending_order(symbol, mt5_order_type, lot_size, price,
                                               stop_loss=stop_loss, take_profit=take_profit)
                if result:
                    return {'success': True, 'ticket': getattr(result, 'order', 'SIMULATED')}
                else:
                    return {'success': False, 'error': 'Falha ao enviar ordem pendente'}
                
        except Exception as e:
            logger.error(f"Erro ao colocar ordem: {e}")
            return {'success': False, 'error': str(e)}
    
    def get_order_statistics(self) -> dict:
        """
        Retorna estatísticas das ordens do bot.
        
        Returns:
            Dict com estatísticas
        """
        try:
            positions = self.get_positions()
            pending_orders = self.get_pending_orders()
            
            total_volume = sum(pos.volume for pos in positions)
            total_profit = sum(pos.profit for pos in positions)
            
            buy_positions = [pos for pos in positions if pos.type == mt5.POSITION_TYPE_BUY]
            sell_positions = [pos for pos in positions if pos.type == mt5.POSITION_TYPE_SELL]
            
            return {
                'total_positions': len(positions),
                'buy_positions': len(buy_positions),
                'sell_positions': len(sell_positions),
                'pending_orders': len(pending_orders),
                'total_volume': total_volume,
                'total_profit': total_profit,
                'avg_profit_per_position': total_profit / max(len(positions), 1)
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter estatísticas: {e}")
            return {}


if __name__ == "__main__":
    """Teste básico do OrderManager quando executado diretamente."""
    print("=== Teste do OrderManager ===")
    
    # Criar instância em modo de simulação
    order_manager = OrderManager(dry_run=True)
    print(f"OrderManager criado com sucesso em modo simulação: {order_manager.dry_run}")
    
    # Testar validação de parâmetros
    is_valid = order_manager._validate_basic_params("EURUSD", ORDER_TYPE_BUY, 0.1)
    print(f"Validação de parâmetros básicos: {'✓' if is_valid else '✗'}")
    
    # Testar simulação de ordem
    result = order_manager._simulate_order("EURUSD", ORDER_TYPE_BUY, 0.1, price=1.1000)
    print(f"Simulação de ordem: {'✓' if result else '✗'}")
    
    print("=== Teste concluído com sucesso! ===")