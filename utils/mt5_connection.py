"""Gerenciamento de conexão com MetaTrader 5."""

import logging
import MetaTrader5 as mt5
from typing import Optional, Dict, Any, List
from datetime import datetime
import time
from functools import wraps

logger = logging.getLogger(__name__)

class MT5ConnectionError(Exception):
    """Exceção para erros de conexão MT5."""
    pass

class MT5Connection:
    """
    Classe para gerenciar conexão com MetaTrader 5.
    """
    
    def __init__(self):
        self._connected = False
        self._account_info = None
        self._terminal_info = None
        self._last_error = None
        
    @property
    def connected(self) -> bool:
        """Verifica se está conectado."""
        return self._connected and mt5.terminal_info() is not None
    
    def connect(self, login: Optional[int] = None, 
               password: Optional[str] = None, 
               server: Optional[str] = None,
               path: Optional[str] = None,
               timeout: int = 60000) -> bool:
        """
        Conecta ao MetaTrader 5.
        
        Args:
            login: Login da conta
            password: Senha da conta
            server: Servidor
            path: Caminho do terminal MT5
            timeout: Timeout em milissegundos
            
        Returns:
            True se conectou com sucesso
        """
        try:
            # Inicializa MT5
            if path:
                if not mt5.initialize(path=path, login=login, password=password, 
                                    server=server, timeout=timeout):
                    self._last_error = mt5.last_error()
                    logger.error(f"Falha ao inicializar MT5 com path: {self._last_error}")
                    return False
            else:
                if not mt5.initialize(login=login, password=password, 
                                    server=server, timeout=timeout):
                    self._last_error = mt5.last_error()
                    logger.error(f"Falha ao inicializar MT5: {self._last_error}")
                    return False
            
            # Verifica informações da conta
            account_info = mt5.account_info()
            if account_info is None:
                self._last_error = mt5.last_error()
                logger.error(f"Falha ao obter informações da conta: {self._last_error}")
                self.disconnect()
                return False
            
            # Verifica informações do terminal
            terminal_info = mt5.terminal_info()
            if terminal_info is None:
                self._last_error = mt5.last_error()
                logger.error(f"Falha ao obter informações do terminal: {self._last_error}")
                self.disconnect()
                return False
            
            self._connected = True
            self._account_info = account_info
            self._terminal_info = terminal_info
            
            logger.info(f"Conectado ao MT5 - Conta: {account_info.login}, "
                       f"Servidor: {account_info.server}, "
                       f"Saldo: {account_info.balance}")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao conectar MT5: {e}")
            self._last_error = str(e)
            return False
    
    def disconnect(self) -> None:
        """
        Desconecta do MetaTrader 5.
        """
        try:
            if self._connected:
                mt5.shutdown()
                self._connected = False
                self._account_info = None
                self._terminal_info = None
                logger.info("Desconectado do MT5")
        except Exception as e:
            logger.error(f"Erro ao desconectar MT5: {e}")
    
    def reconnect(self, max_attempts: int = 3, delay: float = 5.0) -> bool:
        """
        Tenta reconectar ao MT5.
        
        Args:
            max_attempts: Número máximo de tentativas
            delay: Delay entre tentativas
            
        Returns:
            True se reconectou com sucesso
        """
        logger.info("Tentando reconectar ao MT5...")
        
        for attempt in range(max_attempts):
            try:
                # Desconecta primeiro
                self.disconnect()
                time.sleep(1)
                
                # Tenta conectar novamente
                if self.connect():
                    logger.info(f"Reconectado ao MT5 na tentativa {attempt + 1}")
                    return True
                
                if attempt < max_attempts - 1:
                    logger.warning(f"Tentativa {attempt + 1} falhou, tentando novamente em {delay}s")
                    time.sleep(delay)
                    
            except Exception as e:
                logger.error(f"Erro na tentativa de reconexão {attempt + 1}: {e}")
                if attempt < max_attempts - 1:
                    time.sleep(delay)
        
        logger.error(f"Falha ao reconectar após {max_attempts} tentativas")
        return False
    
    def check_connection(self) -> bool:
        """
        Verifica se a conexão está ativa.
        
        Returns:
            True se conexão está ativa
        """
        try:
            if not self._connected:
                return False
            
            # Testa com uma operação simples
            terminal_info = mt5.terminal_info()
            if terminal_info is None:
                self._connected = False
                return False
            
            account_info = mt5.account_info()
            if account_info is None:
                self._connected = False
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao verificar conexão: {e}")
            self._connected = False
            return False
    
    def get_account_info(self) -> Optional[Dict[str, Any]]:
        """
        Obtém informações da conta.
        
        Returns:
            Dicionário com informações da conta ou None
        """
        try:
            if not self.connected:
                return None
            
            account_info = mt5.account_info()
            if account_info is None:
                return None
            
            return {
                'login': account_info.login,
                'trade_mode': account_info.trade_mode,
                'leverage': account_info.leverage,
                'limit_orders': account_info.limit_orders,
                'margin_so_mode': account_info.margin_so_mode,
                'trade_allowed': account_info.trade_allowed,
                'trade_expert': account_info.trade_expert,
                'margin_mode': account_info.margin_mode,
                'currency_digits': account_info.currency_digits,
                'fifo_close': account_info.fifo_close,
                'balance': account_info.balance,
                'credit': account_info.credit,
                'profit': account_info.profit,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'margin_free': account_info.margin_free,
                'margin_level': account_info.margin_level,
                'margin_so_call': account_info.margin_so_call,
                'margin_so_so': account_info.margin_so_so,
                'margin_initial': account_info.margin_initial,
                'margin_maintenance': account_info.margin_maintenance,
                'assets': account_info.assets,
                'liabilities': account_info.liabilities,
                'commission_blocked': account_info.commission_blocked,
                'name': account_info.name,
                'server': account_info.server,
                'currency': account_info.currency,
                'company': account_info.company
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter informações da conta: {e}")
            return None
    
    def get_terminal_info(self) -> Optional[Dict[str, Any]]:
        """
        Obtém informações do terminal.
        
        Returns:
            Dicionário com informações do terminal ou None
        """
        try:
            if not self.connected:
                return None
            
            terminal_info = mt5.terminal_info()
            if terminal_info is None:
                return None
            
            return {
                'community_account': terminal_info.community_account,
                'community_connection': terminal_info.community_connection,
                'connected': terminal_info.connected,
                'dlls_allowed': terminal_info.dlls_allowed,
                'trade_allowed': terminal_info.trade_allowed,
                'tradeapi_disabled': terminal_info.tradeapi_disabled,
                'email_enabled': terminal_info.email_enabled,
                'ftp_enabled': terminal_info.ftp_enabled,
                'notifications_enabled': terminal_info.notifications_enabled,
                'mqid': terminal_info.mqid,
                'build': terminal_info.build,
                'maxbars': terminal_info.maxbars,
                'codepage': terminal_info.codepage,
                'ping_last': terminal_info.ping_last,
                'community_balance': terminal_info.community_balance,
                'retransmission': terminal_info.retransmission,
                'company': terminal_info.company,
                'name': terminal_info.name,
                'language': terminal_info.language,
                'path': terminal_info.path,
                'data_path': terminal_info.data_path,
                'commondata_path': terminal_info.commondata_path
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter informações do terminal: {e}")
            return None
    
    def get_symbols(self) -> List[str]:
        """
        Obtém lista de símbolos disponíveis.
        
        Returns:
            Lista de símbolos
        """
        try:
            if not self.connected:
                return []
            
            symbols = mt5.symbols_get()
            if symbols is None:
                return []
            
            return [symbol.name for symbol in symbols]
            
        except Exception as e:
            logger.error(f"Erro ao obter símbolos: {e}")
            return []
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Obtém informações de um símbolo.
        
        Args:
            symbol: Nome do símbolo
            
        Returns:
            Dicionário com informações do símbolo ou None
        """
        try:
            if not self.connected:
                return None
            
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return None
            
            return {
                'custom': symbol_info.custom,
                'chart_mode': symbol_info.chart_mode,
                'select': symbol_info.select,
                'visible': symbol_info.visible,
                'session_deals': symbol_info.session_deals,
                'session_buy_orders': symbol_info.session_buy_orders,
                'session_sell_orders': symbol_info.session_sell_orders,
                'volume': symbol_info.volume,
                'volumehigh': symbol_info.volumehigh,
                'volumelow': symbol_info.volumelow,
                'time': symbol_info.time,
                'digits': symbol_info.digits,
                'spread': symbol_info.spread,
                'spread_float': symbol_info.spread_float,
                'ticks_bookdepth': symbol_info.ticks_bookdepth,
                'trade_calc_mode': symbol_info.trade_calc_mode,
                'trade_mode': symbol_info.trade_mode,
                'start_time': symbol_info.start_time,
                'expiration_time': symbol_info.expiration_time,
                'trade_stops_level': symbol_info.trade_stops_level,
                'trade_freeze_level': symbol_info.trade_freeze_level,
                'trade_exemode': symbol_info.trade_exemode,
                'swap_mode': symbol_info.swap_mode,
                'swap_rollover3days': symbol_info.swap_rollover3days,
                'margin_hedged_use_leg': symbol_info.margin_hedged_use_leg,
                'expiration_mode': symbol_info.expiration_mode,
                'filling_mode': symbol_info.filling_mode,
                'order_mode': symbol_info.order_mode,
                'order_gtc_mode': symbol_info.order_gtc_mode,
                'option_mode': symbol_info.option_mode,
                'option_right': symbol_info.option_right,
                'bid': symbol_info.bid,
                'bidhigh': symbol_info.bidhigh,
                'bidlow': symbol_info.bidlow,
                'ask': symbol_info.ask,
                'askhigh': symbol_info.askhigh,
                'asklow': symbol_info.asklow,
                'last': symbol_info.last,
                'lasthigh': symbol_info.lasthigh,
                'lastlow': symbol_info.lastlow,
                'volume_real': symbol_info.volume_real,
                'volumehigh_real': symbol_info.volumehigh_real,
                'volumelow_real': symbol_info.volumelow_real,
                'option_strike': symbol_info.option_strike,
                'point': symbol_info.point,
                'trade_tick_value': symbol_info.trade_tick_value,
                'trade_tick_value_profit': symbol_info.trade_tick_value_profit,
                'trade_tick_value_loss': symbol_info.trade_tick_value_loss,
                'trade_tick_size': symbol_info.trade_tick_size,
                'trade_contract_size': symbol_info.trade_contract_size,
                'trade_accrued_interest': symbol_info.trade_accrued_interest,
                'trade_face_value': symbol_info.trade_face_value,
                'trade_liquidity_rate': symbol_info.trade_liquidity_rate,
                'volume_min': symbol_info.volume_min,
                'volume_max': symbol_info.volume_max,
                'volume_step': symbol_info.volume_step,
                'volume_limit': symbol_info.volume_limit,
                'swap_long': symbol_info.swap_long,
                'swap_short': symbol_info.swap_short,
                'margin_initial': symbol_info.margin_initial,
                'margin_maintenance': symbol_info.margin_maintenance,
                'session_volume': symbol_info.session_volume,
                'session_turnover': symbol_info.session_turnover,
                'session_interest': symbol_info.session_interest,
                'session_buy_orders_volume': symbol_info.session_buy_orders_volume,
                'session_sell_orders_volume': symbol_info.session_sell_orders_volume,
                'session_open': symbol_info.session_open,
                'session_close': symbol_info.session_close,
                'session_aw': symbol_info.session_aw,
                'session_price_settlement': symbol_info.session_price_settlement,
                'session_price_limit_min': symbol_info.session_price_limit_min,
                'session_price_limit_max': symbol_info.session_price_limit_max,
                'margin_hedged': symbol_info.margin_hedged,
                'price_change': symbol_info.price_change,
                'price_volatility': symbol_info.price_volatility,
                'price_theoretical': symbol_info.price_theoretical,
                'price_greeks_delta': symbol_info.price_greeks_delta,
                'price_greeks_theta': symbol_info.price_greeks_theta,
                'price_greeks_gamma': symbol_info.price_greeks_gamma,
                'price_greeks_vega': symbol_info.price_greeks_vega,
                'price_greeks_rho': symbol_info.price_greeks_rho,
                'price_greeks_omega': symbol_info.price_greeks_omega,
                'price_sensitivity': symbol_info.price_sensitivity,
                'basis': symbol_info.basis,
                'category': symbol_info.category,
                'currency_base': symbol_info.currency_base,
                'currency_profit': symbol_info.currency_profit,
                'currency_margin': symbol_info.currency_margin,
                'bank': symbol_info.bank,
                'description': symbol_info.description,
                'exchange': symbol_info.exchange,
                'formula': symbol_info.formula,
                'isin': symbol_info.isin,
                'name': symbol_info.name,
                'page': symbol_info.page,
                'path': symbol_info.path
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter informações do símbolo {symbol}: {e}")
            return None
    
    def get_last_error(self) -> Optional[str]:
        """
        Obtém último erro.
        
        Returns:
            Descrição do último erro ou None
        """
        return self._last_error
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()

# Instância global
_mt5_connection = None

def get_mt5_connection() -> MT5Connection:
    """
    Obtém instância global da conexão MT5.
    
    Returns:
        Instância da conexão MT5
    """
    global _mt5_connection
    if _mt5_connection is None:
        _mt5_connection = MT5Connection()
    return _mt5_connection

def ensure_connection(func):
    """
    Decorator para garantir conexão MT5.
    
    Args:
        func: Função a ser decorada
        
    Returns:
        Função decorada
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        connection = get_mt5_connection()
        
        if not connection.check_connection():
            logger.warning("Conexão MT5 perdida, tentando reconectar...")
            if not connection.reconnect():
                raise MT5ConnectionError("Falha ao reconectar ao MT5")
        
        return func(*args, **kwargs)
    
    return wrapper

def initialize_mt5(login: Optional[int] = None,
                  password: Optional[str] = None,
                  server: Optional[str] = None,
                  path: Optional[str] = None) -> bool:
    """
    Inicializa conexão MT5.
    
    Args:
        login: Login da conta
        password: Senha da conta
        server: Servidor
        path: Caminho do terminal
        
    Returns:
        True se inicializou com sucesso
    """
    connection = get_mt5_connection()
    return connection.connect(login=login, password=password, 
                            server=server, path=path)

def shutdown_mt5() -> None:
    """
    Encerra conexão MT5.
    """
    global _mt5_connection
    if _mt5_connection:
        _mt5_connection.disconnect()
        _mt5_connection = None

def is_mt5_connected() -> bool:
    """
    Verifica se MT5 está conectado.
    
    Returns:
        True se conectado
    """
    connection = get_mt5_connection()
    return connection.connected