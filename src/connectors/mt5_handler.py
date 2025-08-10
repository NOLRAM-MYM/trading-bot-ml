import MetaTrader5 as mt5
import logging
import time
import pandas as pd
import sys
import os

# Importações relativas à nova estrutura de pastas
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import CONFIG
from src.utils.utils import send_email_alert

logger = logging.getLogger(__name__)

def connect_mt5() -> bool:
    if not mt5.initialize():
        logger.error("Falha na inicialização do MetaTrader 5")
        return False
    if not mt5.terminal_info().trade_allowed:
        logger.error("AutoTrading desabilitado no terminal MT5")
        # A função de envio de e-mail será chamada do bot principal
        return False
    authorized = mt5.login(
        login=CONFIG["MT5_CREDENTIALS"]["login"],
        password=CONFIG["MT5_CREDENTIALS"]["password"],
        server=CONFIG["MT5_CREDENTIALS"]["server"]
    )
    if not authorized:
        logger.error("Falha no login do MetaTrader 5")
        mt5.shutdown()
        return False
    logger.info(f"Conectado ao MetaTrader 5: {mt5.account_info()._asdict()}")
    return True

def shutdown_mt5():
    """Encerra a conexão com o MetaTrader 5 de forma limpa."""
    logger.info("Encerrando conexão com o MetaTrader 5.")
    mt5.shutdown()

def reconnect_mt5(max_retries=5, delay=10):
    """Tenta reconectar ao MetaTrader 5 com várias tentativas."""
    for i in range(max_retries):
        logger.info(f"Tentativa de reconexão {i+1}/{max_retries}...")
        if connect_mt5():
            return True
        time.sleep(delay)
    logger.error("Falha ao reconectar ao MetaTrader 5 após várias tentativas.")
    send_email_alert("Falha Crítica de Conexão", "Não foi possível reconectar ao MetaTrader 5.")
    return False

def get_historical_data(symbol, timeframe, num_bars):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
    if rates is None or len(rates) == 0:
        logger.error(f"Falha ao obter dados históricos para {symbol}")
        return None
    return pd.DataFrame(rates)

def get_realtime_data(symbol):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        logger.error(f"Falha ao obter dados em tempo real para {symbol}")
        return None
    return tick

def place_order(symbol, order_type, volume, price=None, deviation=10):
    point = mt5.symbol_info(symbol).point
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": price if price is not None else (mt5.symbol_info_tick(symbol).ask if order_type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(symbol).bid),
        "deviation": deviation,
        "magic": 234000,
        "comment": "python script open",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(f"Falha ao enviar ordem: {result.comment}")
        return None
    return result

def close_position(position, deviation=10):
    order_type = mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    price = mt5.symbol_info_tick(position.symbol).bid if position.type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(position.symbol).ask
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": position.symbol,
        "volume": position.volume,
        "type": order_type,
        "position": position.ticket,
        "price": price,
        "deviation": deviation,
        "magic": 234000,
        "comment": "python script close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(f"Falha ao fechar posição: {result.comment}")
        return None
    return result

def check_open_positions(symbol):
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return []
    return positions