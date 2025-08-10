import smtplib
import pandas as pd
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import logging
import pandas as pd
from functools import wraps
import sys
import os

# Importações relativas à nova estrutura de pastas
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import CONFIG

logger = logging.getLogger(__name__)

def send_email_alert(subject: str, body: str, recipient_email: str = None):
    # Se recipient_email não for fornecido, usar o padrão da configuração
    if recipient_email is None:
        recipient_email = CONFIG['EMAIL_CONFIG']['receiver']
    
    msg = MIMEMultipart()
    msg['From'] = CONFIG['EMAIL_CONFIG']['sender']
    msg['To'] = recipient_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        with smtplib.SMTP(CONFIG['EMAIL_CONFIG']['smtp_server'], CONFIG['EMAIL_CONFIG']['smtp_port']) as server:
            server.starttls()
            server.login(CONFIG['EMAIL_CONFIG']['sender'], CONFIG['EMAIL_CONFIG']['password'])
            server.send_message(msg)
        logger.info(f"Alerta de e-mail enviado para {recipient_email}: {subject}")
    except Exception as e:
        logger.error(f"Falha ao enviar e-mail: {e}")

def retry_operation(operation=None, max_retries=3, delay=5, expected_errors=None, session=None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal session
            # Se a sessão não for passada no decorador, tente obtê-la dos argumentos da função
            if session is None and 'session' in kwargs:
                session = kwargs['session']

            retries = 0
            while retries < max_retries:
                try:
                    result = func(*args, **kwargs)
                    if session:
                        session.commit()
                        logger.debug(f"Sessão commitada com sucesso pela retry_operation para '{func.__name__}'.")
                    return result, None
                except Exception as e:
                    error_message = str(e)
                    if session:
                        try:
                            session.rollback()
                            logger.warning(f"Sessão revertida (rollback) devido a erro em '{func.__name__}': {e}")
                        except Exception as rb_exc:
                            logger.error(f"Falha crítica ao tentar reverter (rollback) a sessão em '{func.__name__}': {rb_exc}", exc_info=True)

                    # Verificar se é um erro que não deve ser tentado novamente
                    non_retryable_errors = [
                        "order failed - null result", 
                        "market closed", 
                        "symbol not available", 
                        "symbol not visible",
                        "MT5 terminal not connected"
                    ]
                    
                    if any(err in error_message for err in non_retryable_errors):
                        logger.error(f"Erro não recuperável na operação '{func.__name__}': {e}. Não tentando novamente.")
                        return None, str(e)

                    if expected_errors and any(err in error_message for err in expected_errors):
                        retries += 1
                        logger.warning(f"Operação '{func.__name__}' falhou com erro esperado. Tentativa {retries}/{max_retries}. Erro: {e}")
                        if retries >= max_retries:
                            logger.error(f"A operação '{func.__name__}' falhou após {max_retries} tentativas com erro esperado.")
                            return None, str(e) # Retornar None e o erro
                        time.sleep(delay)
                    else:
                        logger.error(f"Erro inesperado na operação '{func.__name__}': {e}", exc_info=True)
                        return None, str(e) # Retornar None e o erro

            final_error_message = f"A operação '{func.__name__}' falhou após {max_retries} tentativas."
            logger.error(final_error_message)
            send_email_alert(
                subject="Falha Crítica na Operação do Robô",
                body=final_error_message
            )
            return None, final_error_message


        return wrapper

    if callable(operation):
        return decorator(operation)
    return decorator

def calculate_strategy_signals(df: pd.DataFrame, params: dict) -> dict:
    signals = {}
    try:
        rsi = df['rsi'].iloc[-1]
        signals['rsi'] = 1 if rsi < params['rsi_oversold'] else -1 if rsi > params['rsi_overbought'] else 0
        macd = df['macd'].iloc[-1]
        macd_signal = df['macd_signal'].iloc[-1]
        signals['macd'] = 1 if macd > macd_signal else -1 if macd < macd_signal else 0
        ma_short = df['close'].rolling(window=10).mean().iloc[-1]
        ma_long = df['close'].rolling(window=50).mean().iloc[-1]
        signals['ma'] = 1 if ma_short > ma_long else -1 if ma_short < ma_long else 0
        bb_upper = df['close'].rolling(window=20).mean().iloc[-1] + 2 * df['close'].rolling(window=20).std().iloc[-1]
        bb_lower = df['close'].rolling(window=20).mean().iloc[-1] - 2 * df['close'].rolling(window=20).std().iloc[-1]
        signals['bb'] = 1 if df['close'].iloc[-1] < bb_lower else -1 if df['close'].iloc[-1] > bb_upper else 0
        signals['adx'] = 1 if df['adx'].iloc[-1] > params['adx_threshold'] else 0
        signals['stoch_rsi'] = 1 if df['stoch_rsi'].iloc[-1] < params['stoch_rsi_oversold'] else -1 if df['stoch_rsi'].iloc[-1] > params['stoch_rsi_overbought'] else 0
    except Exception as e:
        logger.error(f"Erro ao calcular sinais de estratégia: {e}")
        signals = {key: 0 for key in ['rsi', 'macd', 'ma', 'bb', 'adx', 'stoch_rsi']}
    return signals

def calculate_order_parameters(symbol, action, current_price, sl_pips, tp_pips, pip_value, tick_size, min_stop_distance):
    """
    Calcula e valida os parâmetros de Stop Loss e Take Profit para uma ordem.

    Retorna uma tupla (adjusted_sl, adjusted_tp) ou (None, None) se inválido.
    """
    if sl_pips <= 0 or tp_pips <= 0:
        logger.error(f"SL pips ({sl_pips}) ou TP pips ({tp_pips}) inválido.")
        return None, None

    sl_distance = sl_pips * pip_value
    tp_distance = tp_pips * pip_value

    if action == "buy":
        sl = current_price - sl_distance
        tp = current_price + tp_distance
    else:  # sell
        sl = current_price + sl_distance
        tp = current_price - tp_distance

    # Validação de distância mínima
    if abs(current_price - sl) < min_stop_distance:
        logger.warning(f"Distância do SL ({abs(current_price - sl):.5f}) é menor que a mínima permitida ({min_stop_distance:.5f}). Ajustando.")
        if action == "buy":
            sl = current_price - min_stop_distance
        else:
            sl = current_price + min_stop_distance

    if abs(current_price - tp) < min_stop_distance:
        logger.warning(f"Distância do TP ({abs(current_price - tp):.5f}) é menor que a mínima permitida ({min_stop_distance:.5f}). Ajustando.")
        if action == "buy":
            tp = current_price + min_stop_distance
        else:
            tp = current_price - min_stop_distance

    # Alinhamento ao tick size
    adjusted_sl = round(sl / tick_size) * tick_size
    adjusted_tp = round(tp / tick_size) * tick_size

    # Validação final pós-ajuste
    if action == "buy":
        if adjusted_sl >= current_price or adjusted_tp <= current_price:
            logger.error(f"SL/TP inválido para COMPRA após ajuste: SL={adjusted_sl:.5f}, TP={adjusted_tp:.5f}, Preço={current_price:.5f}")
            return None, None
    else:  # sell
        if adjusted_sl <= current_price or adjusted_tp >= current_price:
            logger.error(f"SL/TP inválido para VENDA após ajuste: SL={adjusted_sl:.5f}, TP={adjusted_tp:.5f}, Preço={current_price:.5f}")
            return None, None

    return adjusted_sl, adjusted_tp