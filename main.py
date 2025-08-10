#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Bot de Trading com Aprendizado de Máquina

Este é o ponto de entrada principal para o bot de trading que utiliza
modelos LSTM e DQN para realizar operações automatizadas no mercado financeiro.
"""

import os
import sys
import logging
import multiprocessing
from multiprocessing import Process, Queue
import time

# Adiciona o diretório src ao path para importação dos módulos
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Importa os módulos do projeto
from src.utils.config import CONFIG
from src.trading.trading_bot import TradingBot, log_listener_process, log_queue, setup_main_logging
from src.connectors.mt5_handler import connect_mt5, shutdown_mt5
from src.utils.utils import send_email_alert


if __name__ == "__main__":
    """
    Ponto de entrada principal do bot de trading.
    
    Configura o ambiente, inicializa o bot e gerencia o ciclo de vida da aplicação.
    """
    try:
        # Configuração de multiprocessamento para Windows
        multiprocessing.freeze_support()
        
        # Inicia o processo de escuta de logs
        log_listener = Process(target=log_listener_process, args=(log_queue,))
        log_listener.start()
        
        # Configura o logging no processo principal
        setup_main_logging()
        logger = logging.getLogger(__name__)
        
        logger.info("Iniciando o Bot de Trading...")
        
        # ===== CONFIGURAÇÃO DOS SÍMBOLOS E PARÂMETROS =====
        # Símbolos para trading - adicione ou remova conforme necessário
        symbols = ["BTCUSD"]  # Principais: GOLD, BTCUSD, EURUSD, US30Cash, US100Cash
        
        # Preferência de timeframe
        timeframe_preference = "curto"  # Opções: "curto", "medio", "longo"
        
        # ===== INICIALIZAÇÃO E EXECUÇÃO DO BOT =====
        logger.info(f"Configurando bot para símbolos: {symbols}")
        logger.info(f"Timeframe preferencial: {timeframe_preference}")
        
        # Inicializa o bot de trading com os parâmetros configurados
        bot = TradingBot(
            symbols=symbols,
            timeframe_preference=timeframe_preference,
            account_balance=CONFIG["TRADING_CONFIG"]["ACCOUNT_BALANCE"],
            risk_per_trade=CONFIG["TRADING_CONFIG"]["RISK_PER_TRADE"],
            config=CONFIG
        )
        
        # Executa o bot
        logger.info("Iniciando execução do bot...")
        bot.run()
        
        sys.exit(0)
        
    except KeyboardInterrupt:
        logger.info("Bot interrompido pelo usuário")
        send_email_alert("Bot Interrompido", "O bot foi interrompido pelo usuário.")
        sys.exit(0)
        
    except Exception as e:
        logger.critical(f"Erro fatal na execução do bot: {e}", exc_info=True)
        send_email_alert("Erro Fatal no Bot de Trading", f"O bot foi encerrado devido a um erro crítico: {e}")
        sys.exit(1)
        
    finally:
        # ===== LIMPEZA E ENCERRAMENTO =====
        logger.info("Iniciando processo de encerramento...")
        
        # Encerra a conexão com o MT5
        try:
            shutdown_mt5()
            logger.info("Conexão MT5 encerrada com sucesso")
        except Exception as e:
            logger.error(f"Erro ao encerrar MT5: {e}")
        
        # Sinaliza para o processo de log encerrar
        try:
            log_queue.put(None)
            log_listener.join(timeout=5)
            
            # Força o encerramento se não terminar normalmente
            if log_listener.is_alive():
                logger.warning("Forçando encerramento do processo de log...")
                log_listener.terminate()
                log_listener.join()
                
            logger.info("Processo de log encerrado com sucesso")
        except Exception as e:
            logger.error(f"Erro ao encerrar processo de log: {e}")
        
        logger.info("Bot de trading encerrado completamente")
