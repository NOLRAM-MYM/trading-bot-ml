#!/usr/bin/env python3
"""Arquivo principal para executar o bot de trading."""

import sys
import os
import signal
import argparse
from pathlib import Path

# Adiciona o diretório raiz ao path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Imports do projeto
from config.settings import load_settings
from utils.logging_config import init_logging
from utils.mt5_connection import initialize_mt5, shutdown_mt5
from database.operations import initialize_database
from trading.bot import TradingBot
from monitoring.system_monitor import SystemMonitor
from monitoring.alert_system import alert_system, alert_info, alert_critical, AlertType
from monitoring.dashboard import dashboard

def setup_signal_handlers(bot: TradingBot, system_monitor: SystemMonitor = None):
    """
    Configura handlers para sinais do sistema.
    
    Args:
        bot: Instância do bot de trading
        system_monitor: Monitor do sistema
    """
    def signal_handler(signum, frame):
        print(f"\nRecebido sinal {signum}. Encerrando bot...")
        
        # Alerta de encerramento
        alert_info(
            "Sistema Encerrando",
            f"Bot sendo encerrado por sinal {signum}",
            AlertType.SYSTEM
        )
        
        # Para componentes
        if system_monitor:
            system_monitor.stop_monitoring()
        
        dashboard.stop()
        bot.stop()
        shutdown_mt5()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

def parse_arguments():
    """
    Analisa argumentos da linha de comando.
    
    Returns:
        Argumentos parseados
    """
    parser = argparse.ArgumentParser(
        description="Bot de Trading Automatizado com Machine Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python main.py                          # Executa com configurações padrão
  python main.py --config custom.env      # Usa arquivo de configuração personalizado
  python main.py --log-level DEBUG        # Define nível de log
  python main.py --symbols EURUSD GBPUSD  # Define símbolos específicos
  python main.py --dry-run                # Executa em modo simulação
  python main.py --train-models           # Treina modelos antes de iniciar
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='.env',
        help='Arquivo de configuração (padrão: .env)'
    )
    
    parser.add_argument(
        '--log-level', '-l',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        default='INFO',
        help='Nível de log (padrão: INFO)'
    )
    
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs',
        help='Diretório para arquivos de log (padrão: logs)'
    )
    
    parser.add_argument(
        '--symbols', '-s',
        nargs='+',
        help='Símbolos para trading - ex: EURUSD GBPUSD'
    )
    
    parser.add_argument(
        '--dry-run', '-d',
        action='store_true',
        help='Executa em modo simulação (sem trades reais)'
    )
    
    parser.add_argument(
        '--train-models', '-t',
        action='store_true',
        help='Treina modelos de ML antes de iniciar'
    )
    
    parser.add_argument(
        '--optimize-params', '-o',
        action='store_true',
        help='Otimiza parâmetros de estratégia antes de iniciar'
    )
    
    parser.add_argument(
        '--backtest-days',
        type=int,
        help='Número de dias para backtest inicial'
    )
    
    parser.add_argument(
        '--risk-percent',
        type=float,
        help='Percentual de risco por trade - ex: 0.02 para 2%%'
    )
    
    parser.add_argument(
        '--max-positions',
        type=int,
        help='Número máximo de posições simultâneas'
    )
    
    parser.add_argument(
        '--dashboard-port',
        type=int,
        default=5000,
        help='Porta para o dashboard web (padrão: 5000)'
    )
    
    parser.add_argument(
        '--no-dashboard',
        action='store_true',
        help='Desabilita o dashboard web'
    )
    
    parser.add_argument(
        '--monitoring-interval',
        type=int,
        default=30,
        help='Intervalo de monitoramento em segundos (padrão: 30)'
    )
    
    parser.add_argument(
        '--version', '-v',
        action='version',
        version='Trading Bot v1.0.0'
    )
    
    return parser.parse_args()

def validate_environment():
    """
    Valida o ambiente de execução.
    
    Returns:
        True se ambiente é válido
    """
    import logging
    logger = logging.getLogger(__name__)
    
    # Verifica se está no Windows (necessário para MT5)
    if os.name != 'nt':
        logger.error("Este bot requer Windows para funcionar com MetaTrader 5")
        return False
    
    # Verifica se MetaTrader 5 está disponível
    try:
        import MetaTrader5 as mt5
        logger.info("MetaTrader 5 disponível")
    except ImportError:
        logger.error("MetaTrader 5 não está instalado. Instale com: pip install MetaTrader5")
        return False
    
    # Verifica dependências críticas
    critical_modules = [
        'pandas', 'numpy', 'sklearn', 'tensorflow',
        'sqlalchemy', 'dotenv', 'pandas_ta'
    ]
    
    missing_modules = []
    for module in critical_modules:
        try:
            __import__(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        logger.error(f"Módulos faltando: {', '.join(missing_modules)}")
        logger.error("Instale com: pip install -r requirements.txt")
        return False
    
    logger.info("Ambiente validado com sucesso")
    return True

def main():
    """
    Função principal.
    """
    # Analisa argumentos
    args = parse_arguments()
    
    # Configura logging
    logger = init_logging({
        'log_level': args.log_level,
        'log_dir': args.log_dir,
        'console_output': True,
        'file_output': True
    })
    
    logger.info("=" * 60)
    logger.info("INICIANDO BOT DE TRADING AUTOMATIZADO")
    logger.info("=" * 60)
    
    try:
        # Valida ambiente
        if not validate_environment():
            logger.error("Falha na validação do ambiente")
            return 1
        
        # Carrega configurações
        logger.info(f"Carregando configurações de: {args.config}")
        settings = load_settings(args.config)
        
        if not settings:
            logger.error("Falha ao carregar configurações")
            return 1
        
        # Sobrescreve configurações com argumentos da linha de comando
        if args.symbols:
            settings['SYMBOLS'] = args.symbols
        if args.dry_run:
            settings['DRY_RUN'] = True
        if args.risk_percent:
            settings['RISK_PERCENT'] = args.risk_percent
        if args.max_positions:
            settings['MAX_POSITIONS'] = args.max_positions
        
        logger.info(f"Configurações carregadas: {len(settings)} parâmetros")
        
        # Inicializa banco de dados
        logger.info("Inicializando banco de dados...")
        if not initialize_database():
            logger.error("Falha ao inicializar banco de dados")
            return 1
        
        # Inicializa conexão MT5
        logger.info("Conectando ao MetaTrader 5...")
        mt5_success = initialize_mt5(
            login=settings.get('MT5_LOGIN'),
            password=settings.get('MT5_PASSWORD'),
            server=settings.get('MT5_SERVER'),
            path=settings.get('MT5_PATH')
        )
        
        if not mt5_success:
            logger.error("Falha ao conectar ao MetaTrader 5")
            return 1
        
        # Inicializa sistema de monitoramento
        logger.info("Inicializando sistema de monitoramento...")
        system_monitor = SystemMonitor()
        
        # Alerta de inicialização
        alert_info(
            "Sistema Iniciando",
            "Bot de trading sendo inicializado",
            AlertType.SYSTEM,
            {
                'symbols': settings.get('SYMBOLS', []),
                'dry_run': settings.get('DRY_RUN', False),
                'risk_percent': settings.get('RISK_PERCENT', 0.02)
            }
        )
        
        # Inicia monitoramento
        system_monitor.start_monitoring()
        
        # Inicializa dashboard se habilitado
        if not args.no_dashboard:
            logger.info(f"Inicializando dashboard na porta {args.dashboard_port}...")
            dashboard.port = args.dashboard_port
            dashboard.create_html_template()
            
            # Inicia dashboard em thread separada
            import threading
            dashboard_thread = threading.Thread(
                target=dashboard.start,
                kwargs={'debug': False},
                daemon=True
            )
            dashboard_thread.start()
            
            logger.info(f"Dashboard disponível em: http://localhost:{args.dashboard_port}")
        
        # Cria instância do bot
        logger.info("Inicializando bot de trading...")
        symbols = settings.get('SYMBOLS', ['EURUSD', 'GBPUSD'])
        bot = TradingBot(symbols=symbols)
        
        # Inicializa componentes do bot
        if not bot.initialize():
            logger.error("Falha ao inicializar componentes do bot")
            alert_critical(
                "Falha na Inicialização",
                "Componentes do bot falharam ao inicializar",
                AlertType.SYSTEM
            )
            return 1
        
        # Configura handlers de sinal
        setup_signal_handlers(bot, system_monitor)
        
        # Treina modelos se solicitado
        if args.train_models:
            logger.info("Treinando modelos de Machine Learning...")
            bot.train_models()
        
        # Otimiza parâmetros se solicitado
        if args.optimize_params:
            logger.info("Otimizando parâmetros de estratégia...")
            bot.optimize_parameters()
        
        # Executa backtest se solicitado
        if args.backtest_days:
            logger.info(f"Executando backtest para {args.backtest_days} dias...")
            results = bot.run_backtest(days=args.backtest_days)
            logger.info(f"Resultados do backtest: {results}")
        
        # Inicia o bot
        logger.info("Iniciando execução do bot...")
        logger.info(f"Modo: {'SIMULAÇÃO' if settings.get('DRY_RUN') else 'REAL'}")
        logger.info(f"Símbolos: {settings.get('SYMBOLS', [])}")
        logger.info(f"Risco por trade: {settings.get('RISK_PERCENT', 0.02) * 100:.1f}%")
        
        # Alerta de início de operação
        alert_info(
            "Bot Operacional",
            f"Bot iniciado em modo {'SIMULAÇÃO' if settings.get('DRY_RUN') else 'REAL'}",
            AlertType.TRADING,
            {
                'symbols': settings.get('SYMBOLS', []),
                'risk_percent': settings.get('RISK_PERCENT', 0.02) * 100
            }
        )
        
        # Executa o bot
        bot.run()
        
    except KeyboardInterrupt:
        logger.info("Interrompido pelo usuário")
        return 0
    except Exception as e:
        logger.error(f"Erro crítico: {e}", exc_info=True)
        return 1
    finally:
        # Cleanup
        logger.info("Encerrando bot...")
        try:
            if 'bot' in locals():
                bot.stop()
        except:
            pass
        
        try:
            if 'system_monitor' in locals():
                system_monitor.stop_monitoring()
        except:
            pass
        
        try:
            dashboard.stop()
        except:
            pass
        
        # Alerta de encerramento
        alert_info(
            "Sistema Encerrado",
            "Bot de trading foi encerrado com sucesso",
            AlertType.SYSTEM
        )
        
        shutdown_mt5()
        logger.info("Bot encerrado")
    
    return 0

if __name__ == "__main__":
    """
    Ponto de entrada do programa.
    """
    try:
        exit_code = main()
        sys.exit(exit_code)
    except SystemExit:
        # Permite que SystemExit (usado pelo argparse) passe normalmente
        raise
    except Exception as e:
        print(f"Erro fatal: {str(e)}")
        sys.exit(1)