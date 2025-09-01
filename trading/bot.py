"""Classe principal do bot de trading."""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import logging
import time
import threading
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from config.settings import (
    MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_PATH,
    TRADING_SYMBOLS, TRADING_START_HOUR, TRADING_END_HOUR,
    MAX_DRAWDOWN_PERCENT, RISK_PER_TRADE, DEFAULT_LOT_SIZE
)
from config.constants import (
    ORDER_TYPE_BUY, ORDER_TYPE_SELL, FILLING_FOK,
    TIMEFRAME_M15, ADX_THRESHOLD, MODEL_STATE_ACTIVE
)
from data.manager import DataManager
from data.indicators import calculate_indicators
from trading.orders import OrderManager
from trading.position_sizing import PositionSizer
from trading.risk_management import RiskManager
from ml.models import LSTMPredictor, ModelManager
from ml.trainer import ModelTrainer
from strategies.signals import SignalGenerator
from monitoring.trade_monitor import TradeMonitor
from utils.mt5_connection import MT5Connection
from utils.logging_config import setup_logging
from database.operations import (
    get_strategy_parameters, save_strategy_parameters,
    save_trade_history, get_model_generation
)

logger = logging.getLogger(__name__)

@dataclass
class TradingState:
    """Estado atual do trading."""
    is_trading_active: bool = False
    is_training_active: bool = False
    current_drawdown: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_profit: float = 0.0
    last_trade_time: Optional[datetime] = None
    last_training_time: Optional[datetime] = None
    positions_open: Dict[str, dict] = None
    training_results: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.positions_open is None:
            self.positions_open = {}
        if self.training_results is None:
            self.training_results = {}

class TradingBot:
    """Classe principal do bot de trading."""
    
    def __init__(self, symbols: List[str] = None, custom_params: Dict = None):
        """
        Inicializa o bot de trading.
        
        Args:
            symbols: Lista de símbolos para negociar
            custom_params: Parâmetros customizados
        """
        self.symbols = symbols or TRADING_SYMBOLS
        self.custom_params = custom_params or {}
        self.state = TradingState()
        self.timeframe = 'M15'  # Timeframe padrão
        
        # Componentes do sistema
        self.mt5_connection = None
        self.data_manager = None
        self.order_manager = None
        self.position_sizer = None
        self.risk_manager = None
        self.lstm_predictor = None
        self.signal_generator = None
        self.trade_monitor = None
        self.model_manager = None
        self.model_trainer = None
        
        # Parâmetros de estratégia
        self.strategy_params = {}
        
        # Threading e sincronização
        self._stop_event = threading.Event()
        self._training_thread = None
        self._trading_thread = None
        self._model_lock = threading.RLock()  # Para acesso seguro aos modelos
        self._config_lock = threading.RLock()  # Para acesso seguro às configurações
        self._last_training_check = datetime.now()
        
        # Configurações de ambiente
        self._env_config = {}
        self._last_config_validation = None
        self._config_validation_interval = 3600  # 1 hora em segundos
        self._validate_env_config()
        
        # Setup logging
        setup_logging()
        self._setup_separate_loggers()
        logger.info(f"TradingBot inicializado para símbolos: {self.symbols}")
    
    def initialize(self) -> bool:
        """
        Inicializa todos os componentes do bot.
        
        Returns:
            True se inicialização bem-sucedida
        """
        try:
            # Usa a conexão MT5 global existente
            from utils.mt5_connection import get_mt5_connection, is_mt5_connected
            
            if not is_mt5_connected():
                logger.error("MetaTrader 5 não está conectado")
                return False
                
            self.mt5_connection = get_mt5_connection()
            
            # Inicializa componentes
            self.data_manager = DataManager()
            self.order_manager = OrderManager(dry_run=self._env_config.get('DRY_RUN', False))
            self.position_sizer = PositionSizer()
            self.risk_manager = RiskManager()
            self.lstm_predictor = LSTMPredictor()
            self.signal_generator = SignalGenerator()
            self.trade_monitor = TradeMonitor()
            self.model_manager = ModelManager()
            self.model_trainer = ModelTrainer(self.data_manager, self.model_manager)
            
            # Carrega parâmetros de estratégia
            self._load_strategy_parameters()
            
            # Inicializa modelos ML
            self._initialize_ml_models()
            
            logger.info("Bot inicializado com sucesso")
            return True
            
        except Exception as e:
            logger.error(f"Erro na inicialização do bot: {e}")
            return False
    
    def _load_strategy_parameters(self):
        """Carrega parâmetros de estratégia do banco de dados."""
        try:
            for symbol in self.symbols:
                params = get_strategy_parameters(symbol, self.timeframe)
                if params:
                    self.strategy_params[symbol] = {
                        'rsi_period': params.rsi_period,
                        'rsi_oversold': params.rsi_oversold,
                        'rsi_overbought': params.rsi_overbought,
                        'macd_fast': params.macd_fast,
                        'macd_slow': params.macd_slow,
                        'macd_signal': params.macd_signal,
                        'adx_period': params.adx_period,
                        'adx_threshold': params.adx_threshold,
                        'atr_period': params.atr_period,
                        'atr_multiplier': params.atr_multiplier,
                        'stop_loss_atr': params.stop_loss_atr,
                        'take_profit_atr': params.take_profit_atr,
                        'risk_per_trade': params.risk_per_trade,
                        'max_positions': params.max_positions
                    }
                else:
                    # Parâmetros padrão
                    self.strategy_params[symbol] = {
                        'rsi_period': 14,
                        'rsi_oversold': 30,
                        'rsi_overbought': 70,
                        'macd_fast': 12,
                        'macd_slow': 26,
                        'macd_signal': 9,
                        'adx_period': 14,
                        'adx_threshold': 25,
                        'atr_period': 14,
                        'atr_multiplier': 2.0,
                        'stop_loss_atr': 2.0,
                        'take_profit_atr': 3.0,
                        'risk_per_trade': RISK_PER_TRADE,
                        'max_positions': 3
                    }
            
            logger.info(f"Parâmetros carregados para {len(self.strategy_params)} símbolos")
            
        except Exception as e:
            logger.error(f"Erro ao carregar parâmetros: {e}")
    
    def _initialize_ml_models(self):
        """Inicializa e carrega modelos de machine learning."""
        try:
            for symbol in self.symbols:
                # Verifica se existe modelo ativo
                model_gen = get_model_generation(symbol, MODEL_STATE_ACTIVE)
                if model_gen:
                    # Carrega modelo existente
                    success = self.lstm_predictor.load_model(symbol, model_gen.model_path)
                    if success:
                        logger.info(f"Modelo carregado para {symbol}: {model_gen.model_path}")
                    else:
                        logger.warning(f"Falha ao carregar modelo para {symbol}")
                else:
                    logger.info(f"Nenhum modelo ativo encontrado para {symbol}")
            
        except Exception as e:
            logger.error(f"Erro ao inicializar modelos ML: {e}")
    
    def _validate_env_config(self):
        """Valida as configurações do arquivo .env com verificações abrangentes."""
        try:
            # Carrega configurações do ambiente
            self._env_config = {
                'ML_RETRAIN_INTERVAL_HOURS': int(os.getenv('ML_RETRAIN_INTERVAL_HOURS', 24)),
                'ML_MIN_TRAINING_SAMPLES': int(os.getenv('ML_MIN_TRAINING_SAMPLES', 1000)),
                'ML_VALIDATION_SPLIT': float(os.getenv('ML_VALIDATION_SPLIT', 0.2)),
                'ML_SEQUENCE_LENGTH': int(os.getenv('ML_SEQUENCE_LENGTH', 60)),
                'ML_PREDICTION_THRESHOLD': float(os.getenv('ML_PREDICTION_THRESHOLD', 0.6)),
                'ML_EPOCHS': int(os.getenv('ML_EPOCHS', 50)),
                'ML_BATCH_SIZE': int(os.getenv('ML_BATCH_SIZE', 32)),
                'ML_LEARNING_RATE': float(os.getenv('ML_LEARNING_RATE', 0.001)),
                'ML_DROPOUT_RATE': float(os.getenv('ML_DROPOUT_RATE', 0.2)),
                'RISK_PER_TRADE': float(os.getenv('RISK_PER_TRADE', 0.02)),
                'MAX_DRAWDOWN': float(os.getenv('MAX_DRAWDOWN', 0.10)),
                'MAX_POSITIONS': int(os.getenv('MAX_POSITIONS', 5)),
                'TRADING_SYMBOLS': os.getenv('TRADING_SYMBOLS', 'EURUSD').split(','),
                'TRADING_TIMEFRAME': os.getenv('TRADING_TIMEFRAME', 'M15'),
                'DRY_RUN': os.getenv('DRY_RUN', 'False').lower() == 'true',
                # Configurações adicionais críticas
                'MT5_LOGIN': os.getenv('MT5_LOGIN', ''),
                'MT5_PASSWORD': os.getenv('MT5_PASSWORD', ''),
                'MT5_SERVER': os.getenv('MT5_SERVER', ''),
                'MT5_PATH': os.getenv('MT5_PATH', '')
            }
            
            # Validações críticas
            errors = []
            warnings = []
            
            # Validações de ML
            if self._env_config['ML_RETRAIN_INTERVAL_HOURS'] < 1:
                errors.append("ML_RETRAIN_INTERVAL_HOURS deve ser >= 1")
            elif self._env_config['ML_RETRAIN_INTERVAL_HOURS'] > 168:  # 1 semana
                warnings.append("ML_RETRAIN_INTERVAL_HOURS muito alto (>168h), pode afetar performance")
            
            if self._env_config['ML_MIN_TRAINING_SAMPLES'] < 100:
                errors.append("ML_MIN_TRAINING_SAMPLES deve ser >= 100")
            elif self._env_config['ML_MIN_TRAINING_SAMPLES'] < 500:
                warnings.append("ML_MIN_TRAINING_SAMPLES baixo (<500), pode afetar qualidade do modelo")
            
            if not (0.1 <= self._env_config['ML_VALIDATION_SPLIT'] <= 0.5):
                errors.append("ML_VALIDATION_SPLIT deve estar entre 0.1 e 0.5")
            
            if not (0.3 <= self._env_config['ML_PREDICTION_THRESHOLD'] <= 0.9):
                errors.append("ML_PREDICTION_THRESHOLD deve estar entre 0.3 e 0.9")
            
            if self._env_config['ML_EPOCHS'] < 10 or self._env_config['ML_EPOCHS'] > 200:
                errors.append("ML_EPOCHS deve estar entre 10 e 200")
            
            if self._env_config['ML_BATCH_SIZE'] < 8 or self._env_config['ML_BATCH_SIZE'] > 256:
                errors.append("ML_BATCH_SIZE deve estar entre 8 e 256")
            
            # Validações de risco
            if self._env_config['RISK_PER_TRADE'] <= 0 or self._env_config['RISK_PER_TRADE'] > 0.1:
                errors.append("RISK_PER_TRADE deve estar entre 0 e 0.1 (10%)")
            elif self._env_config['RISK_PER_TRADE'] > 0.05:
                warnings.append("RISK_PER_TRADE alto (>5%), considere reduzir para maior segurança")
            
            if self._env_config['MAX_DRAWDOWN'] <= 0 or self._env_config['MAX_DRAWDOWN'] > 0.5:
                errors.append("MAX_DRAWDOWN deve estar entre 0 e 0.5 (50%)")
            
            if self._env_config['MAX_POSITIONS'] < 1 or self._env_config['MAX_POSITIONS'] > 20:
                errors.append("MAX_POSITIONS deve estar entre 1 e 20")
            
            # Validações de trading
            if not self._env_config['TRADING_SYMBOLS']:
                errors.append("TRADING_SYMBOLS não pode estar vazio")
            
            valid_timeframes = ['M1', 'M5', 'M15', 'M30', 'H1', 'H4', 'D1']
            if self._env_config['TRADING_TIMEFRAME'] not in valid_timeframes:
                errors.append(f"TRADING_TIMEFRAME deve ser um de: {', '.join(valid_timeframes)}")
            
            # Validações de MT5 (apenas se não estiver em modo DRY_RUN)
            if not self._env_config['DRY_RUN']:
                if not self._env_config['MT5_LOGIN']:
                    errors.append("MT5_LOGIN é obrigatório quando DRY_RUN=False")
                if not self._env_config['MT5_PASSWORD']:
                    errors.append("MT5_PASSWORD é obrigatório quando DRY_RUN=False")
                if not self._env_config['MT5_SERVER']:
                    errors.append("MT5_SERVER é obrigatório quando DRY_RUN=False")
            
            # Verifica se arquivo .env existe
            if not os.path.exists('.env'):
                warnings.append("Arquivo .env não encontrado, usando valores padrão")
            
            # Log dos resultados
            if errors:
                for error in errors:
                    logger.error(f"[ERRO] Erro de configuração: {error}")
                raise ValueError(f"Configurações inválidas: {'; '.join(errors)}")
            
            if warnings:
                for warning in warnings:
                    logger.warning(f"[AVISO] Aviso de configuração: {warning}")
            
            logger.info("[OK] Configurações do .env validadas com sucesso")
            logger.info(f"[INFO] Intervalo de retreinamento: {self._env_config['ML_RETRAIN_INTERVAL_HOURS']}h")
            logger.info(f"[CONFIG] Símbolos configurados: {self._env_config['TRADING_SYMBOLS']}")
            logger.info(f"[CONFIG] Modo simulação: {self._env_config['DRY_RUN']}")
            logger.info(f"[CONFIG] Timeframe: {self._env_config['TRADING_TIMEFRAME']}")
            logger.info(f"[CONFIG] Risco por trade: {self._env_config['RISK_PER_TRADE']*100:.1f}%")
             
            # Salva timestamp da última validação
            self._last_config_validation = datetime.now()
            
            # Configurações adicionais para validação periódica
            self._config_validation_interval = 3600  # 1 hora em segundos
             
        except Exception as e:
            logger.error(f"[ERRO] Erro na validação das configurações: {e}")
            raise
    
    def _check_config_validation_needed(self):
        """Verifica se é necessário revalidar as configurações."""
        if self._last_config_validation is None:
            return True
        
        time_since_validation = (datetime.now() - self._last_config_validation).total_seconds()
        return time_since_validation >= self._config_validation_interval
    
    def _periodic_config_validation(self):
        """Executa validação periódica das configurações durante a operação."""
        try:
            if self._check_config_validation_needed():
                logger.info("[VALIDACAO] Executando validação periódica das configurações...")
                self._validate_env_config()
                logger.info("[OK] Validação periódica concluída com sucesso")
        except Exception as e:
            logger.error(f"[ERRO] Erro na validação periódica: {e}")
            # Em caso de erro crítico, pode ser necessário parar o bot
            if "obrigatório" in str(e).lower() or "inválidas" in str(e).lower():
                logger.critical("[CRITICO] Configurações críticas inválidas detectadas - parando o bot")
                self.stop()
    
    def _setup_separate_loggers(self):
        """Configura loggers separados para trading e treinamento."""
        try:
            # Logger para trading
            self.trading_logger = logging.getLogger('trading')
            trading_handler = logging.FileHandler('logs/trading.log')
            trading_formatter = logging.Formatter(
                '%(asctime)s - TRADING - %(levelname)s - %(message)s'
            )
            trading_handler.setFormatter(trading_formatter)
            self.trading_logger.addHandler(trading_handler)
            self.trading_logger.setLevel(logging.INFO)
            
            # Logger para treinamento
            self.training_logger = logging.getLogger('training')
            training_handler = logging.FileHandler('logs/training.log')
            training_formatter = logging.Formatter(
                '%(asctime)s - TRAINING - %(levelname)s - %(message)s'
            )
            training_handler.setFormatter(training_formatter)
            self.training_logger.addHandler(training_handler)
            self.training_logger.setLevel(logging.INFO)
            
            # Cria diretório de logs se não existir
            os.makedirs('logs', exist_ok=True)
            
            logger.info("Loggers separados configurados")
            
        except Exception as e:
            logger.error(f"Erro ao configurar loggers: {e}")
    
    def _continuous_training_worker(self):
        """Worker thread para treinamento contínuo de modelos."""
        self.training_logger.info("Thread de treinamento contínuo iniciada")
        
        while not self._stop_event.is_set():
            try:
                current_time = datetime.now()
                
                # Verifica se é hora de treinar
                if (current_time - self._last_training_check).total_seconds() >= \
                   self._env_config['ML_RETRAIN_INTERVAL_HOURS'] * 3600:
                    
                    self.training_logger.info("Iniciando ciclo de treinamento")
                    
                    with self._config_lock:
                        self.state.is_training_active = True
                        self.state.last_training_time = current_time
                    
                    # Executa treinamento para todos os símbolos
                    training_results = self._train_models_safe(
                        symbols=self._env_config['TRADING_SYMBOLS'],
                        timeframe=self._env_config['TRADING_TIMEFRAME']
                    )
                    
                    with self._config_lock:
                        self.state.is_training_active = False
                        self.state.training_results = training_results
                        self._last_training_check = current_time
                    
                    self.training_logger.info(f"Ciclo de treinamento concluído: {training_results}")
                
                # Aguarda antes da próxima verificação (verifica a cada 10 minutos)
                if not self._stop_event.wait(600):  # 10 minutos
                    continue
                else:
                    break
                    
            except Exception as e:
                self.training_logger.error(f"Erro no treinamento contínuo: {e}")
                # Aguarda 30 minutos antes de tentar novamente em caso de erro
                if self._stop_event.wait(1800):  # 30 minutos
                    break
        
        self.training_logger.info("Thread de treinamento contínuo finalizada")
    
    def _train_models_safe(self, symbols: List[str], timeframe: str) -> Dict[str, Any]:
        """Executa treinamento de modelos com tratamento de erros e sincronização."""
        results = {'success': [], 'errors': [], 'timestamp': datetime.now().isoformat()}
        
        try:
            for symbol in symbols:
                if self._stop_event.is_set():
                    break
                
                try:
                    self.training_logger.info(f"Treinando modelo para {symbol}")
                    
                    # Usa lock para proteger acesso aos modelos durante treinamento
                    with self._model_lock:
                        # Treina o modelo usando o ModelTrainer existente
                        if hasattr(self, 'model_trainer') and self.model_trainer:
                            training_result = self.model_trainer.train_multiple_symbols(
                                symbols=[symbol],
                                timeframe=timeframe
                            )
                            
                            if training_result and training_result.get('success'):
                                results['success'].append({
                                    'symbol': symbol,
                                    'accuracy': training_result.get('accuracy', 0),
                                    'loss': training_result.get('loss', 0)
                                })
                                self.training_logger.info(
                                    f"Modelo {symbol} treinado com sucesso - "
                                    f"Acurácia: {training_result.get('accuracy', 0):.4f}"
                                )
                            else:
                                error_msg = f"Falha no treinamento do modelo {symbol}"
                                results['errors'].append({'symbol': symbol, 'error': error_msg})
                                self.training_logger.error(error_msg)
                        else:
                            error_msg = f"ModelTrainer não disponível para {symbol}"
                            results['errors'].append({'symbol': symbol, 'error': error_msg})
                            self.training_logger.error(error_msg)
                            
                except Exception as e:
                    error_msg = f"Erro ao treinar {symbol}: {str(e)}"
                    results['errors'].append({'symbol': symbol, 'error': error_msg})
                    self.training_logger.error(error_msg)
        
        except Exception as e:
            self.training_logger.error(f"Erro geral no treinamento: {e}")
            results['errors'].append({'general': str(e)})
        
        return results

    def train_models(self, symbols: List[str] = None, timeframe: str = 'M15') -> Dict[str, Any]:
        """
        Treina modelos de machine learning para os símbolos especificados.
        
        Args:
            symbols: Lista de símbolos para treinar (usa self.symbols se None)
            timeframe: Timeframe para treinamento
            
        Returns:
            Resultados do treinamento
        """
        try:
            if not self.model_trainer:
                logger.error("ModelTrainer não inicializado")
                return {'success': False, 'error': 'ModelTrainer não inicializado'}
            
            symbols_to_train = symbols or self.symbols
            logger.info(f"Iniciando treinamento de modelos para símbolos: {symbols_to_train}")
            
            # Treina modelos para múltiplos símbolos
            results = self.model_trainer.train_multiple_symbols(
                symbols=symbols_to_train,
                timeframe=timeframe,
                max_workers=2
            )
            
            # Log dos resultados
            if results.get('successful_trainings', 0) > 0:
                logger.info(f"Treinamento concluído - Sucessos: {results['successful_trainings']}, "
                          f"Falhas: {results['failed_trainings']}")
            else:
                logger.warning("Nenhum modelo foi treinado com sucesso")
            
            return results
            
        except Exception as e:
            logger.error(f"Erro no treinamento de modelos: {e}")
            return {'success': False, 'error': str(e)}

    def run(self, symbols: List[str] = None, custom_params: Dict = None):
        """
        Executa o bot de trading com treinamento contínuo simultâneo.
        
        Args:
            symbols: Lista de símbolos para negociar
            custom_params: Parâmetros customizados para a estratégia
        """
        try:
            logger.info("Iniciando bot de trading com treinamento contínuo...")
            
            # Define símbolos padrão se não fornecidos
            if symbols is None:
                symbols = self._env_config['TRADING_SYMBOLS']
            
            # Carrega parâmetros da estratégia
            if custom_params:
                self.strategy_params.update(custom_params)
            
            logger.info(f"Símbolos configurados: {symbols}")
            logger.info(f"Parâmetros da estratégia: {self.strategy_params}")
            
            # Inicia thread de treinamento contínuo
            self._training_thread = threading.Thread(
                target=self._continuous_training_worker,
                name="TrainingThread",
                daemon=True
            )
            self._training_thread.start()
            self.training_logger.info("Thread de treinamento iniciada")
            
            # Inicia thread de trading
            self._trading_thread = threading.Thread(
                target=self._trading_worker,
                args=(symbols,),
                name="TradingThread",
                daemon=True
            )
            self._trading_thread.start()
            self.trading_logger.info("Thread de trading iniciada")
            
            # Loop principal de monitoramento
            try:
                while not self._stop_event.is_set():
                    # Verifica se as threads estão ativas
                    if not self._training_thread.is_alive():
                        self.training_logger.warning("Thread de treinamento parou inesperadamente")
                        # Reinicia thread de treinamento se necessário
                        if not self._stop_event.is_set():
                            self._training_thread = threading.Thread(
                                target=self._continuous_training_worker,
                                name="TrainingThread",
                                daemon=True
                            )
                            self._training_thread.start()
                    
                    if not self._trading_thread.is_alive():
                        self.trading_logger.warning("Thread de trading parou inesperadamente")
                        # Reinicia thread de trading se necessário
                        if not self._stop_event.is_set():
                            self._trading_thread = threading.Thread(
                                target=self._trading_worker,
                                args=(symbols,),
                                name="TradingThread",
                                daemon=True
                            )
                            self._trading_thread.start()
                    
                    # Log de status a cada 5 minutos
                    with self._config_lock:
                        training_status = "ATIVO" if self.state.is_training_active else "INATIVO"
                        logger.info(f"Status - Trading: ATIVO, Treinamento: {training_status}")
                    
                    # Aguarda antes da próxima verificação
                    if self._stop_event.wait(300):  # 5 minutos
                        break
                        
            except KeyboardInterrupt:
                logger.info("Interrupção solicitada pelo usuário")
                self._stop_gracefully()
            except Exception as e:
                logger.error(f"Erro no loop principal: {e}")
                self._stop_gracefully()
                    
        except Exception as e:
            logger.error(f"Erro crítico no bot: {e}")
            self._stop_gracefully()
        finally:
            self._cleanup()
    
    def _trading_worker(self, symbols: List[str]):
        """Worker thread para operações de trading."""
        self.trading_logger.info("Thread de trading iniciada")
        
        while not self._stop_event.is_set():
            try:
                # Verificação periódica das configurações
                self._periodic_config_validation()
                
                # Verifica se está no horário de trading
                if not self._is_trading_time():
                    self.trading_logger.info("Fora do horário de trading. Aguardando...")
                    if self._stop_event.wait(300):  # Aguarda 5 minutos
                        break
                    continue
                
                # Verifica drawdown
                if self._check_drawdown():
                    self.trading_logger.warning("Drawdown máximo atingido. Pausando trading...")
                    if self._stop_event.wait(3600):  # Aguarda 1 hora
                        break
                    continue
                
                # Processa cada símbolo
                for symbol in symbols:
                    if self._stop_event.is_set():
                        break
                    
                    try:
                        self._process_symbol(symbol)
                    except Exception as e:
                        self.trading_logger.error(f"Erro ao processar {symbol}: {e}")
                
                # Atualiza monitoramento
                self._update_monitoring()
                
                # Aguarda próximo ciclo
                if self._stop_event.wait(60):  # Aguarda 1 minuto
                    break
                    
            except Exception as e:
                self.trading_logger.error(f"Erro no worker de trading: {e}")
                if self._stop_event.wait(60):
                    break
        
        self.trading_logger.info("Thread de trading finalizada")
    
    def stop(self):
        """Para o bot de trading de forma graciosa."""
        logger.info("Parando bot de trading...")
        self._stop_gracefully()
        logger.info("Bot de trading parado com sucesso")
    
    def _stop_gracefully(self):
        """Para o bot de forma graciosa."""
        logger.info("Iniciando parada graciosa do sistema...")
        
        # Sinaliza parada para todas as threads
        self._stop_event.set()
        
        # Aguarda threads finalizarem (máximo 30 segundos cada)
        if self._training_thread and self._training_thread.is_alive():
            self.training_logger.info("Aguardando finalização da thread de treinamento...")
            self._training_thread.join(timeout=30)
            if self._training_thread.is_alive():
                self.training_logger.warning("Thread de treinamento não finalizou no tempo esperado")
        
        if self._trading_thread and self._trading_thread.is_alive():
            self.trading_logger.info("Aguardando finalização da thread de trading...")
            self._trading_thread.join(timeout=30)
            if self._trading_thread.is_alive():
                self.trading_logger.warning("Thread de trading não finalizou no tempo esperado")
        
        logger.info("Parada graciosa concluída")
    
    def _process_symbol(self, symbol: str):
        """Processa um símbolo específico."""
        try:
            # Obtém dados históricos
            df = self.data_manager.get_historical_data(
                symbol=symbol,
                timeframe='M15',
                count=500
            )
            
            if df is None or df.empty:
                logger.warning(f"Dados insuficientes para {symbol}")
                return
            
            # Calcula indicadores
            df = calculate_indicators(df)
            
            # Verifica condições de ADX
            if not self._check_adx_condition(df, symbol):
                return
            
            # Gera sinais
            signal = self.signal_generator.generate_signal(
                df, self.strategy_params.get(symbol, {})
            )
            
            # Obtém predição ML se disponível
            ml_prediction = self._get_ml_prediction(df, symbol)
            
            # Combina sinais
            final_signal = self._combine_signals(signal, ml_prediction)
            
            # Executa ordem se necessário
            if final_signal != 0:
                self._execute_trade(symbol, final_signal, df)
            
        except Exception as e:
            logger.error(f"Erro ao processar símbolo {symbol}: {e}")
    
    def _is_trading_time(self) -> bool:
        """Verifica se está no horário de trading."""
        try:
            now = datetime.now()
            current_hour = now.hour
            
            # Verifica se é fim de semana
            if now.weekday() >= 5:  # Sábado ou domingo
                return False
            
            # Verifica horário de trading
            return TRADING_START_HOUR <= current_hour < TRADING_END_HOUR
            
        except Exception as e:
            logger.error(f"Erro ao verificar horário de trading: {e}")
            return False
    
    def _check_drawdown(self) -> bool:
        """Verifica se o drawdown máximo foi atingido."""
        try:
            # Calcula drawdown atual
            account_info = mt5.account_info()
            if account_info is None:
                return False
            
            current_equity = account_info.equity
            initial_balance = account_info.balance
            
            if initial_balance > 0:
                drawdown = (initial_balance - current_equity) / initial_balance * 100
                self.state.current_drawdown = drawdown
                
                return drawdown >= MAX_DRAWDOWN_PERCENT
            
            return False
            
        except Exception as e:
            logger.error(f"Erro ao verificar drawdown: {e}")
            return False
    
    def _check_adx_condition(self, df: pd.DataFrame, symbol: str) -> bool:
        """Verifica condição do ADX."""
        try:
            logger.debug(f"Verificando ADX para {symbol}. DataFrame shape: {df.shape}")
            logger.debug(f"Colunas disponíveis: {list(df.columns)}")
            
            if 'adx' not in df.columns:
                logger.warning(f"Coluna ADX não encontrada para {symbol}")
                return False
                
            if df['adx'].empty:
                logger.warning(f"Coluna ADX vazia para {symbol}")
                return False
            
            current_adx = df['adx'].iloc[-1]
            logger.debug(f"ADX atual para {symbol}: {current_adx} (tipo: {type(current_adx)})")
            
            threshold = self.strategy_params.get(symbol, {}).get('adx_threshold', ADX_THRESHOLD)
            logger.debug(f"Threshold ADX para {symbol}: {threshold}")
            
            result = not pd.isna(current_adx) and current_adx >= threshold
            logger.debug(f"Resultado verificação ADX para {symbol}: {result}")
            
            return result
            
        except Exception as e:
            logger.error(f"Erro ao verificar ADX para {symbol}: {e}")
            logger.error(f"Tipo do DataFrame: {type(df)}")
            logger.error(f"Tipo do symbol: {type(symbol)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def _get_ml_prediction(self, df: pd.DataFrame, symbol: str) -> Optional[int]:
        """Obtém predição do modelo ML com sincronização segura."""
        try:
            # Usa lock para proteger acesso aos modelos durante predição
            with self._model_lock:
                if self.lstm_predictor and self.lstm_predictor.is_model_loaded(symbol):
                    prediction = self.lstm_predictor.predict(symbol, df)
                    if prediction is not None:
                        # Log da predição para monitoramento
                        self.trading_logger.debug(
                            f"Predição ML para {symbol}: {prediction:.4f}"
                        )
                        # Converte predição para sinal (-1, 0, 1)
                        current_price = df['close'].iloc[-1]
                        if prediction > current_price * 1.001:  # 0.1% acima
                            return 1  # Buy
                        elif prediction < current_price * 0.999:  # 0.1% abaixo
                            return -1  # Sell
                
                return 0  # Hold
            
        except Exception as e:
            self.trading_logger.error(f"Erro na predição ML para {symbol}: {e}")
            return 0
    
    def _combine_signals(self, technical_signal: int, ml_signal: int) -> int:
        """Combina sinais técnicos e de ML."""
        try:
            # Se ambos concordam, usa o sinal
            if technical_signal == ml_signal and technical_signal != 0:
                return technical_signal
            
            # Se apenas um tem sinal, usa com peso reduzido
            if technical_signal != 0 and ml_signal == 0:
                return technical_signal
            elif ml_signal != 0 and technical_signal == 0:
                return ml_signal
            
            # Se discordam, não faz nada
            return 0
            
        except Exception as e:
            logger.error(f"Erro ao combinar sinais: {e}")
            return 0
    
    def _execute_trade(self, symbol: str, signal: int, df: pd.DataFrame):
        """Executa uma operação de trading."""
        try:
            # Verifica se já tem posição aberta
            if symbol in self.state.positions_open:
                logger.debug(f"Posição já aberta para {symbol}")
                return
            
            # Verifica limite de posições
            max_positions = self.strategy_params.get(symbol, {}).get('max_positions', 3)
            if len(self.state.positions_open) >= max_positions:
                logger.debug("Limite máximo de posições atingido")
                return
            
            # Calcula tamanho da posição
            lot_size = self.position_sizer.calculate_position_size(
                symbol=symbol,
                risk_percent=self.strategy_params.get(symbol, {}).get('risk_per_trade', 0.02),
                stop_loss_pips=self._calculate_stop_loss_pips(df, symbol)
            )
            
            if lot_size <= 0:
                logger.warning(f"Tamanho de posição inválido para {symbol}: {lot_size}")
                return
            
            # Calcula níveis de stop loss e take profit
            sl_price, tp_price = self._calculate_sl_tp(df, symbol, signal)
            
            # Envia ordem
            order_type = ORDER_TYPE_BUY if signal == 1 else ORDER_TYPE_SELL
            
            result = self.order_manager.send_order(
                symbol=symbol,
                order_type=order_type,
                lot_size=lot_size,
                stop_loss=sl_price,
                take_profit=tp_price
            )
            
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                # Registra posição aberta
                self.state.positions_open[symbol] = {
                    'ticket': result.order,
                    'type': signal,
                    'lot_size': lot_size,
                    'open_price': result.price,
                    'stop_loss': sl_price,
                    'take_profit': tp_price,
                    'open_time': datetime.now()
                }
                
                # Salva no histórico
                save_trade_history(
                    symbol=symbol,
                    order_type='BUY' if signal == 1 else 'SELL',
                    lot_size=lot_size,
                    open_price=result.price,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    open_time=datetime.now()
                )
                
                logger.info(f"Ordem executada: {symbol} {order_type} {lot_size} lotes")
            else:
                logger.error(f"Falha ao executar ordem: {result}")
                
        except Exception as e:
            logger.error(f"Erro ao executar trade para {symbol}: {e}")
    
    def _calculate_stop_loss_pips(self, df: pd.DataFrame, symbol: str) -> float:
        """Calcula stop loss em pips."""
        try:
            if 'atr' not in df.columns:
                return 20.0  # Valor padrão
            
            current_atr = df['atr'].iloc[-1]
            if pd.isna(current_atr):
                return 20.0
            
            atr_multiplier = self.strategy_params.get(symbol, {}).get('stop_loss_atr', 2.0)
            pip_value = self.data_manager.get_pip_value(symbol)
            
            return (current_atr * atr_multiplier) / pip_value
            
        except Exception as e:
            logger.error(f"Erro ao calcular stop loss: {e}")
            return 20.0
    
    def _calculate_sl_tp(self, df: pd.DataFrame, symbol: str, signal: int) -> Tuple[float, float]:
        """Calcula preços de stop loss e take profit."""
        try:
            current_price = df['close'].iloc[-1]
            current_atr = df['atr'].iloc[-1] if 'atr' in df.columns else 0.001
            
            if pd.isna(current_atr):
                current_atr = 0.001
            
            sl_multiplier = self.strategy_params.get(symbol, {}).get('stop_loss_atr', 2.0)
            tp_multiplier = self.strategy_params.get(symbol, {}).get('take_profit_atr', 3.0)
            
            if signal == 1:  # Buy
                sl_price = current_price - (current_atr * sl_multiplier)
                tp_price = current_price + (current_atr * tp_multiplier)
            else:  # Sell
                sl_price = current_price + (current_atr * sl_multiplier)
                tp_price = current_price - (current_atr * tp_multiplier)
            
            return sl_price, tp_price
            
        except Exception as e:
            logger.error(f"Erro ao calcular SL/TP: {e}")
            return 0.0, 0.0
    
    def _update_monitoring(self):
        """Atualiza sistema de monitoramento."""
        try:
            if self.trade_monitor:
                self.trade_monitor._update_positions()
                self.trade_monitor._check_alerts()
            
        except Exception as e:
            logger.error(f"Erro no monitoramento: {e}")
    
    def _cleanup(self):
        """Limpeza ao finalizar o bot."""
        try:
            logger.info("Finalizando bot de trading")
            
            if self.mt5_connection:
                self.mt5_connection.disconnect()
            
            logger.info("Bot finalizado")
            
        except Exception as e:
            logger.error(f"Erro na limpeza: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status atual do bot incluindo informações de treinamento."""
        try:
            account_info = mt5.account_info()
            if account_info is None:
                return {'error': 'Não foi possível obter informações da conta'}
            
            positions = mt5.positions_get()
            position_count = len(positions) if positions else 0
            
            # Informações de threading e treinamento
            with self._config_lock:
                training_info = {
                    'is_training_active': self.state.is_training_active,
                    'last_training_time': self.state.last_training_time.isoformat() if self.state.last_training_time else None,
                    'training_results': self.state.training_results,
                    'next_training_check': (self._last_training_check + 
                                          timedelta(hours=self._env_config['ML_RETRAIN_INTERVAL_HOURS'])).isoformat()
                }
            
            thread_info = {
                'training_thread_alive': self._training_thread.is_alive() if self._training_thread else False,
                'trading_thread_alive': self._trading_thread.is_alive() if self._trading_thread else False,
                'stop_event_set': self._stop_event.is_set()
            }
            
            return {
                'account_balance': account_info.balance,
                'account_equity': account_info.equity,
                'account_margin': account_info.margin,
                'account_free_margin': account_info.margin_free,
                'open_positions': position_count,
                'trading_allowed': self._is_trading_time(),
                'drawdown_check': not self._check_drawdown(),
                'training_info': training_info,
                'thread_info': thread_info,
                'env_config': {
                    'retrain_interval_hours': self._env_config['ML_RETRAIN_INTERVAL_HOURS'],
                    'symbols': self._env_config['TRADING_SYMBOLS'],
                    'dry_run': self._env_config['DRY_RUN']
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter status: {e}")
            return {'error': str(e)}

def main():
    """Função principal para executar o bot de trading com treinamento contínuo."""
    try:
        logger.info("=== INICIANDO BOT DE TRADING COM TREINAMENTO CONTÍNUO ===")
        
        # Cria o bot (configurações são carregadas do .env)
        bot = TradingBot()
        
        # Parâmetros customizados (opcional)
        custom_params = {
            'adx_period': 14,
            'adx_threshold': 25,
            'rsi_period': 14,
            'rsi_oversold': 30,
            'rsi_overbought': 70,
            'bb_period': 20,
            'bb_std': 2,
            'atr_period': 14,
            'atr_multiplier': 2.0
        }
        
        # Inicializa o bot
        if not bot.initialize():
            logger.error("Falha na inicialização do bot")
            return
        
        # Executa o bot (símbolos são carregados do .env)
        bot.run(custom_params=custom_params)
        
    except KeyboardInterrupt:
        logger.info("Bot interrompido pelo usuário")
    except Exception as e:
        logger.error(f"Erro na execução principal: {e}")

if __name__ == "__main__":
    main()