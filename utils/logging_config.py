"""Configuração avançada do sistema de logging."""

import logging
import logging.handlers
import os
import sys
import json
import threading
import queue
import smtplib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Callable
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import time

@dataclass
class LogMetrics:
    """Métricas de logging."""
    timestamp: datetime
    level: str
    logger_name: str
    message: str
    execution_time: Optional[float] = None
    memory_usage: Optional[float] = None
    thread_id: Optional[int] = None
    function_name: Optional[str] = None
    line_number: Optional[int] = None
    extra_data: Optional[Dict[str, Any]] = None

class StructuredFormatter(logging.Formatter):
    """Formatador para logs estruturados em JSON."""
    
    def format(self, record):
        """Formata o registro como JSON estruturado."""
        log_data = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'thread': record.thread,
            'thread_name': record.threadName,
        }
        
        # Adiciona dados extras se disponíveis
        if hasattr(record, 'symbol'):
            log_data['symbol'] = record.symbol
        if hasattr(record, 'action'):
            log_data['action'] = record.action
        if hasattr(record, 'execution_time'):
            log_data['execution_time'] = record.execution_time
        if hasattr(record, 'memory_usage'):
            log_data['memory_usage'] = record.memory_usage
        if hasattr(record, 'trade_id'):
            log_data['trade_id'] = record.trade_id
        if hasattr(record, 'profit'):
            log_data['profit'] = record.profit
        if hasattr(record, 'drawdown'):
            log_data['drawdown'] = record.drawdown
        
        # Adiciona informações de exceção se presente
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, ensure_ascii=False)

class PerformanceLogger:
    """Logger especializado para métricas de performance."""
    
    def __init__(self, name: str = 'performance'):
        self.logger = logging.getLogger(name)
        self.metrics_buffer = deque(maxlen=1000)
        self.start_times = {}
        self._lock = threading.Lock()
    
    def start_timer(self, operation: str) -> str:
        """Inicia timer para uma operação."""
        timer_id = f"{operation}_{int(time.time() * 1000000)}"
        with self._lock:
            self.start_times[timer_id] = time.time()
        return timer_id
    
    def end_timer(self, timer_id: str, extra_data: Optional[Dict] = None):
        """Finaliza timer e loga performance."""
        end_time = time.time()
        with self._lock:
            if timer_id in self.start_times:
                execution_time = end_time - self.start_times[timer_id]
                del self.start_times[timer_id]
                
                # Cria registro de performance
                perf_data = {
                    'operation': timer_id.split('_')[0],
                    'execution_time': execution_time,
                    'timestamp': datetime.now().isoformat()
                }
                
                if extra_data:
                    perf_data.update(extra_data)
                
                self.metrics_buffer.append(perf_data)
                
                # Loga se demorou mais que o threshold
                if execution_time > 0.1:  # 100ms
                    self.logger.info(
                        f"Performance: {perf_data['operation']} took {execution_time:.3f}s",
                        extra={'execution_time': execution_time, **perf_data}
                    )
    
    def log_metric(self, metric_name: str, value: float, unit: str = '', extra_data: Optional[Dict] = None):
        """Loga uma métrica específica."""
        metric_data = {
            'metric': metric_name,
            'value': value,
            'unit': unit,
            'timestamp': datetime.now().isoformat()
        }
        
        if extra_data:
            metric_data.update(extra_data)
        
        self.metrics_buffer.append(metric_data)
        self.logger.info(
            f"Metric: {metric_name} = {value} {unit}",
            extra=metric_data
        )
    
    def get_metrics_summary(self, minutes: int = 60) -> Dict[str, Any]:
        """Obtém resumo das métricas dos últimos minutos."""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        recent_metrics = [
            m for m in self.metrics_buffer 
            if datetime.fromisoformat(m['timestamp']) > cutoff_time
        ]
        
        if not recent_metrics:
            return {'total_metrics': 0, 'period_minutes': minutes}
        
        # Agrupa por operação/métrica
        operations = defaultdict(list)
        for metric in recent_metrics:
            key = metric.get('operation') or metric.get('metric', 'unknown')
            if 'execution_time' in metric:
                operations[key].append(metric['execution_time'])
            elif 'value' in metric:
                operations[key].append(metric['value'])
        
        summary = {
            'total_metrics': len(recent_metrics),
            'period_minutes': minutes,
            'operations': {}
        }
        
        for op, values in operations.items():
            if values:
                summary['operations'][op] = {
                    'count': len(values),
                    'avg': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values)
                }
        
        return summary

class EmailAlertHandler(logging.Handler):
    """Handler para enviar alertas críticos por email."""
    
    def __init__(self, smtp_config: Dict[str, Any], recipients: List[str], 
                 level: int = logging.ERROR, rate_limit: int = 300):
        super().__init__(level)
        self.smtp_config = smtp_config
        self.recipients = recipients
        self.rate_limit = rate_limit  # segundos entre emails do mesmo tipo
        self.last_sent = defaultdict(float)
        self._lock = threading.Lock()
    
    def emit(self, record):
        """Envia email com o log."""
        try:
            # Verifica rate limiting
            alert_key = f"{record.levelname}_{record.name}"
            current_time = time.time()
            
            with self._lock:
                if current_time - self.last_sent[alert_key] < self.rate_limit:
                    return
                self.last_sent[alert_key] = current_time
            
            # Prepara email
            subject = f"[TRADING BOT ALERT] {record.levelname}: {record.name}"
            body = self.format(record)
            
            # Adiciona contexto extra se disponível
            if hasattr(record, 'symbol'):
                subject += f" - {record.symbol}"
            
            self._send_email(subject, body)
            
        except Exception as e:
            # Evita loop infinito de logging
            print(f"Erro ao enviar email de alerta: {e}")
    
    def _send_email(self, subject: str, body: str):
        """Envia email usando SMTP."""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.smtp_config['username']
            msg['To'] = ', '.join(self.recipients)
            msg['Subject'] = subject
            
            msg.attach(MIMEText(body, 'plain', 'utf-8'))
            
            with smtplib.SMTP(self.smtp_config['server'], self.smtp_config['port']) as server:
                if self.smtp_config.get('use_tls', True):
                    server.starttls()
                if self.smtp_config.get('username') and self.smtp_config.get('password'):
                    server.login(self.smtp_config['username'], self.smtp_config['password'])
                
                server.send_message(msg)
                
        except Exception as e:
            print(f"Falha ao enviar email: {e}")

class AsyncLogHandler(logging.Handler):
    """Handler assíncrono para logs de alta performance."""
    
    def __init__(self, target_handler: logging.Handler, queue_size: int = 1000):
        super().__init__()
        self.target_handler = target_handler
        self.log_queue = queue.Queue(maxsize=queue_size)
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        self._shutdown = False
    
    def emit(self, record):
        """Adiciona registro à fila assíncrona."""
        if not self._shutdown:
            try:
                self.log_queue.put_nowait(record)
            except queue.Full:
                # Se a fila estiver cheia, descarta o log mais antigo
                try:
                    self.log_queue.get_nowait()
                    self.log_queue.put_nowait(record)
                except queue.Empty:
                    pass
    
    def _worker(self):
        """Worker thread para processar logs assincronamente."""
        while not self._shutdown:
            try:
                record = self.log_queue.get(timeout=1.0)
                self.target_handler.emit(record)
                self.log_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Erro no worker de log assíncrono: {e}")
    
    def close(self):
        """Fecha o handler e aguarda processamento."""
        self._shutdown = True
        self.log_queue.join()
        self.worker_thread.join(timeout=5.0)
        self.target_handler.close()
        super().close()

def setup_logging(log_level: str = "INFO",
                 log_dir: str = "logs",
                 log_filename: Optional[str] = None,
                 max_file_size: int = 10 * 1024 * 1024,  # 10MB
                 backup_count: int = 5,
                 console_output: bool = True,
                 file_output: bool = True,
                 format_string: Optional[str] = None) -> logging.Logger:
    """
    Configura o sistema de logging.
    
    Args:
        log_level: Nível de log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Diretório para arquivos de log
        log_filename: Nome do arquivo de log (opcional)
        max_file_size: Tamanho máximo do arquivo de log em bytes
        backup_count: Número de arquivos de backup
        console_output: Se deve exibir logs no console
        file_output: Se deve salvar logs em arquivo
        format_string: String de formatação personalizada
        
    Returns:
        Logger configurado
    """
    # Cria diretório de logs se não existir
    if file_output:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Define nome do arquivo se não fornecido
    if log_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        log_filename = f"trading_bot_{timestamp}.log"
    
    # Define formato padrão se não fornecido
    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "[%(filename)s:%(lineno)d] - %(message)s"
        )
    
    # Configura formatador
    formatter = logging.Formatter(
        format_string,
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Obtém logger raiz
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove handlers existentes
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Configura handler para console
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # Configura handler para arquivo
    if file_output:
        log_filepath = os.path.join(log_dir, log_filename)
        file_handler = logging.handlers.RotatingFileHandler(
            log_filepath,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Configura handler para erros críticos
    if file_output:
        error_log_filepath = os.path.join(log_dir, f"error_{log_filename}")
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_filepath,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        logger.addHandler(error_handler)
    
    # Configura loggers específicos
    _configure_specific_loggers()
    
    logger.info(f"Sistema de logging configurado - Nível: {log_level}")
    if file_output:
        logger.info(f"Logs salvos em: {os.path.abspath(log_dir)}")
    
    return logger

def _configure_specific_loggers():
    """
    Configura loggers específicos para diferentes módulos.
    """
    # Logger para MetaTrader 5
    mt5_logger = logging.getLogger('mt5')
    mt5_logger.setLevel(logging.INFO)
    
    # Logger para Machine Learning
    ml_logger = logging.getLogger('ml')
    ml_logger.setLevel(logging.INFO)
    
    # Logger para Trading
    trading_logger = logging.getLogger('trading')
    trading_logger.setLevel(logging.INFO)
    
    # Logger para Database
    db_logger = logging.getLogger('database')
    db_logger.setLevel(logging.INFO)
    
    # Logger para Strategies
    strategies_logger = logging.getLogger('strategies')
    strategies_logger.setLevel(logging.INFO)
    
    # Logger para Monitoring
    monitoring_logger = logging.getLogger('monitoring')
    monitoring_logger.setLevel(logging.INFO)
    
    # Reduz verbosidade de bibliotecas externas
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('tensorflow').setLevel(logging.ERROR)
    logging.getLogger('sklearn').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('pandas').setLevel(logging.WARNING)
    logging.getLogger('numpy').setLevel(logging.WARNING)

def get_logger(name: str) -> logging.Logger:
    """
    Obtém logger com nome específico.
    
    Args:
        name: Nome do logger
        
    Returns:
        Logger configurado
    """
    return logging.getLogger(name)

def log_function_call(func):
    """
    Decorator para logar chamadas de função.
    
    Args:
        func: Função a ser decorada
        
    Returns:
        Função decorada
    """
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        logger.debug(f"Chamando {func.__name__} com args={args}, kwargs={kwargs}")
        
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} retornou: {result}")
            return result
        except Exception as e:
            logger.error(f"Erro em {func.__name__}: {e}")
            raise
    
    return wrapper

def log_performance(func):
    """
    Decorator para logar performance de função.
    
    Args:
        func: Função a ser decorada
        
    Returns:
        Função decorada
    """
    import time
    
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            execution_time = end_time - start_time
            
            if execution_time > 1.0:  # Log apenas se demorar mais de 1 segundo
                logger.info(f"{func.__name__} executada em {execution_time:.2f}s")
            
            return result
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            logger.error(f"Erro em {func.__name__} após {execution_time:.2f}s: {e}")
            raise
    
    return wrapper

class TradingLogFilter(logging.Filter):
    """
    Filtro personalizado para logs de trading.
    """
    
    def filter(self, record):
        """
        Filtra registros de log.
        
        Args:
            record: Registro de log
            
        Returns:
            True se deve incluir o registro
        """
        # Adiciona informações extras ao registro
        if not hasattr(record, 'symbol'):
            record.symbol = 'N/A'
        if not hasattr(record, 'action'):
            record.action = 'N/A'
        
        return True

class ColoredFormatter(logging.Formatter):
    """
    Formatador com cores para console.
    """
    
    # Códigos de cor ANSI
    COLORS = {
        'DEBUG': '\033[36m',      # Ciano
        'INFO': '\033[32m',       # Verde
        'WARNING': '\033[33m',    # Amarelo
        'ERROR': '\033[31m',      # Vermelho
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        """
        Formata registro com cores.
        
        Args:
            record: Registro de log
            
        Returns:
            String formatada
        """
        # Aplica cor baseada no nível
        color = self.COLORS.get(record.levelname, '')
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        
        return super().format(record)

def setup_colored_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configura logging com cores para console.
    
    Args:
        log_level: Nível de log
        
    Returns:
        Logger configurado
    """
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove handlers existentes
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Configura handler colorido para console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    
    colored_formatter = ColoredFormatter(
        "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(colored_formatter)
    logger.addHandler(console_handler)
    
    return logger

def create_trade_logger(symbol: str, log_dir: str = "logs/trades") -> logging.Logger:
    """
    Cria logger específico para trades de um símbolo.
    
    Args:
        symbol: Símbolo do ativo
        log_dir: Diretório para logs de trade
        
    Returns:
        Logger específico do símbolo
    """
    # Cria diretório se não existir
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Nome do logger
    logger_name = f"trade.{symbol}"
    logger = logging.getLogger(logger_name)
    
    # Evita duplicar handlers
    if logger.handlers:
        return logger
    
    logger.setLevel(logging.INFO)
    
    # Arquivo específico para o símbolo
    log_filename = f"{symbol}_trades.log"
    log_filepath = os.path.join(log_dir, log_filename)
    
    # Handler para arquivo
    file_handler = logging.handlers.RotatingFileHandler(
        log_filepath,
        maxBytes=5 * 1024 * 1024,  # 5MB
        backupCount=3,
        encoding='utf-8'
    )
    
    # Formato específico para trades
    trade_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(trade_formatter)
    
    logger.addHandler(file_handler)
    
    # Adiciona filtro personalizado
    trade_filter = TradingLogFilter()
    logger.addFilter(trade_filter)
    
    return logger

def log_trade_action(symbol: str, action: str, details: Dict[str, Any]):
    """
    Loga ação de trade.
    
    Args:
        symbol: Símbolo do ativo
        action: Ação realizada (BUY, SELL, CLOSE, etc.)
        details: Detalhes da ação
    """
    logger = create_trade_logger(symbol)
    
    # Formata mensagem
    message_parts = [f"ACTION: {action}"]
    
    for key, value in details.items():
        if isinstance(value, float):
            message_parts.append(f"{key}: {value:.5f}")
        else:
            message_parts.append(f"{key}: {value}")
    
    message = " | ".join(message_parts)
    logger.info(message)

def cleanup_old_logs(log_dir: str = "logs", days_to_keep: int = 30):
    """
    Remove logs antigos.
    
    Args:
        log_dir: Diretório de logs
        days_to_keep: Número de dias para manter
    """
    try:
        if not os.path.exists(log_dir):
            return
        
        cutoff_time = datetime.now().timestamp() - (days_to_keep * 24 * 60 * 60)
        
        for root, dirs, files in os.walk(log_dir):
            for file in files:
                if file.endswith('.log'):
                    file_path = os.path.join(root, file)
                    if os.path.getmtime(file_path) < cutoff_time:
                        os.remove(file_path)
                        logging.info(f"Log antigo removido: {file_path}")
    
    except Exception as e:
        logging.error(f"Erro ao limpar logs antigos: {e}")

def get_log_stats(log_dir: str = "logs") -> Dict[str, Any]:
    """
    Obtém estatísticas dos logs.
    
    Args:
        log_dir: Diretório de logs
        
    Returns:
        Dicionário com estatísticas
    """
    try:
        if not os.path.exists(log_dir):
            return {'total_files': 0, 'total_size': 0}
        
        total_files = 0
        total_size = 0
        
        for root, dirs, files in os.walk(log_dir):
            for file in files:
                if file.endswith('.log'):
                    file_path = os.path.join(root, file)
                    total_files += 1
                    total_size += os.path.getsize(file_path)
        
        return {
            'total_files': total_files,
            'total_size': total_size,
            'total_size_mb': total_size / (1024 * 1024),
            'log_dir': log_dir
        }
    
    except Exception as e:
        logging.error(f"Erro ao obter estatísticas de logs: {e}")
        return {'error': str(e)}

# Configuração padrão
DEFAULT_LOG_CONFIG = {
    'log_level': 'INFO',
    'log_dir': 'logs',
    'max_file_size': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
    'console_output': True,
    'file_output': True
}

def setup_advanced_logging(config: Dict[str, Any]) -> Dict[str, Any]:
    """Configura sistema de logging avançado com todas as funcionalidades."""
    loggers = {}
    
    # Logger de performance
    perf_logger = PerformanceLogger('performance')
    loggers['performance'] = perf_logger
    
    # Configuração de email se disponível
    email_handler = None
    if config.get('email_alerts', {}).get('enabled', False):
        email_config = config['email_alerts']
        try:
            email_handler = EmailAlertHandler(
                smtp_config=email_config['smtp'],
                recipients=email_config['recipients'],
                level=getattr(logging, email_config.get('level', 'ERROR')),
                rate_limit=email_config.get('rate_limit', 300)
            )
            loggers['email_handler'] = email_handler
        except Exception as e:
            print(f"Erro ao configurar alertas por email: {e}")
    
    # Configuração de logging estruturado
    if config.get('structured_logging', False):
        structured_handler = logging.StreamHandler()
        structured_handler.setFormatter(StructuredFormatter())
        
        # Logger estruturado
        structured_logger = logging.getLogger('structured')
        structured_logger.addHandler(structured_handler)
        structured_logger.setLevel(logging.INFO)
        loggers['structured'] = structured_logger
    
    # Configuração de handlers assíncronos
    if config.get('async_logging', False):
        # Cria handler de arquivo base
        file_handler = logging.FileHandler(
            os.path.join(config.get('log_dir', 'logs'), 'async.log')
        )
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        
        # Envolve em handler assíncrono
        async_handler = AsyncLogHandler(file_handler)
        
        # Logger assíncrono
        async_logger = logging.getLogger('async')
        async_logger.addHandler(async_handler)
        async_logger.setLevel(logging.INFO)
        loggers['async'] = async_logger
    
    return loggers

def create_trading_logger(symbol: str, config: Dict[str, Any]) -> logging.Logger:
    """Cria logger específico para trading de um símbolo."""
    logger_name = f'trading.{symbol}'
    logger = logging.getLogger(logger_name)
    
    # Remove handlers existentes
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Handler de arquivo específico do símbolo
    log_dir = config.get('log_dir', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f'trading_{symbol}.log')
    )
    
    # Formatador com informações de trading
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - [%(symbol)s] - %(message)s'
    )
    file_handler.setFormatter(formatter)
    
    # Filtro para adicionar símbolo automaticamente
    class SymbolFilter(logging.Filter):
        def __init__(self, symbol):
            self.symbol = symbol
        
        def filter(self, record):
            record.symbol = self.symbol
            return True
    
    file_handler.addFilter(SymbolFilter(symbol))
    logger.addHandler(file_handler)
    
    # Handler de console se habilitado
    if config.get('console_output', True):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(ColoredFormatter())
        console_handler.addFilter(SymbolFilter(symbol))
        logger.addHandler(console_handler)
    
    # Handler de email se configurado
    if config.get('email_alerts', {}).get('enabled', False):
        try:
            email_config = config['email_alerts']
            email_handler = EmailAlertHandler(
                smtp_config=email_config['smtp'],
                recipients=email_config['recipients'],
                level=logging.ERROR
            )
            logger.addHandler(email_handler)
        except Exception as e:
            print(f"Erro ao configurar email para logger {logger_name}: {e}")
    
    logger.setLevel(getattr(logging, config.get('log_level', 'INFO')))
    return logger

def log_trade_performance(logger: logging.Logger, operation: str, 
                         execution_time: float, **kwargs):
    """Loga performance de operação de trading."""
    extra_data = {
        'execution_time': execution_time,
        'operation': operation,
        **kwargs
    }
    
    if execution_time > 1.0:  # Operações lentas
        logger.warning(
            f"Operação lenta detectada: {operation} levou {execution_time:.3f}s",
            extra=extra_data
        )
    else:
        logger.debug(
            f"Performance: {operation} executado em {execution_time:.3f}s",
            extra=extra_data
        )

def log_trading_metrics(logger: logging.Logger, metrics: Dict[str, Any]):
    """Loga métricas de trading estruturadas."""
    logger.info(
        f"Métricas de Trading: {json.dumps(metrics, ensure_ascii=False)}",
        extra=metrics
    )

def setup_monitoring_logger(config: Dict[str, Any]) -> logging.Logger:
    """Configura logger para monitoramento do sistema."""
    logger = logging.getLogger('monitoring')
    
    # Remove handlers existentes
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Handler de arquivo para monitoramento
    log_dir = config.get('log_dir', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    file_handler = logging.FileHandler(
        os.path.join(log_dir, 'monitoring.log')
    )
    
    # Usa formatador estruturado para monitoramento
    file_handler.setFormatter(StructuredFormatter())
    logger.addHandler(file_handler)
    
    # Handler de console
    if config.get('console_output', True):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(ColoredFormatter())
        logger.addHandler(console_handler)
    
    logger.setLevel(logging.INFO)
    return logger

def get_performance_logger() -> PerformanceLogger:
    """Obtém instância do logger de performance."""
    return PerformanceLogger('performance')

def init_logging(config: Optional[Dict[str, Any]] = None) -> logging.Logger:
    """
    Inicializa sistema de logging com configuração.
    
    Args:
        config: Configuração personalizada
        
    Returns:
        Logger configurado
    """
    if config is None:
        config = DEFAULT_LOG_CONFIG
    else:
        # Mescla com configuração padrão
        merged_config = DEFAULT_LOG_CONFIG.copy()
        merged_config.update(config)
        config = merged_config
    
    # Configuração básica
    logger = setup_logging(**config)
    
    # Configuração avançada se solicitada
    if config.get('advanced_features', False):
        advanced_loggers = setup_advanced_logging(config)
        # Armazena referências globais se necessário
        if hasattr(logging, '_advanced_loggers'):
            logging._advanced_loggers.update(advanced_loggers)
        else:
            logging._advanced_loggers = advanced_loggers
    
    return logger