"""Sistema de monitoramento avançado para o bot de trading."""

import logging
import time
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from pathlib import Path
import json

@dataclass
class SystemMetrics:
    """Métricas do sistema."""
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    disk_usage: float
    network_io: Dict[str, int]
    process_count: int
    
@dataclass
class TradingMetrics:
    """Métricas de trading."""
    timestamp: datetime
    active_positions: int
    total_trades: int
    win_rate: float
    profit_loss: float
    drawdown: float
    signal_strength: float
    
class SystemMonitor:
    """Monitor do sistema com logs detalhados e alertas."""
    
    def __init__(self, log_dir: str = "logs", alert_thresholds: Optional[Dict] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Configurar logger específico para monitoramento
        self.logger = logging.getLogger('system_monitor')
        self.logger.setLevel(logging.INFO)
        
        # Handler para arquivo de monitoramento
        monitor_handler = logging.FileHandler(
            self.log_dir / 'system_monitor.log',
            encoding='utf-8'
        )
        monitor_formatter = logging.Formatter(
            '%(asctime)s - MONITOR - %(levelname)s - %(message)s'
        )
        monitor_handler.setFormatter(monitor_formatter)
        self.logger.addHandler(monitor_handler)
        
        # Thresholds para alertas
        self.alert_thresholds = alert_thresholds or {
            'cpu_percent': 80.0,
            'memory_percent': 85.0,
            'disk_usage': 90.0,
            'max_drawdown': 10.0,
            'min_win_rate': 40.0
        }
        
        # Histórico de métricas
        self.system_metrics_history: List[SystemMetrics] = []
        self.trading_metrics_history: List[TradingMetrics] = []
        
        # Controle de monitoramento
        self.monitoring_active = False
        self.monitor_thread = None
        self.monitor_interval = 60  # segundos
        
        self.logger.info("Sistema de monitoramento inicializado")
    
    def start_monitoring(self, interval: int = 60):
        """Inicia o monitoramento contínuo."""
        if self.monitoring_active:
            self.logger.warning("Monitoramento já está ativo")
            return
            
        self.monitor_interval = interval
        self.monitoring_active = True
        
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        self.monitor_thread.start()
        
        self.logger.info(f"Monitoramento iniciado com intervalo de {interval}s")
    
    def stop_monitoring(self):
        """Para o monitoramento contínuo."""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        
        self.logger.info("Monitoramento parado")
    
    def stop(self) -> None:
        """Alias para compatibilidade retroativa.
        
        Encaminha a chamada para stop_monitoring() para manter compatibilidade com
        trechos de código que ainda utilizam SystemMonitor.stop().
        """
        self.stop_monitoring()
    
    def _monitor_loop(self):
        """Loop principal de monitoramento."""
        while self.monitoring_active:
            try:
                # Coletar métricas do sistema
                system_metrics = self._collect_system_metrics()
                self.system_metrics_history.append(system_metrics)
                
                # Verificar alertas do sistema
                self._check_system_alerts(system_metrics)
                
                # Limpar histórico antigo (manter apenas últimas 24h)
                self._cleanup_old_metrics()
                
                # Log das métricas
                self.logger.info(
                    f"Métricas do Sistema - CPU: {system_metrics.cpu_percent:.1f}%, "
                    f"Memória: {system_metrics.memory_percent:.1f}%, "
                    f"Disco: {system_metrics.disk_usage:.1f}%"
                )
                
                time.sleep(self.monitor_interval)
                
            except Exception as e:
                self.logger.error(f"Erro no loop de monitoramento: {e}")
                time.sleep(30)  # Espera menor em caso de erro
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Coleta métricas do sistema."""
        try:
            # CPU
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memória
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # Disco
            disk = psutil.disk_usage('/')
            disk_usage = (disk.used / disk.total) * 100
            
            # Rede
            network = psutil.net_io_counters()
            network_io = {
                'bytes_sent': network.bytes_sent,
                'bytes_recv': network.bytes_recv
            }
            
            # Processos
            process_count = len(psutil.pids())
            
            return SystemMetrics(
                timestamp=datetime.now(),
                cpu_percent=cpu_percent,
                memory_percent=memory_percent,
                disk_usage=disk_usage,
                network_io=network_io,
                process_count=process_count
            )
            
        except Exception as e:
            self.logger.error(f"Erro ao coletar métricas do sistema: {e}")
            raise
    
    def log_trading_metrics(self, metrics: TradingMetrics):
        """Registra métricas de trading."""
        self.trading_metrics_history.append(metrics)
        
        # Verificar alertas de trading
        self._check_trading_alerts(metrics)
        
        # Log das métricas
        self.logger.info(
            f"Métricas de Trading - Posições: {metrics.active_positions}, "
            f"Trades: {metrics.total_trades}, Win Rate: {metrics.win_rate:.1f}%, "
            f"P&L: {metrics.profit_loss:.2f}, Drawdown: {metrics.drawdown:.2f}%"
        )
    
    def _check_system_alerts(self, metrics: SystemMetrics):
        """Verifica alertas do sistema."""
        alerts = []
        
        if metrics.cpu_percent > self.alert_thresholds['cpu_percent']:
            alerts.append(f"CPU alta: {metrics.cpu_percent:.1f}%")
        
        if metrics.memory_percent > self.alert_thresholds['memory_percent']:
            alerts.append(f"Memória alta: {metrics.memory_percent:.1f}%")
        
        if metrics.disk_usage > self.alert_thresholds['disk_usage']:
            alerts.append(f"Disco cheio: {metrics.disk_usage:.1f}%")
        
        for alert in alerts:
            self.logger.warning(f"ALERTA SISTEMA: {alert}")
    
    def _check_trading_alerts(self, metrics: TradingMetrics):
        """Verifica alertas de trading."""
        alerts = []
        
        if metrics.drawdown > self.alert_thresholds['max_drawdown']:
            alerts.append(f"Drawdown alto: {metrics.drawdown:.2f}%")
        
        if metrics.win_rate < self.alert_thresholds['min_win_rate']:
            alerts.append(f"Win rate baixo: {metrics.win_rate:.1f}%")
        
        for alert in alerts:
            self.logger.warning(f"ALERTA TRADING: {alert}")
    
    def _cleanup_old_metrics(self):
        """Remove métricas antigas (>24h)."""
        cutoff_time = datetime.now() - timedelta(hours=24)
        
        self.system_metrics_history = [
            m for m in self.system_metrics_history 
            if m.timestamp > cutoff_time
        ]
        
        self.trading_metrics_history = [
            m for m in self.trading_metrics_history 
            if m.timestamp > cutoff_time
        ]
    
    def get_system_status(self) -> Dict[str, Any]:
        """Retorna status atual do sistema."""
        if not self.system_metrics_history:
            return {"status": "No data available"}
        
        latest = self.system_metrics_history[-1]
        
        return {
            "timestamp": latest.timestamp.isoformat(),
            "cpu_percent": latest.cpu_percent,
            "memory_percent": latest.memory_percent,
            "disk_usage": latest.disk_usage,
            "process_count": latest.process_count,
            "monitoring_active": self.monitoring_active
        }
    
    def get_trading_status(self) -> Dict[str, Any]:
        """Retorna status atual de trading."""
        if not self.trading_metrics_history:
            return {"status": "No trading data available"}
        
        latest = self.trading_metrics_history[-1]
        
        return {
            "timestamp": latest.timestamp.isoformat(),
            "active_positions": latest.active_positions,
            "total_trades": latest.total_trades,
            "win_rate": latest.win_rate,
            "profit_loss": latest.profit_loss,
            "drawdown": latest.drawdown,
            "signal_strength": latest.signal_strength
        }
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Retorna métricas atuais do sistema (compatibilidade com dashboard)."""
        system_status = self.get_system_status()
        trading_status = self.get_trading_status()
        
        return {
            "system": system_status,
            "trading": trading_status,
            "monitoring_active": self.monitoring_active
        }
    
    def collect_system_metrics(self) -> Dict[str, Any]:
        """Coleta e retorna métricas atuais do sistema."""
        try:
            metrics = self._collect_system_metrics()
            return {
                "timestamp": metrics.timestamp.isoformat(),
                "cpu_percent": metrics.cpu_percent,
                "memory_percent": metrics.memory_percent,
                "disk_usage": metrics.disk_usage,
                "network_io": metrics.network_io,
                "process_count": metrics.process_count
            }
        except Exception as e:
            self.logger.error(f"Erro ao coletar métricas do sistema: {e}")
            return {}
    
    def collect_trading_metrics(self) -> Dict[str, Any]:
        """Retorna métricas atuais de trading."""
        if not self.trading_metrics_history:
            return {
                "timestamp": datetime.now().isoformat(),
                "active_positions": 0,
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_loss": 0.0,
                "drawdown": 0.0,
                "signal_strength": 0.0
            }
        
        latest = self.trading_metrics_history[-1]
        return {
            "timestamp": latest.timestamp.isoformat(),
            "active_positions": latest.active_positions,
            "total_trades": latest.total_trades,
            "win_rate": latest.win_rate,
            "profit_loss": latest.profit_loss,
            "drawdown": latest.drawdown,
            "signal_strength": latest.signal_strength
        }
    
    def export_metrics(self, filepath: str):
        """Exporta métricas para arquivo JSON."""
        try:
            data = {
                "system_metrics": [
                    {
                        "timestamp": m.timestamp.isoformat(),
                        "cpu_percent": m.cpu_percent,
                        "memory_percent": m.memory_percent,
                        "disk_usage": m.disk_usage,
                        "network_io": m.network_io,
                        "process_count": m.process_count
                    }
                    for m in self.system_metrics_history
                ],
                "trading_metrics": [
                    {
                        "timestamp": m.timestamp.isoformat(),
                        "active_positions": m.active_positions,
                        "total_trades": m.total_trades,
                        "win_rate": m.win_rate,
                        "profit_loss": m.profit_loss,
                        "drawdown": m.drawdown,
                        "signal_strength": m.signal_strength
                    }
                    for m in self.trading_metrics_history
                ]
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Métricas exportadas para {filepath}")
            
        except Exception as e:
            self.logger.error(f"Erro ao exportar métricas: {e}")

# Instância global do monitor
system_monitor = SystemMonitor()

def log_function_performance(func_name: str, execution_time: float, success: bool = True, error: str = None):
    """Loga performance de função."""
    logger = logging.getLogger('performance')
    
    status = "SUCCESS" if success else "ERROR"
    message = f"{func_name} - {status} - {execution_time:.3f}s"
    
    if error:
        message += f" - Error: {error}"
    
    if success:
        logger.info(message)
    else:
        logger.error(message)

def log_trade_event(event_type: str, symbol: str, details: Dict[str, Any]):
    """Loga eventos de trading."""
    logger = logging.getLogger('trading_events')
    
    message = f"{event_type} - {symbol} - {json.dumps(details, ensure_ascii=False)}"
    logger.info(message)

def validate_data_integrity(data: Any, data_type: str, required_fields: List[str] = None) -> bool:
    """Valida integridade dos dados."""
    logger = logging.getLogger('data_validation')
    
    try:
        if data is None:
            logger.error(f"Dados {data_type} são None")
            return False
        
        if hasattr(data, 'empty') and data.empty:
            logger.error(f"Dados {data_type} estão vazios")
            return False
        
        if required_fields and hasattr(data, 'columns'):
            missing_fields = [field for field in required_fields if field not in data.columns]
            if missing_fields:
                logger.error(f"Campos obrigatórios ausentes em {data_type}: {missing_fields}")
                return False
        
        logger.debug(f"Validação de {data_type} passou")
        return True
        
    except Exception as e:
        logger.error(f"Erro na validação de {data_type}: {e}")
        return False