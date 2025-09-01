"""Sistema de alertas para o bot de trading."""

import logging
import smtplib
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import threading
import time

class AlertLevel(Enum):
    """Níveis de alerta."""
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class AlertType(Enum):
    """Tipos de alerta."""
    SYSTEM = "SYSTEM"
    TRADING = "TRADING"
    CONNECTION = "CONNECTION"
    PERFORMANCE = "PERFORMANCE"
    RISK = "RISK"

@dataclass
class Alert:
    """Estrutura de um alerta."""
    id: str
    timestamp: datetime
    level: AlertLevel
    alert_type: AlertType
    title: str
    message: str
    details: Dict[str, Any]
    acknowledged: bool = False
    resolved: bool = False
    
class AlertSystem:
    """Sistema de alertas com múltiplos canais de notificação."""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.alerts_history: List[Alert] = []
        self.active_alerts: List[Alert] = []
        
        # Configurar logger
        self.logger = logging.getLogger('alert_system')
        self.logger.setLevel(logging.INFO)
        
        # Handler para arquivo de alertas
        alert_handler = logging.FileHandler(
            'logs/alerts.log',
            encoding='utf-8'
        )
        alert_formatter = logging.Formatter(
            '%(asctime)s - ALERT - %(levelname)s - %(message)s'
        )
        alert_handler.setFormatter(alert_formatter)
        self.logger.addHandler(alert_handler)
        
        # Callbacks personalizados
        self.alert_callbacks: Dict[AlertLevel, List[Callable]] = {
            AlertLevel.INFO: [],
            AlertLevel.WARNING: [],
            AlertLevel.ERROR: [],
            AlertLevel.CRITICAL: []
        }
        
        # Configurações de throttling
        self.throttle_config = {
            AlertLevel.INFO: timedelta(minutes=5),
            AlertLevel.WARNING: timedelta(minutes=2),
            AlertLevel.ERROR: timedelta(minutes=1),
            AlertLevel.CRITICAL: timedelta(seconds=30)
        }
        
        self.last_alert_time: Dict[str, datetime] = {}
        
        self.logger.info("Sistema de alertas inicializado")
    
    def create_alert(self, 
                    level: AlertLevel,
                    alert_type: AlertType,
                    title: str,
                    message: str,
                    details: Optional[Dict[str, Any]] = None) -> Alert:
        """Cria um novo alerta."""
        
        alert_id = f"{alert_type.value}_{int(datetime.now().timestamp())}"
        
        alert = Alert(
            id=alert_id,
            timestamp=datetime.now(),
            level=level,
            alert_type=alert_type,
            title=title,
            message=message,
            details=details or {}
        )
        
        # Verificar throttling
        if self._should_throttle(alert):
            self.logger.debug(f"Alerta throttled: {alert_id}")
            return alert
        
        # Adicionar aos históricos
        self.alerts_history.append(alert)
        
        if level in [AlertLevel.ERROR, AlertLevel.CRITICAL]:
            self.active_alerts.append(alert)
        
        # Processar alerta
        self._process_alert(alert)
        
        return alert
    
    def _should_throttle(self, alert: Alert) -> bool:
        """Verifica se o alerta deve ser throttled."""
        throttle_key = f"{alert.alert_type.value}_{alert.title}"
        
        if throttle_key in self.last_alert_time:
            time_diff = alert.timestamp - self.last_alert_time[throttle_key]
            throttle_period = self.throttle_config.get(alert.level, timedelta(minutes=1))
            
            if time_diff < throttle_period:
                return True
        
        self.last_alert_time[throttle_key] = alert.timestamp
        return False
    
    def _process_alert(self, alert: Alert):
        """Processa um alerta através de todos os canais."""
        try:
            # Log do alerta
            log_level = {
                AlertLevel.INFO: logging.INFO,
                AlertLevel.WARNING: logging.WARNING,
                AlertLevel.ERROR: logging.ERROR,
                AlertLevel.CRITICAL: logging.CRITICAL
            }.get(alert.level, logging.INFO)
            
            self.logger.log(
                log_level,
                f"[{alert.alert_type.value}] {alert.title}: {alert.message}"
            )
            
            # Executar callbacks
            for callback in self.alert_callbacks.get(alert.level, []):
                try:
                    callback(alert)
                except Exception as e:
                    self.logger.error(f"Erro em callback de alerta: {e}")
            
            # Notificações específicas por nível
            if alert.level == AlertLevel.CRITICAL:
                self._send_critical_notification(alert)
            elif alert.level == AlertLevel.ERROR:
                self._send_error_notification(alert)
            
        except Exception as e:
            self.logger.error(f"Erro ao processar alerta: {e}")
    
    def _send_critical_notification(self, alert: Alert):
        """Envia notificação para alertas críticos."""
        # Implementar notificações urgentes (email, SMS, etc.)
        self.logger.critical(f"ALERTA CRÍTICO: {alert.title} - {alert.message}")
        
        # Salvar alerta crítico em arquivo separado
        critical_file = Path('logs/critical_alerts.log')
        with open(critical_file, 'a', encoding='utf-8') as f:
            f.write(f"{alert.timestamp.isoformat()} - {alert.title}: {alert.message}\n")
    
    def _send_error_notification(self, alert: Alert):
        """Envia notificação para alertas de erro."""
        self.logger.error(f"ALERTA ERRO: {alert.title} - {alert.message}")
    
    def acknowledge_alert(self, alert_id: str, user: str = "system") -> bool:
        """Reconhece um alerta."""
        for alert in self.active_alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                self.logger.info(f"Alerta {alert_id} reconhecido por {user}")
                return True
        return False
    
    def resolve_alert(self, alert_id: str, user: str = "system") -> bool:
        """Resolve um alerta."""
        for i, alert in enumerate(self.active_alerts):
            if alert.id == alert_id:
                alert.resolved = True
                self.active_alerts.pop(i)
                self.logger.info(f"Alerta {alert_id} resolvido por {user}")
                return True
        return False
    
    def get_active_alerts(self, level: Optional[AlertLevel] = None) -> List[Alert]:
        """Retorna alertas ativos, opcionalmente filtrados por nível."""
        if level:
            return [alert for alert in self.active_alerts if alert.level == level]
        return self.active_alerts.copy()
    
    def get_alert_summary(self) -> Dict[str, Any]:
        """Retorna resumo dos alertas."""
        summary = {
            "total_active": len(self.active_alerts),
            "by_level": {},
            "by_type": {},
            "unacknowledged": 0
        }
        
        for level in AlertLevel:
            summary["by_level"][level.value] = len([
                alert for alert in self.active_alerts if alert.level == level
            ])
        
        for alert_type in AlertType:
            summary["by_type"][alert_type.value] = len([
                alert for alert in self.active_alerts if alert.alert_type == alert_type
            ])
        
        summary["unacknowledged"] = len([
            alert for alert in self.active_alerts if not alert.acknowledged
        ])
        
        return summary
    
    def register_callback(self, level: AlertLevel, callback: Callable[[Alert], None]):
        """Registra callback para nível específico de alerta."""
        self.alert_callbacks[level].append(callback)
        self.logger.info(f"Callback registrado para nível {level.value}")
    
    def export_alerts(self, filepath: str, start_date: Optional[datetime] = None):
        """Exporta histórico de alertas para arquivo JSON."""
        try:
            alerts_to_export = self.alerts_history
            
            if start_date:
                alerts_to_export = [
                    alert for alert in self.alerts_history 
                    if alert.timestamp >= start_date
                ]
            
            data = {
                "export_timestamp": datetime.now().isoformat(),
                "total_alerts": len(alerts_to_export),
                "alerts": [
                    {
                        **asdict(alert),
                        "timestamp": alert.timestamp.isoformat(),
                        "level": alert.level.value,
                        "alert_type": alert.alert_type.value
                    }
                    for alert in alerts_to_export
                ]
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Alertas exportados para {filepath}")
            
        except Exception as e:
            self.logger.error(f"Erro ao exportar alertas: {e}")
    
    def cleanup_old_alerts(self, days: int = 7):
        """Remove alertas antigos do histórico."""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        initial_count = len(self.alerts_history)
        self.alerts_history = [
            alert for alert in self.alerts_history 
            if alert.timestamp > cutoff_date
        ]
        
        removed_count = initial_count - len(self.alerts_history)
        
        if removed_count > 0:
            self.logger.info(f"Removidos {removed_count} alertas antigos")

# Instância global do sistema de alertas
alert_system = AlertSystem()

# Funções de conveniência
def alert_info(title: str, message: str, alert_type: AlertType = AlertType.SYSTEM, details: Dict = None):
    """Cria alerta de informação."""
    return alert_system.create_alert(AlertLevel.INFO, alert_type, title, message, details)

def alert_warning(title: str, message: str, alert_type: AlertType = AlertType.SYSTEM, details: Dict = None):
    """Cria alerta de aviso."""
    return alert_system.create_alert(AlertLevel.WARNING, alert_type, title, message, details)

def alert_error(title: str, message: str, alert_type: AlertType = AlertType.SYSTEM, details: Dict = None):
    """Cria alerta de erro."""
    return alert_system.create_alert(AlertLevel.ERROR, alert_type, title, message, details)

def alert_critical(title: str, message: str, alert_type: AlertType = AlertType.SYSTEM, details: Dict = None):
    """Cria alerta crítico."""
    return alert_system.create_alert(AlertLevel.CRITICAL, alert_type, title, message, details)

# Alertas específicos para trading
def alert_connection_lost(details: Dict = None):
    """Alerta para perda de conexão."""
    return alert_critical(
        "Conexão Perdida",
        "Conexão com MT5 foi perdida",
        AlertType.CONNECTION,
        details
    )

def alert_high_drawdown(drawdown: float, details: Dict = None):
    """Alerta para drawdown alto."""
    return alert_error(
        "Drawdown Alto",
        f"Drawdown atual: {drawdown:.2f}%",
        AlertType.RISK,
        details
    )

def alert_position_limit_reached(current_positions: int, details: Dict = None):
    """Alerta para limite de posições atingido."""
    return alert_warning(
        "Limite de Posições",
        f"Limite de posições atingido: {current_positions}",
        AlertType.TRADING,
        details
    )

def alert_system_overload(cpu: float, memory: float, details: Dict = None):
    """Alerta para sobrecarga do sistema."""
    return alert_error(
        "Sistema Sobrecarregado",
        f"CPU: {cpu:.1f}%, Memória: {memory:.1f}%",
        AlertType.SYSTEM,
        details
    )