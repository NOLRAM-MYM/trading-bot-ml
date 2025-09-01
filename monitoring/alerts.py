"""Sistema de alertas por email e notificações."""

import logging
import smtplib
import threading
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from queue import Queue, Empty
import json

from config.settings import EMAIL_CONFIG
from config.constants import EMAIL_SUBJECTS

logger = logging.getLogger(__name__)

@dataclass
class Alert:
    """Estrutura de um alerta."""
    subject: str
    message: str
    alert_type: str
    timestamp: datetime
    priority: str = "medium"  # low, medium, high, critical
    recipient: Optional[str] = None
    sent: bool = False
    retry_count: int = 0
    max_retries: int = 3

class AlertManager:
    """Gerenciador de alertas e notificações."""
    
    def __init__(self):
        """
        Inicializa o gerenciador de alertas.
        """
        self.alert_queue = Queue()
        self.sent_alerts = []
        self.is_running = False
        self.worker_thread = None
        
        # Configurações de throttling
        self.alert_cooldown = {}  # Para evitar spam de alertas
        self.cooldown_periods = {
            "drawdown": timedelta(minutes=15),
            "consecutive_losses": timedelta(minutes=10),
            "daily_limit": timedelta(minutes=30),
            "connection_error": timedelta(minutes=5),
            "trade_error": timedelta(minutes=2),
            "system_error": timedelta(minutes=5)
        }
        
        # Configurações de email
        self.email_enabled = EMAIL_CONFIG.get('enabled', False)
        self.smtp_server = EMAIL_CONFIG.get('smtp_server')
        self.smtp_port = EMAIL_CONFIG.get('smtp_port', 587)
        self.email_user = EMAIL_CONFIG.get('email')
        self.email_password = EMAIL_CONFIG.get('password')
        self.default_recipient = EMAIL_CONFIG.get('recipient')
        
        logger.info("AlertManager inicializado")
    
    def start(self) -> bool:
        """
        Inicia o processamento de alertas.
        
        Returns:
            True se iniciou com sucesso
        """
        try:
            if self.is_running:
                logger.warning("AlertManager já está rodando")
                return True
            
            self.is_running = True
            self.worker_thread = threading.Thread(target=self._process_alerts, daemon=True)
            self.worker_thread.start()
            
            logger.info("AlertManager iniciado")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao iniciar AlertManager: {e}")
            return False
    
    def stop(self) -> bool:
        """
        Para o processamento de alertas.
        
        Returns:
            True se parou com sucesso
        """
        try:
            self.is_running = False
            
            if self.worker_thread and self.worker_thread.is_alive():
                self.worker_thread.join(timeout=5)
            
            logger.info("AlertManager parado")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao parar AlertManager: {e}")
            return False
    
    def send_alert(self, subject: str, message: str, alert_type: str = "general",
                   priority: str = "medium", recipient: Optional[str] = None) -> bool:
        """
        Envia um alerta.
        
        Args:
            subject: Assunto do alerta
            message: Mensagem do alerta
            alert_type: Tipo do alerta
            priority: Prioridade (low, medium, high, critical)
            recipient: Destinatário específico
            
        Returns:
            True se o alerta foi enfileirado
        """
        try:
            # Verifica cooldown
            if self._is_in_cooldown(alert_type):
                logger.debug(f"Alerta {alert_type} em cooldown, ignorando")
                return False
            
            # Cria alerta
            alert = Alert(
                subject=subject,
                message=message,
                alert_type=alert_type,
                timestamp=datetime.now(),
                priority=priority,
                recipient=recipient or self.default_recipient
            )
            
            # Adiciona à fila
            self.alert_queue.put(alert)
            
            # Atualiza cooldown
            self._update_cooldown(alert_type)
            
            logger.info(f"Alerta enfileirado: {alert_type} - {subject}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao enviar alerta: {e}")
            return False
    
    def send_trade_alert(self, trade_info: Dict[str, Any], alert_type: str = "trade_opened") -> bool:
        """
        Envia alerta específico de trade.
        
        Args:
            trade_info: Informações do trade
            alert_type: Tipo do alerta (trade_opened, trade_closed, etc.)
            
        Returns:
            True se enviou com sucesso
        """
        try:
            if alert_type == "trade_opened":
                subject = EMAIL_SUBJECTS["TRADE_OPENED"]
                message = self._format_trade_opened_message(trade_info)
            elif alert_type == "trade_closed":
                subject = EMAIL_SUBJECTS["TRADE_CLOSED"]
                message = self._format_trade_closed_message(trade_info)
            elif alert_type == "trade_error":
                subject = EMAIL_SUBJECTS["TRADE_ERROR"]
                message = self._format_trade_error_message(trade_info)
            else:
                subject = f"Alerta de Trade - {alert_type}"
                message = f"Informações do trade: {json.dumps(trade_info, indent=2, default=str)}"
            
            return self.send_alert(subject, message, alert_type, "medium")
            
        except Exception as e:
            logger.error(f"Erro ao enviar alerta de trade: {e}")
            return False
    
    def send_system_alert(self, error_info: Dict[str, Any], alert_type: str = "system_error") -> bool:
        """
        Envia alerta de sistema.
        
        Args:
            error_info: Informações do erro
            alert_type: Tipo do alerta
            
        Returns:
            True se enviou com sucesso
        """
        try:
            subject = EMAIL_SUBJECTS.get("SYSTEM_ERROR", "Erro do Sistema")
            message = self._format_system_error_message(error_info)
            
            priority = "high" if "critical" in str(error_info).lower() else "medium"
            
            return self.send_alert(subject, message, alert_type, priority)
            
        except Exception as e:
            logger.error(f"Erro ao enviar alerta de sistema: {e}")
            return False
    
    def send_performance_alert(self, metrics: Dict[str, Any], alert_type: str = "performance") -> bool:
        """
        Envia alerta de performance.
        
        Args:
            metrics: Métricas de performance
            alert_type: Tipo do alerta
            
        Returns:
            True se enviou com sucesso
        """
        try:
            subject = EMAIL_SUBJECTS.get("PERFORMANCE_ALERT", "Alerta de Performance")
            message = self._format_performance_message(metrics)
            
            # Determina prioridade baseada nas métricas
            priority = "medium"
            if metrics.get('current_drawdown', 0) > 0.15:  # 15%
                priority = "high"
            elif metrics.get('current_consecutive_losses', 0) > 10:
                priority = "high"
            
            return self.send_alert(subject, message, alert_type, priority)
            
        except Exception as e:
            logger.error(f"Erro ao enviar alerta de performance: {e}")
            return False
    
    def _process_alerts(self) -> None:
        """
        Processa alertas na fila.
        """
        logger.info("Processamento de alertas iniciado")
        
        while self.is_running:
            try:
                # Obtém alerta da fila (timeout de 1 segundo)
                alert = self.alert_queue.get(timeout=1)
                
                # Processa o alerta
                success = self._send_email_alert(alert)
                
                if success:
                    alert.sent = True
                    self.sent_alerts.append(alert)
                    logger.info(f"Alerta enviado: {alert.subject}")
                else:
                    # Tenta reenviar se não excedeu o limite
                    alert.retry_count += 1
                    if alert.retry_count < alert.max_retries:
                        logger.warning(f"Reenfileirando alerta para retry: {alert.subject}")
                        self.alert_queue.put(alert)
                    else:
                        logger.error(f"Alerta falhou após {alert.max_retries} tentativas: {alert.subject}")
                
                self.alert_queue.task_done()
                
            except Empty:
                # Timeout normal, continua o loop
                continue
            except Exception as e:
                logger.error(f"Erro no processamento de alertas: {e}")
                time.sleep(1)
        
        logger.info("Processamento de alertas finalizado")
    
    def _send_email_alert(self, alert: Alert) -> bool:
        """
        Envia alerta por email.
        
        Args:
            alert: Alerta a ser enviado
            
        Returns:
            True se enviou com sucesso
        """
        try:
            if not self.email_enabled:
                logger.debug("Email desabilitado, simulando envio")
                return True
            
            if not all([self.smtp_server, self.email_user, self.email_password, alert.recipient]):
                logger.error("Configurações de email incompletas")
                return False
            
            # Cria mensagem
            msg = MIMEMultipart()
            msg['From'] = self.email_user
            msg['To'] = alert.recipient
            msg['Subject'] = f"[{alert.priority.upper()}] {alert.subject}"
            
            # Corpo da mensagem
            body = self._format_email_body(alert)
            msg.attach(MIMEText(body, 'html'))
            
            # Envia email
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.email_user, self.email_password)
                server.send_message(msg)
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao enviar email: {e}")
            return False
    
    def _format_email_body(self, alert: Alert) -> str:
        """
        Formata o corpo do email.
        
        Args:
            alert: Alerta
            
        Returns:
            HTML do corpo do email
        """
        priority_colors = {
            "low": "#28a745",
            "medium": "#ffc107", 
            "high": "#fd7e14",
            "critical": "#dc3545"
        }
        
        color = priority_colors.get(alert.priority, "#6c757d")
        
        # Preparar a mensagem formatada
        formatted_message = alert.message.replace('\n', '<br>')
        current_time = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
        alert_time = alert.timestamp.strftime('%d/%m/%Y %H:%M:%S')
        
        html = f"""
        <html>
        <body style="font-family: Arial, sans-serif; margin: 20px;">
            <div style="border-left: 4px solid {color}; padding-left: 20px;">
                <h2 style="color: {color}; margin-top: 0;">{alert.subject}</h2>
                <p><strong>Tipo:</strong> {alert.alert_type}</p>
                <p><strong>Prioridade:</strong> <span style="color: {color}; font-weight: bold;">{alert.priority.upper()}</span></p>
                <p><strong>Timestamp:</strong> {alert_time}</p>
                <hr style="border: 1px solid #eee;">
                <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px;">
                    {formatted_message}
                </div>
            </div>
            <br>
            <p style="font-size: 12px; color: #6c757d;">
                Este é um alerta automático do Trading Bot.<br>
                Timestamp: {current_time}
            </p>
        </body>
        </html>
        """
        
        return html
    
    def _format_trade_opened_message(self, trade_info: Dict[str, Any]) -> str:
        """
        Formata mensagem de trade aberto.
        
        Args:
            trade_info: Informações do trade
            
        Returns:
            Mensagem formatada
        """
        return (
            "<strong>Nova posição aberta:</strong><br><br>"
            "<strong>Símbolo:</strong> " + str(trade_info.get('symbol', 'N/A')) + "<br>"
            "<strong>Tipo:</strong> " + str(trade_info.get('type', 'N/A')) + "<br>"
            "<strong>Volume:</strong> " + str(trade_info.get('volume', 'N/A')) + "<br>"
            "<strong>Preço de Abertura:</strong> " + str(trade_info.get('open_price', 'N/A')) + "<br>"
            "<strong>Stop Loss:</strong> " + str(trade_info.get('sl', 'N/A')) + "<br>"
            "<strong>Take Profit:</strong> " + str(trade_info.get('tp', 'N/A')) + "<br>"
            "<strong>Ticket:</strong> " + str(trade_info.get('ticket', 'N/A')) + "<br>"
            "<strong>Horário:</strong> " + str(trade_info.get('open_time', 'N/A')) + "<br>"
        )
    
    def _format_trade_closed_message(self, trade_info: Dict[str, Any]) -> str:
        """
        Formata mensagem de trade fechado.
        
        Args:
            trade_info: Informações do trade
            
        Returns:
            Mensagem formatada
        """
        profit = trade_info.get('unrealized_pnl', 0)
        profit_color = "green" if profit >= 0 else "red"
        profit_symbol = "+" if profit >= 0 else ""
        
        return (
            "<strong>Posição fechada:</strong><br><br>"
            "<strong>Símbolo:</strong> " + str(trade_info.get('symbol', 'N/A')) + "<br>"
            "<strong>Tipo:</strong> " + str(trade_info.get('type', 'N/A')) + "<br>"
            "<strong>Volume:</strong> " + str(trade_info.get('volume', 'N/A')) + "<br>"
            "<strong>Preço de Abertura:</strong> " + str(trade_info.get('open_price', 'N/A')) + "<br>"
            "<strong>Preço de Fechamento:</strong> " + str(trade_info.get('current_price', 'N/A')) + "<br>"
            "<strong>Duração:</strong> " + str(trade_info.get('duration', 'N/A')) + "<br>"
            "<strong>Resultado:</strong> <span style='color: " + profit_color + "; font-weight: bold;'>" + profit_symbol + str(round(profit, 2)) + " USD</span><br>"
            "<strong>Swap:</strong> " + str(trade_info.get('swap', 'N/A')) + "<br>"
            "<strong>Comissão:</strong> " + str(trade_info.get('commission', 'N/A')) + "<br>"
            "<strong>Ticket:</strong> " + str(trade_info.get('ticket', 'N/A')) + "<br>"
        )
    
    def _format_trade_error_message(self, error_info: Dict[str, Any]) -> str:
        """
        Formata mensagem de erro de trade.
        
        Args:
            error_info: Informações do erro
            
        Returns:
            Mensagem formatada
        """
        return (
            "<strong>Erro no processamento de trade:</strong><br><br>"
            "<strong>Símbolo:</strong> " + str(error_info.get('symbol', 'N/A')) + "<br>"
            "<strong>Operação:</strong> " + str(error_info.get('operation', 'N/A')) + "<br>"
            "<strong>Erro:</strong> " + str(error_info.get('error', 'N/A')) + "<br>"
            "<strong>Código do Erro:</strong> " + str(error_info.get('error_code', 'N/A')) + "<br>"
            "<strong>Detalhes:</strong> " + str(error_info.get('details', 'N/A')) + "<br>"
            "<strong>Timestamp:</strong> " + str(error_info.get('timestamp', 'N/A')) + "<br>"
        )
    
    def _format_system_error_message(self, error_info: Dict[str, Any]) -> str:
        """
        Formata mensagem de erro de sistema.
        
        Args:
            error_info: Informações do erro
            
        Returns:
            Mensagem formatada
        """
        return (
            "<strong>Erro do sistema detectado:</strong><br><br>"
            "<strong>Componente:</strong> " + str(error_info.get('component', 'N/A')) + "<br>"
            "<strong>Erro:</strong> " + str(error_info.get('error', 'N/A')) + "<br>"
            "<strong>Severidade:</strong> " + str(error_info.get('severity', 'N/A')) + "<br>"
            "<strong>Stack Trace:</strong><br>"
            "<pre style='background-color: #f1f1f1; padding: 10px; font-size: 12px;'>" + str(error_info.get('stack_trace', 'N/A')) + "</pre>"
            "<strong>Timestamp:</strong> " + str(error_info.get('timestamp', 'N/A')) + "<br>"
        )
    
    def _format_performance_message(self, metrics: Dict[str, Any]) -> str:
        """
        Formata mensagem de performance.
        
        Args:
            metrics: Métricas de performance
            
        Returns:
            Mensagem formatada
        """
        return (
            "<strong>Relatório de Performance:</strong><br><br>"
            "<strong>Período:</strong> " + str(metrics.get('period', 'N/A')) + "<br>"
            "<strong>Total de Trades:</strong> " + str(metrics.get('total_trades', 0)) + "<br>"
            "<strong>Trades Vencedores:</strong> " + str(metrics.get('winning_trades', 0)) + "<br>"
            "<strong>Trades Perdedores:</strong> " + str(metrics.get('losing_trades', 0)) + "<br>"
            "<strong>Taxa de Acerto:</strong> " + str(round(metrics.get('win_rate', 0), 2)) + "%<br>"
            "<strong>Profit/Loss Total:</strong> $" + str(round(metrics.get('total_pnl', 0), 2)) + "<br>"
            "<strong>Drawdown Máximo:</strong> " + str(round(metrics.get('max_drawdown', 0), 2)) + "%<br>"
            "<strong>Sharpe Ratio:</strong> " + str(round(metrics.get('sharpe_ratio', 0), 2)) + "<br>"
            "<strong>Timestamp:</strong> " + str(metrics.get('timestamp', 'N/A')) + "<br>"
        )
    
    def _is_in_cooldown(self, alert_type: str) -> bool:
        """
        Verifica se o tipo de alerta está em cooldown.
        
        Args:
            alert_type: Tipo do alerta
            
        Returns:
            True se está em cooldown
        """
        if alert_type not in self.alert_cooldown:
            return False
        
        last_sent = self.alert_cooldown[alert_type]
        cooldown_period = self.cooldown_periods.get(alert_type, timedelta(minutes=5))
        
        return datetime.now() - last_sent < cooldown_period
    
    def _update_cooldown(self, alert_type: str) -> None:
        """
        Atualiza o cooldown do tipo de alerta.
        
        Args:
            alert_type: Tipo do alerta
        """
        self.alert_cooldown[alert_type] = datetime.now()
    
    def get_alert_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Obtém histórico de alertas.
        
        Args:
            hours: Número de horas para buscar
            
        Returns:
            Lista de alertas
        """
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            
            recent_alerts = [
                {
                    'subject': alert.subject,
                    'message': alert.message,
                    'alert_type': alert.alert_type,
                    'priority': alert.priority,
                    'timestamp': alert.timestamp.isoformat(),
                    'sent': alert.sent,
                    'retry_count': alert.retry_count
                }
                for alert in self.sent_alerts
                if alert.timestamp >= cutoff_time
            ]
            
            return recent_alerts
            
        except Exception as e:
            logger.error(f"Erro ao obter histórico de alertas: {e}")
            return []
    
    def clear_alert_history(self) -> bool:
        """
        Limpa o histórico de alertas.
        
        Returns:
            True se limpou com sucesso
        """
        try:
            self.sent_alerts.clear()
            logger.info("Histórico de alertas limpo")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao limpar histórico: {e}")
            return False
    
    def get_queue_status(self) -> Dict[str, Any]:
        """
        Obtém status da fila de alertas.
        
        Returns:
            Status da fila
        """
        return {
            'queue_size': self.alert_queue.qsize(),
            'is_running': self.is_running,
            'email_enabled': self.email_enabled,
            'sent_alerts_count': len(self.sent_alerts),
            'cooldown_active': list(self.alert_cooldown.keys())
        }
    
    def test_email_connection(self) -> bool:
        """
        Testa a conexão de email.
        
        Returns:
            True se a conexão funciona
        """
        try:
            if not self.email_enabled:
                logger.info("Email desabilitado")
                return False
            
            if not all([self.smtp_server, self.email_user, self.email_password]):
                logger.error("Configurações de email incompletas")
                return False
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.email_user, self.email_password)
            
            logger.info("Conexão de email testada com sucesso")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao testar conexão de email: {e}")
            return False