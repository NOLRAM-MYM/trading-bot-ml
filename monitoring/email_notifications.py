"""Sistema de notificações por email para alertas do bot de trading."""

import smtplib
import ssl
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
import threading
import time
from dataclasses import dataclass

from config.settings import (
    EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECIPIENT,
    SMTP_SERVER, SMTP_PORT
)
from .alert_system import Alert, AlertLevel, AlertType

@dataclass
class EmailTemplate:
    """Template para emails de alerta."""
    subject_template: str
    body_template: str
    is_html: bool = False

class EmailNotificationSystem:
    """Sistema de notificações por email integrado com o sistema de alertas."""
    
    def __init__(self):
        self.logger = logging.getLogger('email_notifications')
        self.logger.setLevel(logging.INFO)
        
        # Configurações SMTP
        self.smtp_server = SMTP_SERVER
        self.smtp_port = SMTP_PORT
        self.sender_email = EMAIL_SENDER
        self.sender_password = EMAIL_PASSWORD
        self.recipient_email = EMAIL_RECIPIENT
        
        # Templates de email por tipo de alerta
        self.templates = {
            AlertLevel.CRITICAL: EmailTemplate(
                subject_template="🚨 ALERTA CRÍTICO - Trading Bot - {title}",
                body_template="""
                <html>
                <body>
                    <h2 style="color: #dc3545;">🚨 ALERTA CRÍTICO</h2>
                    <p><strong>Título:</strong> {title}</p>
                    <p><strong>Tipo:</strong> {alert_type}</p>
                    <p><strong>Timestamp:</strong> {timestamp}</p>
                    <p><strong>Mensagem:</strong> {message}</p>
                    <hr>
                    <h3>Detalhes:</h3>
                    <pre>{details}</pre>
                    <hr>
                    <p><em>Este é um alerta automático do Trading Bot. Ação imediata pode ser necessária.</em></p>
                </body>
                </html>
                """,
                is_html=True
            ),
            AlertLevel.ERROR: EmailTemplate(
                subject_template="⚠️ ERRO - Trading Bot - {title}",
                body_template="""
                <html>
                <body>
                    <h2 style="color: #fd7e14;">⚠️ ALERTA DE ERRO</h2>
                    <p><strong>Título:</strong> {title}</p>
                    <p><strong>Tipo:</strong> {alert_type}</p>
                    <p><strong>Timestamp:</strong> {timestamp}</p>
                    <p><strong>Mensagem:</strong> {message}</p>
                    <hr>
                    <h3>Detalhes:</h3>
                    <pre>{details}</pre>
                    <hr>
                    <p><em>Este é um alerta automático do Trading Bot.</em></p>
                </body>
                </html>
                """,
                is_html=True
            ),
            AlertLevel.WARNING: EmailTemplate(
                subject_template="⚡ AVISO - Trading Bot - {title}",
                body_template="""
                AVISO - Trading Bot
                
                Título: {title}
                Tipo: {alert_type}
                Timestamp: {timestamp}
                Mensagem: {message}
                
                Detalhes:
                {details}
                
                Este é um alerta automático do Trading Bot.
                """,
                is_html=False
            )
        }
        
        # Controle de throttling para evitar spam
        self.last_email_time = {}
        self.email_throttle_minutes = {
            AlertLevel.CRITICAL: 1,  # 1 minuto
            AlertLevel.ERROR: 5,     # 5 minutos
            AlertLevel.WARNING: 15   # 15 minutos
        }
        
        # Thread pool para envio assíncrono
        self.email_queue = []
        self.email_thread = None
        self.stop_email_thread = False
        
        self.logger.info("Sistema de notificações por email inicializado")
    
    def start_email_service(self):
        """Inicia o serviço de envio de emails em thread separada."""
        if self.email_thread is None or not self.email_thread.is_alive():
            self.stop_email_thread = False
            self.email_thread = threading.Thread(target=self._email_worker, daemon=True)
            self.email_thread.start()
            self.logger.info("Serviço de email iniciado")
    
    def stop_email_service(self):
        """Para o serviço de envio de emails."""
        self.stop_email_thread = True
        if self.email_thread and self.email_thread.is_alive():
            self.email_thread.join(timeout=5)
        self.logger.info("Serviço de email parado")
    
    def _email_worker(self):
        """Worker thread para processar fila de emails."""
        while not self.stop_email_thread:
            try:
                if self.email_queue:
                    alert = self.email_queue.pop(0)
                    self._send_email_sync(alert)
                else:
                    time.sleep(1)  # Aguarda novos emails
            except Exception as e:
                self.logger.error(f"Erro no worker de email: {e}")
                time.sleep(5)  # Aguarda antes de tentar novamente
    
    def send_alert_email(self, alert: Alert) -> bool:
        """Adiciona alerta à fila de envio de email."""
        try:
            # Verificar se deve enviar email para este nível
            if alert.level not in self.templates:
                return False
            
            # Verificar throttling
            if self._should_throttle_email(alert):
                self.logger.debug(f"Email throttled para alerta: {alert.id}")
                return False
            
            # Adicionar à fila
            self.email_queue.append(alert)
            
            # Iniciar serviço se não estiver rodando
            self.start_email_service()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao adicionar email à fila: {e}")
            return False
    
    def _should_throttle_email(self, alert: Alert) -> bool:
        """Verifica se deve fazer throttling do email."""
        throttle_key = f"{alert.level.value}_{alert.alert_type.value}"
        current_time = datetime.now()
        
        if throttle_key in self.last_email_time:
            time_diff = current_time - self.last_email_time[throttle_key]
            throttle_minutes = self.email_throttle_minutes.get(alert.level, 10)
            
            if time_diff.total_seconds() < (throttle_minutes * 60):
                return True
        
        self.last_email_time[throttle_key] = current_time
        return False
    
    def _send_email_sync(self, alert: Alert) -> bool:
        """Envia email de forma síncrona."""
        try:
            template = self.templates.get(alert.level)
            if not template:
                return False
            
            # Preparar dados para o template
            template_data = {
                'title': alert.title,
                'alert_type': alert.alert_type.value,
                'timestamp': alert.timestamp.strftime('%d/%m/%Y %H:%M:%S'),
                'message': alert.message,
                'details': self._format_details(alert.details)
            }
            
            # Criar mensagem
            msg = MIMEMultipart('alternative')
            msg['From'] = self.sender_email
            msg['To'] = self.recipient_email
            msg['Subject'] = template.subject_template.format(**template_data)
            
            # Corpo do email
            body = template.body_template.format(**template_data)
            
            if template.is_html:
                msg.attach(MIMEText(body, 'html', 'utf-8'))
            else:
                msg.attach(MIMEText(body, 'plain', 'utf-8'))
            
            # Enviar email
            context = ssl.create_default_context()
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls(context=context)
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            self.logger.info(f"Email enviado para alerta: {alert.id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao enviar email para alerta {alert.id}: {e}")
            return False
    
    def _format_details(self, details: Dict[str, Any]) -> str:
        """Formata detalhes do alerta para exibição."""
        if not details:
            return "Nenhum detalhe adicional"
        
        formatted = []
        for key, value in details.items():
            formatted.append(f"{key}: {value}")
        
        return "\n".join(formatted)
    
    def send_test_email(self) -> bool:
        """Envia email de teste."""
        try:
            test_alert = Alert(
                id="test_email",
                timestamp=datetime.now(),
                level=AlertLevel.WARNING,
                alert_type=AlertType.SYSTEM,
                title="Teste de Email",
                message="Este é um email de teste do sistema de notificações.",
                details={"status": "teste", "sistema": "trading_bot"}
            )
            
            return self._send_email_sync(test_alert)
            
        except Exception as e:
            self.logger.error(f"Erro ao enviar email de teste: {e}")
            return False
    
    def send_daily_summary(self, alerts_summary: Dict[str, Any]) -> bool:
        """Envia resumo diário de alertas."""
        try:
            subject = f"📊 Resumo Diário - Trading Bot - {datetime.now().strftime('%d/%m/%Y')}"
            
            body = f"""
            <html>
            <body>
                <h2>📊 Resumo Diário do Trading Bot</h2>
                <p><strong>Data:</strong> {datetime.now().strftime('%d/%m/%Y')}</p>
                
                <h3>Alertas Ativos:</h3>
                <ul>
                    <li>Total: {alerts_summary.get('total_active', 0)}</li>
                    <li>Críticos: {alerts_summary.get('by_level', {}).get('CRITICAL', 0)}</li>
                    <li>Erros: {alerts_summary.get('by_level', {}).get('ERROR', 0)}</li>
                    <li>Avisos: {alerts_summary.get('by_level', {}).get('WARNING', 0)}</li>
                </ul>
                
                <h3>Por Tipo:</h3>
                <ul>
                    <li>Sistema: {alerts_summary.get('by_type', {}).get('SYSTEM', 0)}</li>
                    <li>Trading: {alerts_summary.get('by_type', {}).get('TRADING', 0)}</li>
                    <li>Conexão: {alerts_summary.get('by_type', {}).get('CONNECTION', 0)}</li>
                    <li>Performance: {alerts_summary.get('by_type', {}).get('PERFORMANCE', 0)}</li>
                    <li>Risco: {alerts_summary.get('by_type', {}).get('RISK', 0)}</li>
                </ul>
                
                <p>Não reconhecidos: {alerts_summary.get('unacknowledged', 0)}</p>
                
                <hr>
                <p><em>Resumo automático do Trading Bot</em></p>
            </body>
            </html>
            """
            
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = self.recipient_email
            msg['Subject'] = subject
            msg.attach(MIMEText(body, 'html', 'utf-8'))
            
            context = ssl.create_default_context()
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls(context=context)
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            self.logger.info("Resumo diário enviado por email")
            return True
            
        except Exception as e:
            self.logger.error(f"Erro ao enviar resumo diário: {e}")
            return False

# Instância global do sistema de notificações
email_notifications = EmailNotificationSystem()

# Função para integrar com o sistema de alertas
def setup_email_alerts():
    """Configura callbacks de email no sistema de alertas."""
    from .alert_system import alert_system
    
    # Registrar callbacks para níveis que devem enviar email
    alert_system.register_callback(AlertLevel.CRITICAL, email_notifications.send_alert_email)
    alert_system.register_callback(AlertLevel.ERROR, email_notifications.send_alert_email)
    alert_system.register_callback(AlertLevel.WARNING, email_notifications.send_alert_email)
    
    logging.getLogger('email_notifications').info("Callbacks de email registrados no sistema de alertas")