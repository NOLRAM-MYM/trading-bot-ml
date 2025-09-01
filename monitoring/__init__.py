"""Módulo de monitoramento e alertas do bot de trading."""

from .alert_system import (
    AlertSystem, Alert, AlertLevel, AlertType,
    alert_system, alert_info, alert_warning, alert_error, alert_critical,
    alert_connection_lost, alert_high_drawdown, alert_position_limit_reached,
    alert_system_overload
)

from .email_notifications import (
    EmailNotificationSystem, EmailTemplate,
    email_notifications, setup_email_alerts
)

# Configurar automaticamente os callbacks de email
setup_email_alerts()

__all__ = [
    # Sistema de alertas
    'AlertSystem', 'Alert', 'AlertLevel', 'AlertType',
    'alert_system', 'alert_info', 'alert_warning', 'alert_error', 'alert_critical',
    'alert_connection_lost', 'alert_high_drawdown', 'alert_position_limit_reached',
    'alert_system_overload',
    
    # Sistema de notificações por email
    'EmailNotificationSystem', 'EmailTemplate',
    'email_notifications', 'setup_email_alerts'
]