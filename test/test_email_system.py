"""Teste do sistema de notificações por email."""

import sys
import os
from pathlib import Path

# Adicionar o diretório raiz ao path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from monitoring import (
    alert_system, email_notifications,
    AlertLevel, AlertType,
    alert_info, alert_warning, alert_error, alert_critical
)
import time

def test_email_configuration():
    """Testa a configuração do sistema de email."""
    print("=== Teste de Configuração de Email ===")
    
    # Verificar configurações
    from config.settings import EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECIPIENT, SMTP_SERVER, SMTP_PORT
    
    print(f"Servidor SMTP: {SMTP_SERVER}:{SMTP_PORT}")
    print(f"Email remetente: {EMAIL_SENDER}")
    print(f"Email destinatário: {EMAIL_RECIPIENT}")
    print(f"Senha configurada: {'Sim' if EMAIL_PASSWORD else 'Não'}")
    print()

def test_email_service():
    """Testa o serviço de email."""
    print("=== Teste do Serviço de Email ===")
    
    # Iniciar serviço
    email_notifications.start_email_service()
    print("Serviço de email iniciado")
    
    # Enviar email de teste
    print("Enviando email de teste...")
    success = email_notifications.send_test_email()
    
    if success:
        print("✅ Email de teste enviado com sucesso!")
    else:
        print("❌ Falha ao enviar email de teste")
    
    # Aguardar processamento
    time.sleep(3)
    
    # Parar serviço
    email_notifications.stop_email_service()
    print("Serviço de email parado")
    print()

def test_alert_integration():
    """Testa a integração entre alertas e emails."""
    print("=== Teste de Integração Alertas + Email ===")
    
    # Iniciar serviço de email
    email_notifications.start_email_service()
    
    # Criar diferentes tipos de alertas
    print("Criando alerta de informação...")
    alert_info(
        "Teste de Informação",
        "Este é um teste de alerta de informação",
        AlertType.SYSTEM,
        {"teste": True, "timestamp": time.time()}
    )
    
    time.sleep(1)
    
    print("Criando alerta de aviso...")
    alert_warning(
        "Teste de Aviso",
        "Este é um teste de alerta de aviso",
        AlertType.TRADING,
        {"symbol": "EURUSD", "price": 1.0850}
    )
    
    time.sleep(1)
    
    print("Criando alerta de erro...")
    alert_error(
        "Teste de Erro",
        "Este é um teste de alerta de erro",
        AlertType.CONNECTION,
        {"error_code": 500, "retry_count": 3}
    )
    
    time.sleep(1)
    
    print("Criando alerta crítico...")
    alert_critical(
        "Teste Crítico",
        "Este é um teste de alerta crítico",
        AlertType.RISK,
        {"drawdown": 15.5, "max_allowed": 10.0}
    )
    
    # Aguardar processamento dos emails
    print("Aguardando processamento dos emails...")
    time.sleep(5)
    
    # Verificar fila de emails
    queue_size = len(email_notifications.email_queue)
    print(f"Emails na fila: {queue_size}")
    
    # Parar serviço
    email_notifications.stop_email_service()
    print("Serviço de email parado")
    print()

def test_alert_summary():
    """Testa o resumo de alertas."""
    print("=== Teste de Resumo de Alertas ===")
    
    # Obter resumo
    summary = alert_system.get_alert_summary()
    print(f"Resumo de alertas: {summary}")
    
    # Testar envio de resumo diário
    print("Enviando resumo diário...")
    success = email_notifications.send_daily_summary(summary)
    
    if success:
        print("✅ Resumo diário enviado com sucesso!")
    else:
        print("❌ Falha ao enviar resumo diário")
    
    print()

def test_throttling():
    """Testa o sistema de throttling de emails."""
    print("=== Teste de Throttling ===")
    
    email_notifications.start_email_service()
    
    # Enviar múltiplos alertas do mesmo tipo rapidamente
    print("Enviando múltiplos alertas críticos...")
    for i in range(3):
        alert_critical(
            "Teste Throttling",
            f"Alerta crítico #{i+1} para teste de throttling",
            AlertType.SYSTEM,
            {"iteration": i+1}
        )
        time.sleep(0.5)
    
    print("Aguardando processamento...")
    time.sleep(3)
    
    # Verificar quantos emails foram realmente enviados
    print("Verificar logs para confirmar throttling")
    
    email_notifications.stop_email_service()
    print()

def main():
    """Função principal de teste."""
    print("🧪 TESTE DO SISTEMA DE NOTIFICAÇÕES POR EMAIL 🧪")
    print("=" * 50)
    print()
    
    try:
        # Executar testes
        test_email_configuration()
        
        # Perguntar se deve continuar com testes que enviam emails
        response = input("Deseja continuar com os testes que enviam emails? (s/n): ")
        if response.lower() not in ['s', 'sim', 'y', 'yes']:
            print("Testes de envio cancelados pelo usuário.")
            return
        
        test_email_service()
        test_alert_integration()
        test_alert_summary()
        test_throttling()
        
        print("✅ Todos os testes concluídos!")
        print("\n📧 Verifique sua caixa de email para confirmar o recebimento dos alertas.")
        
    except KeyboardInterrupt:
        print("\n⚠️ Testes interrompidos pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro durante os testes: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Garantir que o serviço seja parado
        try:
            email_notifications.stop_email_service()
        except:
            pass

if __name__ == "__main__":
    main()