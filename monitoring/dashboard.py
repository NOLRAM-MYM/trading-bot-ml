"""Dashboard de monitoramento em tempo real para o bot de trading."""

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from pathlib import Path
import threading
import time
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import plotly.graph_objs as go
import plotly.utils
import pandas as pd

try:
    from .system_monitor import SystemMonitor
except ImportError:
    # Fallback para execução direta do módulo
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from monitoring.system_monitor import SystemMonitor
try:
    from .alert_system import alert_system, AlertLevel, AlertType
except ImportError:
    # Fallback para execução direta do módulo
    from monitoring.alert_system import alert_system, AlertLevel, AlertType

class TradingDashboard:
    """Dashboard web para monitoramento do sistema de trading."""
    
    def __init__(self, host='localhost', port=5000):
        self.app = Flask(__name__, template_folder='templates')
        self.app.config['SECRET_KEY'] = 'trading_dashboard_secret'
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        self.host = host
        self.port = port
        self.system_monitor = SystemMonitor()
        
        # Configurar logger
        self.logger = logging.getLogger('dashboard')
        self.logger.setLevel(logging.INFO)
        
        # Estado do dashboard
        self.is_running = False
        self.update_thread = None
        
        # Configurar rotas
        self._setup_routes()
        self._setup_socketio_events()
        
        self.logger.info("Dashboard inicializado")
    
    def _setup_routes(self):
        """Configura as rotas do Flask."""
        
        @self.app.route('/')
        def index():
            """Página principal do dashboard."""
            return render_template('dashboard.html')
        
        @self.app.route('/api/system_metrics')
        def get_system_metrics():
            """API para métricas do sistema."""
            try:
                metrics = self.system_monitor.get_current_metrics()
                return jsonify({
                    'success': True,
                    'data': metrics,
                    'timestamp': datetime.now().isoformat()
                })
            except Exception as e:
                self.logger.error(f"Erro ao obter métricas: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/trading_metrics')
        def get_trading_metrics():
            """API para métricas de trading."""
            try:
                # Simular métricas de trading (integrar com sistema real)
                metrics = {
                    'total_trades': 150,
                    'winning_trades': 95,
                    'losing_trades': 55,
                    'win_rate': 63.33,
                    'total_pnl': 2450.75,
                    'current_drawdown': 5.2,
                    'max_drawdown': 12.8,
                    'active_positions': 3,
                    'daily_pnl': 125.30,
                    'weekly_pnl': 890.45,
                    'monthly_pnl': 2450.75
                }
                
                return jsonify({
                    'success': True,
                    'data': metrics,
                    'timestamp': datetime.now().isoformat()
                })
            except Exception as e:
                self.logger.error(f"Erro ao obter métricas de trading: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/alerts')
        def get_alerts():
            """API para alertas ativos."""
            try:
                active_alerts = alert_system.get_active_alerts()
                alert_summary = alert_system.get_alert_summary()
                
                alerts_data = []
                for alert in active_alerts:
                    alerts_data.append({
                        'id': alert.id,
                        'timestamp': alert.timestamp.isoformat(),
                        'level': alert.level.value,
                        'type': alert.alert_type.value,
                        'title': alert.title,
                        'message': alert.message,
                        'acknowledged': alert.acknowledged,
                        'resolved': alert.resolved
                    })
                
                return jsonify({
                    'success': True,
                    'data': {
                        'alerts': alerts_data,
                        'summary': alert_summary
                    },
                    'timestamp': datetime.now().isoformat()
                })
            except Exception as e:
                self.logger.error(f"Erro ao obter alertas: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/performance_chart')
        def get_performance_chart():
            """API para gráfico de performance."""
            try:
                # Gerar dados de exemplo para o gráfico
                dates = pd.date_range(
                    start=datetime.now() - timedelta(days=30),
                    end=datetime.now(),
                    freq='D'
                )
                
                # Simular curva de equity
                import numpy as np
                np.random.seed(42)
                returns = np.random.normal(0.001, 0.02, len(dates))
                equity_curve = 10000 * (1 + returns).cumprod()
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=equity_curve,
                    mode='lines',
                    name='Equity Curve',
                    line=dict(color='#00ff88', width=2)
                ))
                
                fig.update_layout(
                    title='Curva de Equity - Últimos 30 Dias',
                    xaxis_title='Data',
                    yaxis_title='Valor da Conta',
                    template='plotly_dark',
                    height=400
                )
                
                graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
                
                return jsonify({
                    'success': True,
                    'data': graphJSON,
                    'timestamp': datetime.now().isoformat()
                })
            except Exception as e:
                self.logger.error(f"Erro ao gerar gráfico: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/acknowledge_alert', methods=['POST'])
        def acknowledge_alert():
            """API para reconhecer alerta."""
            try:
                data = request.get_json()
                alert_id = data.get('alert_id')
                user = data.get('user', 'dashboard')
                
                success = alert_system.acknowledge_alert(alert_id, user)
                
                return jsonify({
                    'success': success,
                    'message': 'Alerta reconhecido' if success else 'Alerta não encontrado'
                })
            except Exception as e:
                self.logger.error(f"Erro ao reconhecer alerta: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
    
    def _setup_socketio_events(self):
        """Configura eventos do SocketIO para atualizações em tempo real."""
        
        @self.socketio.on('connect')
        def handle_connect():
            """Cliente conectado."""
            self.logger.info("Cliente conectado ao dashboard")
            emit('status', {'message': 'Conectado ao dashboard'})
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            """Cliente desconectado."""
            self.logger.info("Cliente desconectado do dashboard")
        
        @self.socketio.on('request_update')
        def handle_request_update():
            """Cliente solicitou atualização."""
            self._send_real_time_update()
    
    def _send_real_time_update(self):
        """Envia atualização em tempo real para todos os clientes."""
        try:
            # Obter métricas atuais
            system_metrics = self.system_monitor.get_current_metrics()
            active_alerts = alert_system.get_active_alerts()
            
            # Preparar dados para envio
            update_data = {
                'timestamp': datetime.now().isoformat(),
                'system_metrics': system_metrics,
                'alert_count': len(active_alerts),
                'critical_alerts': len([a for a in active_alerts if a.level == AlertLevel.CRITICAL])
            }
            
            # Enviar para todos os clientes conectados
            self.socketio.emit('real_time_update', update_data)
            
        except Exception as e:
            self.logger.error(f"Erro ao enviar atualização: {e}")
    
    def _update_loop(self):
        """Loop de atualização em background."""
        while self.is_running:
            try:
                self._send_real_time_update()
                time.sleep(5)  # Atualizar a cada 5 segundos
            except Exception as e:
                self.logger.error(f"Erro no loop de atualização: {e}")
                time.sleep(10)
    
    def start(self, debug=False):
        """Inicia o dashboard."""
        try:
            self.is_running = True
            
            # Iniciar thread de atualização
            self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
            self.update_thread.start()
            
            self.logger.info(f"Dashboard iniciado em http://{self.host}:{self.port}")
            
            # Iniciar servidor Flask-SocketIO
            self.socketio.run(
                self.app,
                host=self.host,
                port=self.port,
                debug=debug,
                allow_unsafe_werkzeug=True
            )
            
        except Exception as e:
            self.logger.error(f"Erro ao iniciar dashboard: {e}")
            self.stop()
    
    def stop(self):
        """Para o dashboard."""
        self.is_running = False
        if self.update_thread and self.update_thread.is_alive():
            self.update_thread.join(timeout=5)
        
        self.logger.info("Dashboard parado")
    
    def create_html_template(self):
        """Cria template HTML para o dashboard."""
        template_dir = Path('monitoring/templates')
        template_dir.mkdir(exist_ok=True)
        
        html_content = '''
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trading Bot Dashboard</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #1a1a1a;
            color: #ffffff;
            line-height: 1.6;
        }
        
        .header {
            background: #2d2d2d;
            padding: 1rem 2rem;
            border-bottom: 2px solid #00ff88;
        }
        
        .header h1 {
            color: #00ff88;
            font-size: 2rem;
        }
        
        .status {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 20px;
            font-size: 0.8rem;
            margin-left: 1rem;
        }
        
        .status.online {
            background: #00ff88;
            color: #000;
        }
        
        .status.offline {
            background: #ff4444;
            color: #fff;
        }
        
        .dashboard {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 2rem;
            padding: 2rem;
            max-width: 1400px;
            margin: 0 auto;
        }
        
        .card {
            background: #2d2d2d;
            border-radius: 10px;
            padding: 1.5rem;
            border: 1px solid #444;
        }
        
        .card h3 {
            color: #00ff88;
            margin-bottom: 1rem;
            font-size: 1.2rem;
        }
        
        .metric {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.5rem 0;
            border-bottom: 1px solid #444;
        }
        
        .metric:last-child {
            border-bottom: none;
        }
        
        .metric-value {
            font-weight: bold;
            font-size: 1.1rem;
        }
        
        .metric-value.good {
            color: #00ff88;
        }
        
        .metric-value.warning {
            color: #ffaa00;
        }
        
        .metric-value.danger {
            color: #ff4444;
        }
        
        .chart-container {
            grid-column: span 2;
            height: 400px;
        }
        
        .alerts {
            grid-column: span 3;
        }
        
        .alert-item {
            background: #3d3d3d;
            margin: 0.5rem 0;
            padding: 1rem;
            border-radius: 5px;
            border-left: 4px solid;
        }
        
        .alert-item.critical {
            border-left-color: #ff4444;
        }
        
        .alert-item.error {
            border-left-color: #ff8800;
        }
        
        .alert-item.warning {
            border-left-color: #ffaa00;
        }
        
        .alert-item.info {
            border-left-color: #0088ff;
        }
        
        .alert-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }
        
        .alert-title {
            font-weight: bold;
        }
        
        .alert-time {
            font-size: 0.8rem;
            color: #aaa;
        }
        
        .btn {
            background: #00ff88;
            color: #000;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            cursor: pointer;
            font-weight: bold;
        }
        
        .btn:hover {
            background: #00cc6a;
        }
        
        .loading {
            text-align: center;
            color: #aaa;
            padding: 2rem;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Trading Bot Dashboard</h1>
        <span id="status" class="status offline">Desconectado</span>
    </div>
    
    <div class="dashboard">
        <!-- Métricas do Sistema -->
        <div class="card">
            <h3>Sistema</h3>
            <div id="system-metrics" class="loading">Carregando...</div>
        </div>
        
        <!-- Métricas de Trading -->
        <div class="card">
            <h3>Trading</h3>
            <div id="trading-metrics" class="loading">Carregando...</div>
        </div>
        
        <!-- Resumo de Alertas -->
        <div class="card">
            <h3>Alertas</h3>
            <div id="alert-summary" class="loading">Carregando...</div>
        </div>
        
        <!-- Gráfico de Performance -->
        <div class="card chart-container">
            <h3>Performance</h3>
            <div id="performance-chart" class="loading">Carregando gráfico...</div>
        </div>
        
        <!-- Lista de Alertas -->
        <div class="card alerts">
            <h3>Alertas Ativos</h3>
            <div id="alerts-list" class="loading">Carregando alertas...</div>
        </div>
    </div>
    
    <script>
        // Conectar ao SocketIO
        const socket = io();
        
        socket.on('connect', function() {
            document.getElementById('status').textContent = 'Conectado';
            document.getElementById('status').className = 'status online';
            loadInitialData();
        });
        
        socket.on('disconnect', function() {
            document.getElementById('status').textContent = 'Desconectado';
            document.getElementById('status').className = 'status offline';
        });
        
        socket.on('real_time_update', function(data) {
            updateSystemMetrics(data.system_metrics);
        });
        
        function loadInitialData() {
            loadSystemMetrics();
            loadTradingMetrics();
            loadAlerts();
            loadPerformanceChart();
        }
        
        function loadSystemMetrics() {
            fetch('/api/system_metrics')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        updateSystemMetrics(data.data);
                    }
                })
                .catch(error => console.error('Erro ao carregar métricas do sistema:', error));
        }
        
        function updateSystemMetrics(metrics) {
            const container = document.getElementById('system-metrics');
            container.innerHTML = `
                <div class="metric">
                    <span>CPU</span>
                    <span class="metric-value ${metrics.cpu_percent > 80 ? 'danger' : metrics.cpu_percent > 60 ? 'warning' : 'good'}">
                        ${metrics.cpu_percent.toFixed(1)}%
                    </span>
                </div>
                <div class="metric">
                    <span>Memória</span>
                    <span class="metric-value ${metrics.memory_percent > 80 ? 'danger' : metrics.memory_percent > 60 ? 'warning' : 'good'}">
                        ${metrics.memory_percent.toFixed(1)}%
                    </span>
                </div>
                <div class="metric">
                    <span>Disco</span>
                    <span class="metric-value ${metrics.disk_percent > 90 ? 'danger' : metrics.disk_percent > 75 ? 'warning' : 'good'}">
                        ${metrics.disk_percent.toFixed(1)}%
                    </span>
                </div>
            `;
        }
        
        function loadTradingMetrics() {
            fetch('/api/trading_metrics')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        updateTradingMetrics(data.data);
                    }
                })
                .catch(error => console.error('Erro ao carregar métricas de trading:', error));
        }
        
        function updateTradingMetrics(metrics) {
            const container = document.getElementById('trading-metrics');
            container.innerHTML = `
                <div class="metric">
                    <span>Win Rate</span>
                    <span class="metric-value ${metrics.win_rate > 60 ? 'good' : metrics.win_rate > 45 ? 'warning' : 'danger'}">
                        ${metrics.win_rate.toFixed(1)}%
                    </span>
                </div>
                <div class="metric">
                    <span>P&L Total</span>
                    <span class="metric-value ${metrics.total_pnl > 0 ? 'good' : 'danger'}">
                        $${metrics.total_pnl.toFixed(2)}
                    </span>
                </div>
                <div class="metric">
                    <span>Drawdown</span>
                    <span class="metric-value ${metrics.current_drawdown < 5 ? 'good' : metrics.current_drawdown < 10 ? 'warning' : 'danger'}">
                        ${metrics.current_drawdown.toFixed(1)}%
                    </span>
                </div>
                <div class="metric">
                    <span>Posições Ativas</span>
                    <span class="metric-value good">
                        ${metrics.active_positions}
                    </span>
                </div>
            `;
        }
        
        function loadAlerts() {
            fetch('/api/alerts')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        updateAlertSummary(data.data.summary);
                        updateAlertsList(data.data.alerts);
                    }
                })
                .catch(error => console.error('Erro ao carregar alertas:', error));
        }
        
        function updateAlertSummary(summary) {
            const container = document.getElementById('alert-summary');
            container.innerHTML = `
                <div class="metric">
                    <span>Total Ativo</span>
                    <span class="metric-value ${summary.total_active > 0 ? 'warning' : 'good'}">
                        ${summary.total_active}
                    </span>
                </div>
                <div class="metric">
                    <span>Críticos</span>
                    <span class="metric-value ${summary.by_level.CRITICAL > 0 ? 'danger' : 'good'}">
                        ${summary.by_level.CRITICAL}
                    </span>
                </div>
                <div class="metric">
                    <span>Não Reconhecidos</span>
                    <span class="metric-value ${summary.unacknowledged > 0 ? 'warning' : 'good'}">
                        ${summary.unacknowledged}
                    </span>
                </div>
            `;
        }
        
        function updateAlertsList(alerts) {
            const container = document.getElementById('alerts-list');
            
            if (alerts.length === 0) {
                container.innerHTML = '<p style="text-align: center; color: #00ff88;">Nenhum alerta ativo</p>';
                return;
            }
            
            container.innerHTML = alerts.map(alert => `
                <div class="alert-item ${alert.level.toLowerCase()}">
                    <div class="alert-header">
                        <span class="alert-title">${alert.title}</span>
                        <span class="alert-time">${new Date(alert.timestamp).toLocaleString()}</span>
                    </div>
                    <div class="alert-message">${alert.message}</div>
                    ${!alert.acknowledged ? `<button class="btn" onclick="acknowledgeAlert('${alert.id}')">Reconhecer</button>` : ''}
                </div>
            `).join('');
        }
        
        function loadPerformanceChart() {
            fetch('/api/performance_chart')
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        const chartData = JSON.parse(data.data);
                        Plotly.newPlot('performance-chart', chartData.data, chartData.layout);
                    }
                })
                .catch(error => console.error('Erro ao carregar gráfico:', error));
        }
        
        function acknowledgeAlert(alertId) {
            fetch('/api/acknowledge_alert', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    alert_id: alertId,
                    user: 'dashboard_user'
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    loadAlerts(); // Recarregar alertas
                }
            })
            .catch(error => console.error('Erro ao reconhecer alerta:', error));
        }
        
        // Atualizar dados a cada 30 segundos
        setInterval(loadInitialData, 30000);
    </script>
</body>
</html>
        '''
        
        template_file = template_dir / 'dashboard.html'
        with open(template_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"Template HTML criado em {template_file}")

# Instância global do dashboard
dashboard = TradingDashboard()

if __name__ == '__main__':
    # Criar template HTML
    dashboard.create_html_template()
    
    # Iniciar dashboard
    dashboard.start(debug=True)