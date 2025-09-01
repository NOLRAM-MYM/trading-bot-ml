# Trading Bot com Machine Learning 🤖📈

Um sistema avançado de trading automatizado que utiliza Machine Learning para análise de mercado e tomada de decisões de investimento.

## 📋 Descrição do Projeto

Este projeto implementa um bot de trading inteligente que combina:
- **Análise Técnica Avançada**: Indicadores técnicos personalizados
- **Machine Learning**: Modelos LSTM e classificadores para previsão de preços
- **Gerenciamento de Risco**: Sistema robusto de controle de perdas
- **Monitoramento em Tempo Real**: Dashboard e alertas por email
- **Integração MT5**: Conexão direta com MetaTrader 5

## 🚀 Funcionalidades Principais

### 🧠 Machine Learning
- **Modelo LSTM**: Previsão de tendências de preços
- **Classificador de Sinais**: Identificação de oportunidades de compra/venda
- **Treinamento Automático**: Atualização contínua dos modelos

### 📊 Análise Técnica
- Médias móveis (SMA, EMA)
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bandas de Bollinger
- Suporte e resistência

### 🛡️ Gerenciamento de Risco
- Stop Loss dinâmico
- Take Profit inteligente
- Controle de drawdown
- Dimensionamento de posições

### 📈 Monitoramento
- Dashboard web em tempo real
- Alertas por email
- Logs detalhados
- Métricas de performance

## 🔧 Requisitos de Instalação

### Pré-requisitos
- Python 3.8+
- MetaTrader 5 instalado
- Conta de trading (demo ou real)

### Dependências Principais
```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
tensorflow>=2.13.0
MetaTrader5>=5.0.45
flask>=2.3.0
sqlalchemy>=2.0.0
```

## 📦 Instalação

### 1. Clone o repositório
```bash
git clone https://github.com/NOLRAM-MYM/trading-bot-ml.git
cd trading-bot-ml
```

### 2. Crie um ambiente virtual
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Configure as variáveis de ambiente
```bash
cp .env.exemple .env
```

Edite o arquivo `.env` com suas configurações:
```env
# Configurações do MT5
MT5_LOGIN=seu_login
MT5_PASSWORD=sua_senha
MT5_SERVER=seu_servidor

# Configurações de Email
EMAIL_HOST=smtp.gmail.com
EMAIL_PORT=587
EMAIL_USER=seu_email@gmail.com
EMAIL_PASSWORD=sua_senha_app

# Configurações de Trading
RISK_PERCENTAGE=2.0
MAX_POSITIONS=5
```

## 🎯 Como Usar

### Execução Básica
```bash
python main.py
```

### Treinamento de Modelos ML
```bash
python -m ml.trainer
```

### Dashboard de Monitoramento
```bash
python -m monitoring.dashboard
```
Acesse: http://localhost:5000

### Testes
```bash
python -m pytest test/
```

## 📁 Estrutura do Projeto

```
trading-bot-ml/
├── config/              # Configurações do sistema
├── data/               # Gerenciamento de dados
├── database/           # Modelos e operações de BD
├── indicators/         # Indicadores técnicos
├── ml/                 # Modelos de Machine Learning
├── monitoring/         # Sistema de monitoramento
├── strategies/         # Estratégias de trading
├── trading/            # Lógica principal de trading
├── utils/              # Utilitários e helpers
├── test/               # Testes automatizados
├── main.py             # Ponto de entrada principal
├── requirements.txt    # Dependências
└── README.md          # Este arquivo
```

## ⚙️ Configuração Avançada

### Parâmetros de ML
Edite `config/settings.py` para ajustar:
- Janela de dados para treinamento
- Hiperparâmetros dos modelos
- Frequência de retreinamento

### Estratégias Personalizadas
Crie novas estratégias em `strategies/` seguindo o padrão:
```python
from strategies.base import BaseStrategy

class MinhaEstrategia(BaseStrategy):
    def generate_signal(self, data):
        # Sua lógica aqui
        return signal
```

## 📊 Métricas de Performance

O sistema monitora automaticamente:
- **Sharpe Ratio**: Retorno ajustado ao risco
- **Maximum Drawdown**: Maior perda consecutiva
- **Win Rate**: Percentual de trades vencedores
- **Profit Factor**: Relação lucro/prejuízo

## 🚨 Avisos Importantes

⚠️ **ATENÇÃO**: Este software é para fins educacionais e de pesquisa. Trading envolve riscos significativos de perda financeira.

- Sempre teste em conta demo primeiro
- Nunca invista mais do que pode perder
- Monitore constantemente o desempenho
- Mantenha backups dos dados importantes

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📝 Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

## 📞 Suporte

Para dúvidas e suporte:
- Abra uma [Issue](https://github.com/NOLRAM-MYM/trading-bot-ml/issues)
- Entre em contato via email

## 🙏 Agradecimentos

- Comunidade Python
- Desenvolvedores do MetaTrader 5
- Contribuidores do projeto

---

**Desenvolvido com ❤️ para a comunidade de trading algorítmico**