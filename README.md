# Bot de Trading com Aprendizado de Máquina

Este projeto implementa um bot de trading automatizado que utiliza modelos de aprendizado de máquina (LSTM) e aprendizado por reforço (DQN) para tomar decisões de trading no mercado financeiro através da plataforma MetaTrader 5.

## Estrutura do Projeto

O projeto foi organizado em uma estrutura modular para facilitar a manutenção e extensão:

```
├── .env                    # Arquivo de variáveis de ambiente (credenciais e configurações sensíveis)
├── main.py                 # Ponto de entrada principal da aplicação
├── requirements.txt        # Dependências do projeto
├── src/                    # Código-fonte principal
│   ├── connectors/         # Conectores para plataformas externas
│   │   └── mt5_handler.py  # Manipulador de conexão com o MetaTrader 5
│   ├── database/           # Camada de acesso a dados
│   │   └── database.py     # Definições de modelos e funções de banco de dados
│   ├── models/             # Modelos de aprendizado de máquina
│   │   ├── dqn_agent.py    # Agente de aprendizado por reforço (DQN)
│   │   └── ml_model.py     # Modelos LSTM para previsão
│   ├── trading/            # Lógica de negociação
│   │   └── trading_bot.py  # Implementação principal do bot de trading
│   └── utils/              # Utilitários e funções auxiliares
│       ├── config.py       # Configurações do sistema
│       └── utils.py        # Funções utilitárias (e-mail, retry, etc.)
```

## Funcionalidades Principais

- **Conexão com MetaTrader 5**: Interface para execução de operações de trading.
- **Modelos LSTM**: Previsão de sinais de trading, stop loss, take profit e outras variáveis.
- **Agente DQN**: Tomada de decisões de trading baseada em aprendizado por reforço.
- **Processamento Paralelo**: Utilização de multiprocessamento para análise simultânea de múltiplos símbolos.
- **Persistência de Dados**: Armazenamento de histórico de modelos e desempenho em banco de dados SQLite.
- **Alertas por E-mail**: Notificações automáticas para eventos críticos.

## Configuração

1. Clone o repositório
2. Instale as dependências:
   ```
   pip install -r requirements.txt
   ```
3. Configure o arquivo `.env` com suas credenciais do MetaTrader 5 e configurações de e-mail
4. Execute o bot:
   ```
   python main.py
   ```

## Requisitos

- Python 3.9+
- MetaTrader 5 instalado e configurado
- Conta de trading ativa no MetaTrader 5
- Dependências listadas em `requirements.txt`

## Personalização

As principais configurações do bot podem ser ajustadas no arquivo `src/utils/config.py`, incluindo:

- Parâmetros de trading (tamanho de lote, timeframes, etc.)
- Configurações de modelos (janelas de tempo, parâmetros de treinamento)
- Horários de operação
- Configurações de cache e reconexão

## Licença

Este projeto é distribuído sob a licença MIT. Veja o arquivo `LICENSE` para mais detalhes.