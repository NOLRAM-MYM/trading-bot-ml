# Pasta de Testes e Debug

Esta pasta contém todos os arquivos de teste e debug do sistema de trading com IA.

## Arquivos de Debug

### `debug_full_indicators.py`
- Testa a função `calculate_indicators` completa
- Verifica o cálculo de todos os indicadores técnicos
- Identifica problemas de performance e NaNs

### `debug_indicators.py`
- Testa indicadores individualmente
- Útil para identificar qual indicador específico está causando problemas
- Execução passo a passo de cada indicador

### `debug_mfi.py`
- Debug específico do indicador Money Flow Index (MFI)
- Testa diferentes métodos de cálculo do MFI
- Verifica problemas de conversão de tipos de dados

### `debug_nan_indicators.py`
- Analisa valores NaN nos indicadores calculados
- Identifica quais indicadores geram mais NaNs
- Estatísticas detalhadas sobre qualidade dos dados

### `debug_training_flow.py`
- Debug completo do fluxo de treinamento de modelos ML
- Testa cada etapa do processo de treinamento
- Identifica gargalos e problemas no pipeline de ML

## Arquivos de Teste

### `simple_test.py`
- Teste simples e rápido do sistema completo
- Verifica se o pipeline básico de treinamento funciona
- Ideal para validação rápida após mudanças

### `test_adx.py`
- Teste específico do indicador ADX (Average Directional Index)
- Verifica cálculo e acesso aos valores do ADX
- Debug de problemas relacionados ao ADX

### `test_bot_adx.py`
- Teste da condição ADX no bot de trading
- Simula cenários de uso do ADX no bot
- Verifica integração do ADX com a lógica de trading

### `test_bot_fixed.py`
- Teste do bot após correções de bugs
- Verifica se as correções aplicadas funcionam corretamente
- Teste de regressão para garantir estabilidade

## Como Usar

Todos os arquivos podem ser executados diretamente do diretório raiz do projeto:

```bash
# Exemplo de execução
python test/simple_test.py
python test/debug_indicators.py
python test/test_adx.py
```

## Observações

- Os arquivos foram configurados para importar corretamente os módulos do projeto
- Todos os testes usam dados sintéticos quando necessário
- Os arquivos de debug incluem logging detalhado para facilitar a análise
- Recomenda-se executar os testes após qualquer modificação significativa no código