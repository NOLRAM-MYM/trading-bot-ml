#!/usr/bin/env python3
"""
Teste simples para identificar o problema no treinamento.
"""

import pytest
pytest.skip("Skipping simple_test during pytest collection (heavy diagnostic script)", allow_module_level=True)

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=== TESTE SIMPLES DE TREINAMENTO ===")

try:
    print("1. Importando módulos...")
    from data.manager import DataManager
    from data.indicators import calculate_indicators
    from data.preparation import validate_data_quality
    print("   ✓ Módulos importados com sucesso")
    
    print("2. Inicializando DataManager...")
    data_manager = DataManager()
    print("   ✓ DataManager inicializado")
    
    print("3. Criando dados sintéticos para teste...")
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    # Cria dados sintéticos para teste
    np.random.seed(42)
    dates = pd.date_range(start=datetime.now() - timedelta(days=100), periods=1000, freq='h')
    
    # Simula dados OHLCV realistas
    base_price = 1.1000
    price_changes = np.random.normal(0, 0.001, 1000).cumsum()
    
    data = pd.DataFrame({
        'time': dates,
        'open': base_price + price_changes + np.random.normal(0, 0.0005, 1000),
        'high': base_price + price_changes + np.abs(np.random.normal(0, 0.001, 1000)),
        'low': base_price + price_changes - np.abs(np.random.normal(0, 0.001, 1000)),
        'close': base_price + price_changes + np.random.normal(0, 0.0005, 1000),
        'tick_volume': np.random.randint(100, 1000, 1000)
    })
    
    # Garante que high >= max(open, close) e low <= min(open, close)
    data['high'] = np.maximum(data['high'], np.maximum(data['open'], data['close']))
    data['low'] = np.minimum(data['low'], np.minimum(data['open'], data['close']))
    
    print(f"   ✓ Dados sintéticos criados: {len(data)} barras")
    
    print("5. Calculando indicadores...")
    data_with_indicators = calculate_indicators(data)
    print(f"   ✓ Indicadores calculados: {len(data_with_indicators)} barras")
    
    print("6. Verificando NaNs...")
    nan_counts = data_with_indicators.isnull().sum()
    total_nans = nan_counts.sum()
    print(f"   ✓ Total de NaNs: {total_nans}")
    
    print("7. Removendo NaNs...")
    data_clean = data_with_indicators.dropna()
    print(f"   ✓ Dados limpos: {len(data_clean)} barras")
    
    print("8. Testando criação de modelo...")
    from ml.models import ModelManager
    model_manager = ModelManager()
    print("   ✓ ModelManager criado")
    
    print("9. Criando preditor...")
    predictor = model_manager.create_price_predictor(
        sequence_length=10,  # Reduzido para teste
        features=22,  # Número correto de features após preparação
        prediction_horizon=1
    )
    print("   ✓ Preditor criado")
    
    print("10. Construindo modelo...")
    predictor.build_model(
        lstm_units=[32],  # Simplificado
        dropout_rate=0.2,
        learning_rate=0.001
    )
    print("   ✓ Modelo construído")
    
    print("11. Preparando dados para treinamento...")
    X_train, X_test, y_train, y_test = predictor.prepare_data(
        data_clean, target_column='close', test_size=0.2
    )
    print(f"   ✓ Dados preparados - Train: {X_train.shape}, Test: {X_test.shape}")
    
    print("12. Testando treinamento (1 época)...")
    history = predictor.train(
        X_train, y_train, X_test, y_test,
        epochs=1,  # Apenas 1 época para teste
        batch_size=16
    )
    print("   ✓ Treinamento concluído")
    
    print("\n=== TESTE CONCLUÍDO COM SUCESSO ===")
    
except Exception as e:
    print(f"\n✗ ERRO: {e}")
    import traceback
    traceback.print_exc()
    # Evita derrubar a suíte de testes inteira; falhará apenas este teste
    raise