"""Modelos de Machine Learning para predição de preços e sinais."""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List, Any
from datetime import datetime, timedelta
import joblib
import os

# TensorFlow/Keras imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    TENSORFLOW_AVAILABLE = True
    
    # Configuração do TensorFlow para otimização
    tf.config.optimizer.set_jit(True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    
    # Desabilitar otimizações para consistência numérica
    tf.config.optimizer.set_experimental_options({'disable_meta_optimizer': True})
except ImportError as e:
    logging.warning(f"TensorFlow não disponível: {e}")
    TENSORFLOW_AVAILABLE = False

from config.constants import (
    MODEL_STATES, SIGNAL_TYPES, DEFAULT_LSTM_SEQUENCE_LENGTH,
    DEFAULT_LSTM_EPOCHS, DEFAULT_LSTM_BATCH_SIZE
)
from config.settings import ML_CONFIG
from data.preparation import prepare_lstm_data, create_sequences, prepare_classification_data
from database.models import ModelGeneration, get_session
from database.operations import (
    save_model_generation, get_current_model_generation,
    update_model_generation, clean_old_generations
)

logger = logging.getLogger(__name__)

class LSTMPredictor:
    """Modelo LSTM para predição de preços com múltiplas saídas."""
    
    def __init__(self, sequence_length: int = DEFAULT_LSTM_SEQUENCE_LENGTH,
                 features: int = 5, prediction_horizon: int = 1):
        """
        Inicializa o preditor LSTM.
        
        Args:
            sequence_length: Comprimento da sequência de entrada
            features: Número de features de entrada
            prediction_horizon: Horizonte de predição (períodos à frente)
        """
        self.sequence_length = sequence_length
        self.features = features
        self.prediction_horizon = prediction_horizon
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_trained = False
        self.model_path = None
        self.scaler_path = None
        
        logger.info(f"LSTMPredictor inicializado - Seq: {sequence_length}, "
                   f"Features: {features}, Horizon: {prediction_horizon}")
    
    def build_model(self, lstm_units: List[int] = [50, 50], 
                   dropout_rate: float = 0.2,
                   learning_rate: float = 0.001) -> None:
        """
        Constrói a arquitetura do modelo LSTM com múltiplas saídas.
        
        Args:
            lstm_units: Lista com número de unidades LSTM por camada
            dropout_rate: Taxa de dropout
            learning_rate: Taxa de aprendizado
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow não está disponível")
        
        try:
            # Input layer
            inputs = keras.Input(shape=(self.sequence_length, self.features))
            
            # LSTM layers com BatchNormalization
            x = LSTM(lstm_units[0], return_sequences=len(lstm_units) > 1)(inputs)
            x = BatchNormalization()(x)
            x = Dropout(dropout_rate)(x)
            
            # Camadas LSTM adicionais
            for i, units in enumerate(lstm_units[1:], 1):
                return_seq = i < len(lstm_units) - 1
                x = LSTM(units=units, return_sequences=return_seq)(x)
                x = BatchNormalization()(x)
                x = Dropout(dropout_rate)(x)
            
            # Dense layers compartilhadas
            shared = Dense(64, activation='relu')(x)
            shared = Dropout(0.3)(shared)
            shared = Dense(32, activation='relu')(shared)
            
            # Múltiplas saídas
            signal_output = Dense(1, activation='tanh', name='signal')(shared)  # Sinal de trading (-1 a 1)
            sl_output = Dense(1, activation='sigmoid', name='sl')(shared)       # Stop Loss (0 a 1)
            tp_output = Dense(1, activation='sigmoid', name='tp')(shared)       # Take Profit (0 a 1)
            hedge_output = Dense(1, activation='sigmoid', name='hedge')(shared) # Probabilidade de hedge (0 a 1)
            trailing_output = Dense(1, activation='sigmoid', name='trailing')(shared) # Trailing stop (0 a 1)
            
            # Criar modelo com múltiplas saídas
            self.model = keras.Model(
                inputs=inputs,
                outputs=[signal_output, sl_output, tp_output, hedge_output, trailing_output]
            )
            
            # Compilar com diferentes losses para cada saída
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss={
                    'signal': 'mse',
                    'sl': 'binary_crossentropy',
                    'tp': 'binary_crossentropy', 
                    'hedge': 'binary_crossentropy',
                    'trailing': 'binary_crossentropy'
                },
                loss_weights={
                    'signal': 1.0,
                    'sl': 0.5,
                    'tp': 0.5,
                    'hedge': 0.3,
                    'trailing': 0.3
                },
                metrics={
                    'signal': ['mae'],
                    'sl': ['accuracy'],
                    'tp': ['accuracy'],
                    'hedge': ['accuracy'],
                    'trailing': ['accuracy']
                }
            )
            
            logger.info(f"Modelo LSTM construído - Unidades: {lstm_units}, "
                       f"Dropout: {dropout_rate}, LR: {learning_rate}")
            
        except Exception as e:
            logger.error(f"Erro na construção do modelo LSTM: {e}")
            raise
    
    def prepare_data(self, data: pd.DataFrame, target_column: str = 'close',
                    test_size: float = 0.2, lookback_period: int = None) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
        """
        Prepara os dados para treinamento com múltiplas saídas.
        
        Args:
            data: DataFrame com dados históricos
            target_column: Coluna alvo para predição
            test_size: Proporção dos dados para teste
            lookback_period: Período de lookback (usa sequence_length se None)
            
        Returns:
            Tuple (X_train, y_train_dict, X_test, y_test_dict)
        """
        try:
            if lookback_period is None:
                lookback_period = self.sequence_length
                
            # Selecionar features relevantes
            features = ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi']
            
            # Verificar se todas as features existem
            missing_features = [f for f in features if f not in data.columns]
            if missing_features:
                logger.error(f"Features ausentes no DataFrame: {missing_features}")
                raise ValueError(f"Features ausentes: {missing_features}")
                
            feature_data = data[features].values
            
            # Normalizar os dados
            scaled_data = self.scaler.fit_transform(feature_data)
            
            # Criar sequências e targets
            X = []
            y_signal, y_sl, y_tp, y_hedge, y_trailing = [], [], [], [], []
            
            for i in range(lookback_period, len(scaled_data)):
                X.append(scaled_data[i-lookback_period:i])
                
                # Calcular targets baseados nos dados históricos
                current_idx = i
                if current_idx < len(data):
                    # Sinal de trading baseado no movimento de preço
                    if current_idx + 1 < len(data):
                        price_change = (data['close'].iloc[current_idx + 1] - data['close'].iloc[current_idx]) / data['close'].iloc[current_idx]
                        signal = np.tanh(price_change * 100)  # Normalizar entre -1 e 1
                    else:
                        signal = 0.0
                        
                    # SL/TP baseados na volatilidade (ATR)
                    atr = data['atr'].iloc[current_idx] if 'atr' in data.columns else 0.001
                    price = data['close'].iloc[current_idx]
                    
                    # Normalizar SL/TP como probabilidades
                    sl_prob = min(1.0, atr / (price * 0.02))  # SL baseado em 2% do preço
                    tp_prob = min(1.0, atr / (price * 0.03))  # TP baseado em 3% do preço
                    
                    # Hedge baseado na volatilidade e RSI
                    rsi = data['rsi'].iloc[current_idx] if 'rsi' in data.columns else 50
                    hedge_prob = 1.0 if (rsi > 70 or rsi < 30) and atr > data['atr'].mean() else 0.0
                    
                    # Trailing stop baseado no ADX
                    adx = data['adx'].iloc[current_idx] if 'adx' in data.columns else 25
                    trailing_prob = 1.0 if adx > 25 else 0.0
                    
                    y_signal.append(signal)
                    y_sl.append(sl_prob)
                    y_tp.append(tp_prob)
                    y_hedge.append(hedge_prob)
                    y_trailing.append(trailing_prob)
            
            X = np.array(X)
            y_dict = {
                'signal': np.array(y_signal),
                'sl': np.array(y_sl),
                'tp': np.array(y_tp),
                'hedge': np.array(y_hedge),
                'trailing': np.array(y_trailing)
            }
            
            # Divisão treino/teste
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train_dict = {key: val[:split_idx] for key, val in y_dict.items()}
            y_test_dict = {key: val[split_idx:] for key, val in y_dict.items()}
            
            logger.info(f"Dados preparados - Train: {X_train.shape}, Test: {X_test.shape}")
            
            return X_train, y_train_dict, X_test, y_test_dict
            
        except Exception as e:
            logger.error(f"Erro na preparação dos dados: {e}")
            raise
    
    def train(self, X_train: np.ndarray, y_train_dict: Dict[str, np.ndarray],
             X_val: np.ndarray, y_val_dict: Dict[str, np.ndarray],
             epochs: int = DEFAULT_LSTM_EPOCHS,
             batch_size: int = DEFAULT_LSTM_BATCH_SIZE,
             patience: int = 10) -> Dict[str, Any]:
        """
        Treina o modelo LSTM com múltiplas saídas usando validação cruzada temporal.
        
        Args:
            X_train: Dados de treinamento
            y_train_dict: Targets de treinamento (dicionário)
            X_val: Dados de validação
            y_val_dict: Targets de validação (dicionário)
            epochs: Número de épocas
            batch_size: Tamanho do batch
            patience: Paciência para early stopping
            
        Returns:
            Histórico de treinamento
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow não está disponível")
        
        if self.model is None:
            raise ValueError("Modelo não foi construído")
        
        try:
            # Callbacks
            early_stopping = callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            
            reduce_lr = callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
            
            # Validação cruzada temporal
            tscv = TimeSeriesSplit(n_splits=3)
            best_model = None
            best_score = float('inf')
            
            # Combinar dados para validação cruzada
            X_combined = np.concatenate([X_train, X_val], axis=0)
            y_combined = {key: np.concatenate([y_train_dict[key], y_val_dict[key]], axis=0) 
                         for key in y_train_dict.keys()}
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_combined)):
                logger.info(f"Treinando fold {fold + 1}/3")
                
                X_fold_train, X_fold_val = X_combined[train_idx], X_combined[val_idx]
                y_fold_train = {key: val[train_idx] for key, val in y_combined.items()}
                y_fold_val = {key: val[val_idx] for key, val in y_combined.items()}
                
                # Treinar o modelo
                history = self.model.fit(
                    X_fold_train, y_fold_train,
                    epochs=epochs // 2,  # Menos épocas para cada fold
                    batch_size=batch_size,
                    validation_data=(X_fold_val, y_fold_val),
                    callbacks=[early_stopping, reduce_lr],
                    verbose=0
                )
                
                # Avaliar o modelo
                val_loss = min(history.history['val_loss'])
                if val_loss < best_score:
                    best_score = val_loss
                    best_model = keras.models.clone_model(self.model)
                    best_model.set_weights(self.model.get_weights())
                    
            # Usar o melhor modelo
            if best_model is not None:
                self.model = best_model
                logger.info(f"Melhor modelo selecionado com val_loss: {best_score:.4f}")
            
            # Treinamento final com todos os dados
            final_history = self.model.fit(
                X_train, y_train_dict,
                validation_data=(X_val, y_val_dict),
                epochs=epochs // 2,  # Menos épocas para o treinamento final
                batch_size=batch_size,
                callbacks=[early_stopping, reduce_lr],
                verbose=1
            )
            
            self.is_trained = True
            
            logger.info(f"Modelo treinado - Épocas: {len(final_history.history['loss'])}, "
                       f"Loss final: {final_history.history['loss'][-1]:.6f}")
            
            return final_history.history
            
        except Exception as e:
            logger.error(f"Erro no treinamento: {e}")
            raise
    
    def predict(self, X: np.ndarray) -> List[np.ndarray]:
        """
        Faz predições com o modelo.
        
        Args:
            X: Dados de entrada
            
        Returns:
            Lista de predições para cada saída
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        try:
            # Normaliza os dados se necessário
            if self.scaler is not None:
                X_reshaped = X.reshape(-1, X.shape[-1])
                X_scaled = self.scaler.transform(X_reshaped)
                X_scaled = X_scaled.reshape(X.shape)
            else:
                X_scaled = X
            
            predictions = self.model.predict(X_scaled, verbose=0)
            
            # Retornar como lista para compatibilidade
            if isinstance(predictions, list):
                return predictions
            else:
                # Se for um único output, converter para formato de múltiplas saídas
                return [predictions, np.zeros_like(predictions), np.zeros_like(predictions), 
                       np.zeros_like(predictions), np.zeros_like(predictions)]
            
        except Exception as e:
            logger.error(f"Erro na predição: {e}")
            raise
    
    def predict_next(self, recent_data: np.ndarray) -> float:
        """
        Prediz o próximo valor baseado nos dados recentes.
        
        Args:
            recent_data: Dados recentes (últimas sequence_length observações)
            
        Returns:
            Predição do próximo valor
        """
        try:
            if recent_data.shape[0] < self.sequence_length:
                raise ValueError(f"Dados insuficientes: {recent_data.shape[0]} < {self.sequence_length}")
            
            # Pega as últimas observações
            X = recent_data[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            
            prediction = self.predict(X)
            
            return float(prediction[0, 0])  # Primeiro valor da primeira predição
            
        except Exception as e:
            logger.error(f"Erro na predição do próximo valor: {e}")
            return 0.0
    
    def evaluate(self, X_test: np.ndarray, y_test_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Avalia o modelo nos dados de teste com múltiplas saídas.
        
        Args:
            X_test: Dados de teste
            y_test_dict: Targets de teste (dicionário)
            
        Returns:
            Métricas de avaliação
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        try:
            # Avaliação
            results = self.model.evaluate(X_test, y_test_dict, verbose=0)
            
            # Predições para métricas adicionais
            predictions = self.predict(X_test)
            
            # Calcular métricas para cada saída
            metrics = {'loss': results[0] if isinstance(results, list) else results}
            
            if isinstance(predictions, list) and len(predictions) >= 5:
                # Avaliar sinal (regressão)
                signal_pred = predictions[0]
                signal_true = y_test_dict['signal']
                metrics['signal_mae'] = np.mean(np.abs(signal_pred.flatten() - signal_true))
                metrics['signal_mse'] = np.mean((signal_pred.flatten() - signal_true) ** 2)
                metrics['signal_rmse'] = np.sqrt(metrics['signal_mse'])
                
                # Direção de acerto (para trading)
                y_direction = np.sign(np.diff(signal_true.flatten()))
                pred_direction = np.sign(np.diff(signal_pred.flatten()))
                if len(y_direction) > 0 and len(pred_direction) > 0:
                    metrics['direction_accuracy'] = np.mean(y_direction == pred_direction) * 100
                
                # Avaliar classificações (SL, TP, hedge, trailing)
                for i, name in enumerate(['sl', 'tp', 'hedge', 'trailing'], 1):
                    if i < len(predictions) and name in y_test_dict:
                        pred_binary = (predictions[i] > 0.5).astype(int).flatten()
                        true_binary = (y_test_dict[name] > 0.5).astype(int)
                        metrics[f'{name}_accuracy'] = np.mean(pred_binary == true_binary) * 100
            
            logger.info(f"Métricas de avaliação: {metrics}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Erro na avaliação: {e}")
            return {}
    
    def save_model(self, model_path: str, scaler_path: str = None) -> bool:
        """
        Salva o modelo e scaler.
        
        Args:
            model_path: Caminho para salvar o modelo
            scaler_path: Caminho para salvar o scaler (opcional)
            
        Returns:
            True se salvou com sucesso
        """
        try:
            if self.model is None:
                raise ValueError("Modelo não foi construído")
            
            # Cria diretórios se necessário
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            # Salva modelo
            self.model.save(model_path)
            
            # Salva scaler
            if scaler_path is None:
                scaler_path = model_path.replace('.h5', '_scaler.pkl').replace('.keras', '_scaler.pkl')
            
            if self.scaler is not None:
                os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
                joblib.dump(self.scaler, scaler_path)
            
            self.model_path = model_path
            self.scaler_path = scaler_path
            
            logger.info(f"Modelo salvo em: {model_path}")
            logger.info(f"Scaler salvo em: {scaler_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao salvar modelo: {e}")
            return False
    
    def load_model(self, model_path: str, scaler_path: str = None) -> bool:
        """
        Carrega o modelo e scaler.
        
        Args:
            model_path: Caminho do modelo
            scaler_path: Caminho do scaler (opcional)
            
        Returns:
            True se carregou com sucesso
        """
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
            
            # Carrega modelo
            self.model = load_model(model_path)
            
            # Carrega scaler
            if scaler_path is None:
                scaler_path = model_path.replace('.h5', '_scaler.pkl').replace('.keras', '_scaler.pkl')
                
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                logger.info(f"Scaler carregado de: {scaler_path}")
            else:
                logger.warning(f"Scaler não encontrado em: {scaler_path}")
            
            self.is_trained = True
            self.model_path = model_path
            self.scaler_path = scaler_path
            
            logger.info(f"Modelo carregado de: {model_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")
            return False
    
    def is_model_loaded(self, symbol: str = None) -> bool:
        """
        Verifica se o modelo está carregado e pronto para uso.
        
        Args:
            symbol: Símbolo do ativo (opcional, para compatibilidade)
            
        Returns:
            True se o modelo está carregado e treinado
        """
        return self.model is not None and self.is_trained

class SignalClassifier:
    """Classificador para sinais de trading (BUY/SELL/HOLD)."""
    
    def __init__(self, sequence_length: int = DEFAULT_LSTM_SEQUENCE_LENGTH):
        """
        Inicializa o classificador de sinais.
        
        Args:
            sequence_length: Comprimento da sequência de entrada
        """
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.num_classes = 3  # BUY, SELL, HOLD
        
        logger.info(f"SignalClassifier inicializado - Seq: {sequence_length}")
    
    def build_model(self, lstm_units: List[int] = [64, 32],
                   dropout_rate: float = 0.3,
                   learning_rate: float = 0.001,
                   n_features: int = None) -> None:
        """
        Constrói a arquitetura do classificador.
        
        Args:
            lstm_units: Lista com número de unidades LSTM por camada
            dropout_rate: Taxa de dropout
            learning_rate: Taxa de aprendizado
            n_features: Número de features de entrada
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow não está disponível")
        
        try:
            # Se n_features não foi fornecido, usa um valor padrão
            if n_features is None:
                n_features = 36  # Valor padrão baseado no número real de features dos indicadores
            
            self.n_features = n_features  # Armazena para uso posterior
            self.model = Sequential()
            
            # Primeira camada LSTM
            self.model.add(LSTM(
                units=lstm_units[0],
                return_sequences=len(lstm_units) > 1,
                input_shape=(self.sequence_length, n_features)
            ))
            self.model.add(Dropout(dropout_rate))
            self.model.add(BatchNormalization())
            
            # Camadas LSTM adicionais
            for i, units in enumerate(lstm_units[1:], 1):
                return_seq = i < len(lstm_units) - 1
                self.model.add(LSTM(units=units, return_sequences=return_seq))
                self.model.add(Dropout(dropout_rate))
                self.model.add(BatchNormalization())
            
            # Camadas densas
            self.model.add(Dense(32, activation='relu'))
            self.model.add(Dropout(dropout_rate))
            self.model.add(Dense(16, activation='relu'))
            self.model.add(Dropout(dropout_rate))
            self.model.add(Dense(self.num_classes, activation='softmax'))
            
            # Compilação
            optimizer = optimizers.Adam(learning_rate=learning_rate)
            self.model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'precision', 'recall']
            )
            
            logger.info(f"Classificador construído - Unidades: {lstm_units}, Features: {n_features}")
            
        except Exception as e:
            logger.error(f"Erro na construção do classificador: {e}")
            raise
    
    def prepare_data(self, data: pd.DataFrame, 
                    test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepara os dados para classificação.
        
        Args:
            data: DataFrame com dados históricos
            test_size: Proporção dos dados para teste
            
        Returns:
            Tuple (X_train, X_test, y_train, y_test)
        """
        try:
            # Prepara dados de classificação
            X, y = prepare_classification_data(
                data,
                sequence_length=self.sequence_length
            )
            
            if X is None or y is None:
                raise ValueError("Falha na preparação dos dados de classificação")
            
            # Constrói modelo se não existir (agora que sabemos o número de features)
            if self.model is None:
                n_features = X.shape[2] if len(X.shape) == 3 else X.shape[1]
                self.build_model(n_features=n_features)
            
            # Normalização
            self.scaler = StandardScaler()
            
            # Reshape para normalização
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = self.scaler.fit_transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
            
            # Divisão treino/teste (sem conversão categorical para sparse_categorical_crossentropy)
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=test_size, shuffle=False
            )
            
            logger.info(f"Dados de classificação preparados - Train: {X_train.shape}")
            
            return X_train, X_test, y_train, y_test
            
        except Exception as e:
            logger.error(f"Erro na preparação dos dados de classificação: {e}")
            raise
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray, y_val: np.ndarray,
             epochs: int = 50, batch_size: int = 32) -> Dict[str, Any]:
        """
        Treina o classificador.
        
        Args:
            X_train: Dados de treinamento
            y_train: Labels de treinamento
            X_val: Dados de validação
            y_val: Labels de validação
            epochs: Número de épocas
            batch_size: Tamanho do batch
            
        Returns:
            Histórico de treinamento
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow não está disponível")
        
        if self.model is None:
            raise ValueError("Modelo não foi construído")
        
        try:
            # Callbacks
            early_stopping = callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            )
            
            # Treinamento
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=[early_stopping],
                verbose=1
            )
            
            self.is_trained = True
            
            logger.info(f"Classificador treinado - Accuracy: {history.history['val_accuracy'][-1]:.4f}")
            
            return history.history
            
        except Exception as e:
            logger.error(f"Erro no treinamento do classificador: {e}")
            raise
    
    def predict_signal(self, recent_data: np.ndarray) -> Tuple[int, float]:
        """
        Prediz sinal de trading.
        
        Args:
            recent_data: Dados recentes
            
        Returns:
            Tuple (sinal, confiança)
        """
        try:
            if not self.is_trained or self.model is None:
                return 2, 0.0  # HOLD com confiança 0
            
            if recent_data.shape[0] < self.sequence_length:
                return 2, 0.0
            
            # Prepara dados
            X = recent_data[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            
            if self.scaler is not None:
                X_reshaped = X.reshape(-1, X.shape[-1])
                X_scaled = self.scaler.transform(X_reshaped)
                X_scaled = X_scaled.reshape(X.shape)
            else:
                X_scaled = X
            
            # Predição
            predictions = self.model.predict(X_scaled, verbose=0)
            
            signal = np.argmax(predictions[0])
            confidence = float(np.max(predictions[0]))
            
            return signal, confidence
            
        except Exception as e:
            logger.error(f"Erro na predição de sinal: {e}")
            return 2, 0.0  # HOLD em caso de erro

class ModelManager:
    """Gerenciador de modelos de ML."""
    
    def __init__(self, models_dir: str = "models"):
        """
        Inicializa o gerenciador de modelos.
        
        Args:
            models_dir: Diretório para salvar modelos
        """
        self.models_dir = models_dir
        self.price_predictor = None
        self.signal_classifier = None
        
        # Dicionário para armazenar modelos por símbolo
        self.models = {}
        
        # Cria diretório se não existir
        os.makedirs(models_dir, exist_ok=True)
        
        logger.info(f"ModelManager inicializado - Dir: {models_dir}")
    
    def create_price_predictor(self, **kwargs) -> LSTMPredictor:
        """
        Cria um novo preditor de preços.
        
        Returns:
            LSTMPredictor configurado
        """
        self.price_predictor = LSTMPredictor(**kwargs)
        return self.price_predictor
    
    def create_signal_classifier(self, **kwargs) -> SignalClassifier:
        """
        Cria um novo classificador de sinais.
        
        Returns:
            SignalClassifier configurado
        """
        self.signal_classifier = SignalClassifier(**kwargs)
        return self.signal_classifier
    
    def load_latest_models(self, symbol: str) -> Tuple[bool, bool]:
        """
        Carrega os modelos mais recentes para um símbolo.
        
        Args:
            symbol: Símbolo do ativo
            
        Returns:
            Tuple (price_loaded, signal_loaded)
        """
        try:
            session = get_session()
            
            # Busca modelo de preço mais recente
            price_model = get_current_model_generation(
                session, symbol, 'price_prediction'
            )
            
            price_loaded = False
            if price_model and price_model.model_path:
                self.price_predictor = LSTMPredictor()
                price_loaded = self.price_predictor.load_model(
                    price_model.model_path,
                    price_model.model_path.replace('.h5', '_scaler.pkl')
                )
            
            # Busca modelo de sinal mais recente
            signal_model = get_current_model_generation(
                session, symbol, 'signal_classification'
            )
            
            signal_loaded = False
            if signal_model and signal_model.model_path:
                self.signal_classifier = SignalClassifier()
                signal_loaded = self.signal_classifier.load_model(
                    signal_model.model_path,
                    signal_model.model_path.replace('.h5', '_scaler.pkl')
                )
            
            session.close()
            
            logger.info(f"Modelos carregados - Price: {price_loaded}, Signal: {signal_loaded}")
            
            return price_loaded, signal_loaded
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelos: {e}")
            return False, False
    
    def save_models(self, symbol: str, model_type: str, 
                   metrics: Dict[str, float]) -> bool:
        """
        Salva modelos e registra no banco de dados.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo
            metrics: Métricas de performance
            
        Returns:
            True se salvou com sucesso
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if model_type == 'price_prediction' and self.price_predictor:
                model_path = os.path.join(
                    self.models_dir, f"{symbol}_price_{timestamp}.h5"
                )
                scaler_path = os.path.join(
                    self.models_dir, f"{symbol}_price_{timestamp}_scaler.pkl"
                )
                
                success = self.price_predictor.save_model(model_path, scaler_path)
                
            elif model_type == 'signal_classification' and self.signal_classifier:
                model_path = os.path.join(
                    self.models_dir, f"{symbol}_signal_{timestamp}.h5"
                )
                scaler_path = os.path.join(
                    self.models_dir, f"{symbol}_signal_{timestamp}_scaler.pkl"
                )
                
                success = self.signal_classifier.save_model(model_path, scaler_path)
            else:
                return False
            
            if success:
                # Registra no banco de dados
                session = get_session()
                
                model_gen = ModelGeneration(
                    symbol=symbol,
                    model_type=model_type,
                    model_path=model_path,
                    accuracy=metrics.get('accuracy', 0.0),
                    precision=metrics.get('precision', 0.0),
                    recall=metrics.get('recall', 0.0),
                    f1_score=metrics.get('f1_score', 0.0),
                    training_samples=metrics.get('training_samples', 0),
                    validation_accuracy=metrics.get('validation_accuracy', 0.0),
                    created_at=datetime.now()
                )
                
                save_model_generation(session, model_gen)
                session.close()
                
                # Limpa modelos antigos
                clean_old_generations(symbol, model_type, keep_last=5)
                
                logger.info(f"Modelo salvo e registrado: {model_path}")
                
            return success
            
        except Exception as e:
            logger.error(f"Erro ao salvar modelos: {e}")
            return False
    
    def add_model(self, symbol: str, model_type: str, model) -> None:
        """
        Adiciona um modelo ao dicionário de modelos.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo ('price' ou 'signal')
            model: Instância do modelo
        """
        if symbol not in self.models:
            self.models[symbol] = {}
        
        self.models[symbol][model_type] = model
        logger.info(f"Modelo {model_type} adicionado para {symbol}")
    
    def remove_model(self, symbol: str, model_type: str = None) -> None:
        """
        Remove um modelo ou todos os modelos de um símbolo.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo específico do modelo (opcional)
        """
        if symbol in self.models:
            if model_type:
                if model_type in self.models[symbol]:
                    del self.models[symbol][model_type]
                    logger.info(f"Modelo {model_type} removido para {symbol}")
            else:
                del self.models[symbol]
                logger.info(f"Todos os modelos removidos para {symbol}")
    
    def has_model(self, symbol: str, model_type: str = None) -> bool:
        """
        Verifica se existe um modelo para o símbolo.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo específico do modelo (opcional)
            
        Returns:
            True se o modelo existe
        """
        if symbol not in self.models:
            return False
        
        if model_type:
            return model_type in self.models[symbol]
        
        return len(self.models[symbol]) > 0
    
    def get_model(self, symbol: str, model_type: str):
        """
        Obtém um modelo específico.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo
            
        Returns:
            Instância do modelo ou None
        """
        if symbol in self.models and model_type in self.models[symbol]:
            return self.models[symbol][model_type]
        return None
    
    def get_prediction(self, symbol: str, recent_data: np.ndarray) -> Tuple[Optional[float], Optional[Tuple[int, float]]]:
        """
        Obtém predições de preço e sinal.
        
        Args:
            symbol: Símbolo do ativo
            recent_data: Dados recentes
            
        Returns:
            Tuple (price_prediction, (signal, confidence))
        """
        try:
            price_pred = None
            signal_pred = None
            
            # Predição de preço
            if self.price_predictor and self.price_predictor.is_trained:
                try:
                    price_pred = self.price_predictor.predict_next(recent_data)
                except Exception as e:
                    logger.error(f"Erro na predição de preço: {e}")
            
            # Predição de sinal
            if self.signal_classifier and self.signal_classifier.is_trained:
                try:
                    signal_pred = self.signal_classifier.predict_signal(recent_data)
                except Exception as e:
                    logger.error(f"Erro na predição de sinal: {e}")
            
            return price_pred, signal_pred
            
        except Exception as e:
            logger.error(f"Erro nas predições: {e}")
            return None, None
    
    def add_model(self, symbol: str, model_type: str, model) -> None:
        """
        Adiciona um modelo ao dicionário de modelos.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo ('price' ou 'signal')
            model: Instância do modelo
        """
        if symbol not in self.models:
            self.models[symbol] = {}
        
        self.models[symbol][model_type] = model
        logger.info(f"Modelo {model_type} adicionado para {symbol}")
    
    def get_model(self, symbol: str, model_type: str):
        """
        Obtém um modelo específico do dicionário.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo ('price' ou 'signal')
            
        Returns:
            Modelo ou None se não encontrado
        """
        return self.models.get(symbol, {}).get(model_type)
    
    def has_model(self, symbol: str, model_type: str = None) -> bool:
        """
        Verifica se existe um modelo para o símbolo.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo específico do modelo (opcional)
            
        Returns:
            True se o modelo existe
        """
        if symbol not in self.models:
            return False
        
        if model_type:
            return model_type in self.models[symbol]
        
        return len(self.models[symbol]) > 0
    
    def remove_model(self, symbol: str, model_type: str = None) -> None:
        """
        Remove um modelo do dicionário.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo (se None, remove todos)
        """
        if symbol in self.models:
            if model_type:
                self.models[symbol].pop(model_type, None)
                logger.info(f"Modelo {model_type} removido para {symbol}")
            else:
                del self.models[symbol]
                logger.info(f"Todos os modelos removidos para {symbol}")
    
    def list_models(self) -> Dict[str, List[str]]:
        """
        Lista todos os modelos carregados.
        
        Returns:
            Dicionário com símbolos e tipos de modelos
        """
        result = {}
        for symbol, models in self.models.items():
            result[symbol] = list(models.keys())
        return result