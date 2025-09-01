"""Treinador de modelos de Machine Learning."""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from config.constants import (
    MODEL_STATES, DEFAULT_LSTM_SEQUENCE_LENGTH, DEFAULT_LSTM_EPOCHS,
    DEFAULT_LSTM_BATCH_SIZE, SIGNAL_TYPES
)
from config.settings import ML_CONFIG
from data.manager import DataManager
from data.indicators import calculate_indicators
from data.preparation import prepare_lstm_data, prepare_classification_data, validate_data_quality
from ml.models import LSTMPredictor, SignalClassifier, ModelManager
from database.models import ModelTrainer as ModelTrainerDB, get_session
from database.operations import (
    save_model_trainer, get_model_trainer,
    save_model_generation
)

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Classe para treinar e gerenciar modelos de ML."""
    
    def __init__(self, data_manager: DataManager, model_manager: ModelManager):
        """
        Inicializa o treinador de modelos.
        
        Args:
            data_manager: Gerenciador de dados
            model_manager: Gerenciador de modelos
        """
        self.data_manager = data_manager
        self.model_manager = model_manager
        self.training_config = ML_CONFIG
        self.training_history = {}
        
        logger.info("ModelTrainer inicializado")
    
    def prepare_training_data(self, symbol: str, timeframe: str,
                            lookback_days: int = 365, min_samples: int = None) -> Optional[pd.DataFrame]:
        """
        Prepara dados para treinamento com cache e validação avançada.
        
        Args:
            symbol: Símbolo do ativo
            timeframe: Timeframe dos dados
            lookback_days: Dias de histórico
            min_samples: Número mínimo de amostras
            
        Returns:
            DataFrame com dados preparados ou None
        """
        try:
            logger.info(f"Preparando dados para {symbol} - {timeframe}")
            
            # Usar configuração de ML se disponível
            min_samples = min_samples or self.training_config.get('MIN_TRAINING_SAMPLES', 1000)
            
            # Obtém dados históricos
            # Calcula número de barras baseado nos dias de lookback
            # Assumindo timeframe M15: 24*4 = 96 barras por dia
            bars_per_day = 96 if timeframe == 'M15' else 24  # H1 = 24 barras por dia
            count = lookback_days * bars_per_day
            
            data = self.data_manager.get_historical_data(
                symbol=symbol,
                timeframe=timeframe,
                count=count
            )
            
            if data is None or len(data) < min_samples:
                logger.warning(f"Dados insuficientes para {symbol}: {len(data) if data is not None else 0} (mínimo: {min_samples})")
                return None
            
            # Calcula indicadores técnicos
            data_with_indicators = calculate_indicators(data)
            
            # Valida qualidade dos dados
            required_columns = ['open', 'high', 'low', 'close', 'tick_volume']
            validation_result = validate_data_quality(data_with_indicators, required_columns)
            if not validation_result.get('valid', False):
                logger.warning(f"Dados de baixa qualidade para {symbol}: {validation_result.get('errors', [])}")
                return None
            
            # Remove NaN e outliers
            data_clean = self._clean_data(data_with_indicators)
            
            if len(data_clean) < min_samples // 2:
                logger.warning(f"Dados insuficientes após limpeza para {symbol}: {len(data_clean)}")
                return None
            
            # Adicionar features de engenharia
            data_clean = self._add_engineered_features(data_clean)
            
            logger.info(f"Dados preparados para {symbol}: {len(data_clean)} amostras")
            
            return data_clean
            
        except Exception as e:
            logger.error(f"Erro na preparação dos dados para {symbol}: {e}")
            return None
    
    def train_price_predictor(self, symbol: str, data: pd.DataFrame,
                            config: Optional[Dict] = None, force_retrain: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """
        Treina modelo de predição de preços com funcionalidades avançadas.
        
        Args:
            symbol: Símbolo do ativo
            data: Dados de treinamento
            config: Configuração personalizada
            force_retrain: Forçar retreinamento
            
        Returns:
            Tuple (sucesso, métricas)
        """
        try:
            logger.info(f"Iniciando treinamento de predição de preços para {symbol}")
            
            # Verificar se precisa retreinar
            if not force_retrain and not self._should_retrain(symbol):
                logger.info(f"Modelo para {symbol} não precisa ser retreinado")
                return True, {}
            
            # Configuração padrão baseada em ML_CONFIG
            train_config = {
                'sequence_length': DEFAULT_LSTM_SEQUENCE_LENGTH,
                'lstm_units': [self.training_config.get('LSTM_UNITS', 128), 
                              self.training_config.get('LSTM_UNITS', 128) // 2],
                'dropout_rate': self.training_config.get('DROPOUT_RATE', 0.3),
                'learning_rate': self.training_config.get('LEARNING_RATE', 0.001),
                'epochs': DEFAULT_LSTM_EPOCHS,
                'batch_size': DEFAULT_LSTM_BATCH_SIZE,
                'test_size': 0.2,
                'validation_split': 0.2
            }
            
            if config:
                train_config.update(config)
            
            # Cria modelo com número correto de features
            # O prepare_data usa apenas 6 features: ['rsi', 'macd', 'macd_signal', 'adx', 'atr', 'stoch_rsi']
            predictor = self.model_manager.create_price_predictor(
                sequence_length=train_config['sequence_length'],
                features=6,  # Número correto de features usadas no prepare_data
                prediction_horizon=1
            )
            
            # Constrói arquitetura
            predictor.build_model(
                lstm_units=train_config['lstm_units'],
                dropout_rate=train_config['dropout_rate'],
                learning_rate=train_config['learning_rate']
            )
            
            # Prepara dados
            X_train, y_train_dict, X_test, y_test_dict = predictor.prepare_data(
                data, target_column='close', test_size=train_config['test_size']
            )
            
            if X_train is None or len(X_train) == 0:
                logger.error(f"Falha na preparação dos dados para {symbol}")
                return False, {}
            
            # Divisão treino/validação
            val_size = int(len(X_train) * train_config['validation_split'])
            X_val = X_train[-val_size:]
            y_val_dict = {key: val[-val_size:] for key, val in y_train_dict.items()}
            X_train = X_train[:-val_size]
            y_train_dict = {key: val[:-val_size] for key, val in y_train_dict.items()}
            
            logger.info(f"Dados divididos - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
            
            # Treinamento
            history = predictor.train(
                X_train, y_train_dict, X_val, y_val_dict,
                epochs=train_config['epochs'],
                batch_size=train_config['batch_size']
            )
            
            # Avaliação
            metrics = predictor.evaluate(X_test, y_test_dict)
            
            # Validar performance mínima
            if not self._validate_model_performance(metrics):
                logger.warning(f"Performance do modelo para {symbol} abaixo do esperado")
                return False, {}
            
            # Adiciona informações de treinamento
            metrics.update({
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'test_samples': len(X_test),
                'epochs_trained': len(history['loss']),
                'final_loss': history['loss'][-1],
                'final_val_loss': history['val_loss'][-1],
                'model_type': 'price_prediction'
            })
            
            # Salva modelo
            save_success = self.model_manager.save_models(
                symbol, 'price_prediction', metrics
            )
            
            if save_success:
                # Atualiza registro no banco
                self._update_trainer_record(symbol, 'price_prediction', metrics)
            
            logger.info(f"Treinamento de preços concluído para {symbol} - RMSE: {metrics.get('rmse', 0):.6f}")
            
            return save_success, metrics
            
        except Exception as e:
            logger.error(f"Erro no treinamento de predição de preços para {symbol}: {e}")
            return False, {}
    
    def train_signal_classifier(self, symbol: str, data: pd.DataFrame,
                              config: Optional[Dict] = None) -> Tuple[bool, Dict[str, Any]]:
        """
        Treina modelo de classificação de sinais.
        
        Args:
            symbol: Símbolo do ativo
            data: Dados de treinamento
            config: Configuração personalizada
            
        Returns:
            Tuple (sucesso, métricas)
        """
        try:
            logger.info(f"Iniciando treinamento de classificação de sinais para {symbol}")
            
            # Configuração padrão
            train_config = {
                'sequence_length': DEFAULT_LSTM_SEQUENCE_LENGTH,
                'lstm_units': [64, 32],
                'dropout_rate': 0.3,
                'learning_rate': 0.001,
                'epochs': 50,
                'batch_size': 32,
                'test_size': 0.2,
                'validation_split': 0.2
            }
            
            if config:
                train_config.update(config)
            
            # Cria modelo
            classifier = self.model_manager.create_signal_classifier(
                sequence_length=train_config['sequence_length']
            )
            
            # Constrói arquitetura
            classifier.build_model(
                lstm_units=train_config['lstm_units'],
                dropout_rate=train_config['dropout_rate'],
                learning_rate=train_config['learning_rate']
            )
            
            # Prepara dados
            X_train, X_test, y_train, y_test = classifier.prepare_data(
                data, test_size=train_config['test_size']
            )
            
            # Divisão treino/validação
            val_size = int(len(X_train) * train_config['validation_split'])
            X_val = X_train[-val_size:]
            y_val = y_train[-val_size:]
            X_train = X_train[:-val_size]
            y_train = y_train[:-val_size]
            
            logger.info(f"Dados de classificação divididos - Train: {X_train.shape}, Val: {X_val.shape}")
            
            # Treinamento
            history = classifier.train(
                X_train, y_train, X_val, y_val,
                epochs=train_config['epochs'],
                batch_size=train_config['batch_size']
            )
            
            # Avaliação
            test_results = classifier.model.evaluate(X_test, y_test, verbose=0)
            
            metrics = {
                'accuracy': test_results[1] if len(test_results) > 1 else 0.0,
                'precision': test_results[2] if len(test_results) > 2 else 0.0,
                'recall': test_results[3] if len(test_results) > 3 else 0.0,
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'test_samples': len(X_test),
                'epochs_trained': len(history['loss']),
                'final_accuracy': history['accuracy'][-1],
                'final_val_accuracy': history['val_accuracy'][-1],
                'model_type': 'signal_classification'
            }
            
            # Calcula F1-score
            if metrics['precision'] > 0 and metrics['recall'] > 0:
                metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
            else:
                metrics['f1_score'] = 0.0
            
            # Salva modelo
            save_success = self.model_manager.save_models(
                symbol, 'signal_classification', metrics
            )
            
            if save_success:
                # Atualiza registro no banco
                self._update_trainer_record(symbol, 'signal_classification', metrics)
            
            logger.info(f"Treinamento de sinais concluído para {symbol} - Accuracy: {metrics.get('accuracy', 0):.4f}")
            
            return save_success, metrics
            
        except Exception as e:
            logger.error(f"Erro no treinamento de classificação de sinais para {symbol}: {e}")
            return False, {}
    
    def train_symbol(self, symbol: str, timeframe: str = 'M15',
                    train_both: bool = True) -> Dict[str, Any]:
        """
        Treina modelos para um símbolo específico.
        
        Args:
            symbol: Símbolo do ativo
            timeframe: Timeframe dos dados
            train_both: Se deve treinar ambos os modelos
            
        Returns:
            Resultados do treinamento
        """
        try:
            logger.info(f"Iniciando treinamento completo para {symbol}")
            
            # Prepara dados
            data = self.prepare_training_data(symbol, timeframe)
            if data is None:
                return {'success': False, 'error': 'Falha na preparação dos dados'}
            
            results = {
                'symbol': symbol,
                'timeframe': timeframe,
                'data_samples': len(data),
                'success': True,
                'models_trained': []
            }
            
            # Treina preditor de preços
            if train_both or 'price' in str(train_both).lower():
                try:
                    price_success, price_metrics = self.train_price_predictor(symbol, data)
                    results['price_prediction'] = {
                        'success': price_success,
                        'metrics': price_metrics
                    }
                    if price_success:
                        results['models_trained'].append('price_prediction')
                except Exception as e:
                    logger.error(f"Erro no treinamento de preços para {symbol}: {e}")
                    results['price_prediction'] = {'success': False, 'error': str(e)}
            
            # Treina classificador de sinais
            if train_both or 'signal' in str(train_both).lower():
                try:
                    signal_success, signal_metrics = self.train_signal_classifier(symbol, data)
                    results['signal_classification'] = {
                        'success': signal_success,
                        'metrics': signal_metrics
                    }
                    if signal_success:
                        results['models_trained'].append('signal_classification')
                except Exception as e:
                    logger.error(f"Erro no treinamento de sinais para {symbol}: {e}")
                    results['signal_classification'] = {'success': False, 'error': str(e)}
            
            # Atualiza histórico
            self.training_history[symbol] = {
                'last_training': datetime.now(),
                'results': results
            }
            
            logger.info(f"Treinamento concluído para {symbol} - Modelos: {results['models_trained']}")
            
            return results
            
        except Exception as e:
            logger.error(f"Erro no treinamento completo para {symbol}: {e}")
            return {'success': False, 'error': str(e)}
    
    def train_multiple_symbols(self, symbols: List[str], timeframe: str = 'M15',
                             max_workers: int = 2) -> Dict[str, Any]:
        """
        Treina modelos para múltiplos símbolos em paralelo.
        
        Args:
            symbols: Lista de símbolos
            timeframe: Timeframe dos dados
            max_workers: Número máximo de workers paralelos
            
        Returns:
            Resultados consolidados
        """
        try:
            logger.info(f"Iniciando treinamento para {len(symbols)} símbolos")
            
            results = {
                'total_symbols': len(symbols),
                'successful_trainings': 0,
                'failed_trainings': 0,
                'results_by_symbol': {},
                'start_time': datetime.now()
            }
            
            # Treinamento paralelo
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submete tarefas
                future_to_symbol = {
                    executor.submit(self.train_symbol, symbol, timeframe): symbol
                    for symbol in symbols
                }
                
                # Coleta resultados
                for future in as_completed(future_to_symbol):
                    symbol = future_to_symbol[future]
                    try:
                        result = future.result()
                        results['results_by_symbol'][symbol] = result
                        
                        if result.get('success', False):
                            results['successful_trainings'] += 1
                        else:
                            results['failed_trainings'] += 1
                            
                        logger.info(f"Treinamento concluído para {symbol}: {result.get('success', False)}")
                        
                    except Exception as e:
                        logger.error(f"Erro no treinamento de {symbol}: {e}")
                        results['results_by_symbol'][symbol] = {
                            'success': False,
                            'error': str(e)
                        }
                        results['failed_trainings'] += 1
            
            results['end_time'] = datetime.now()
            results['total_time'] = (results['end_time'] - results['start_time']).total_seconds()
            
            logger.info(f"Treinamento múltiplo concluído - Sucessos: {results['successful_trainings']}, "
                       f"Falhas: {results['failed_trainings']}")
            
            return results
            
        except Exception as e:
            logger.error(f"Erro no treinamento múltiplo: {e}")
            return {'success': False, 'error': str(e)}
    
    def retrain_if_needed(self, symbol: str, min_accuracy: float = 0.6,
                         max_age_days: int = 7) -> bool:
        """
        Retreina modelos se necessário baseado em critérios.
        
        Args:
            symbol: Símbolo do ativo
            min_accuracy: Accuracy mínima aceitável
            max_age_days: Idade máxima do modelo em dias
            
        Returns:
            True se retreinou
        """
        try:
            session = get_session()
            
            # Verifica modelo existente
            trainer_record = get_model_trainer(symbol, 'M15')
            
            should_retrain = False
            reasons = []
            
            if not trainer_record:
                should_retrain = True
                reasons.append("Nenhum modelo encontrado")
            else:
                # Verifica idade
                age_days = (datetime.now() - trainer_record.last_training).days
                if age_days > max_age_days:
                    should_retrain = True
                    reasons.append(f"Modelo muito antigo ({age_days} dias)")
                
                # Verifica accuracy
                if trainer_record.best_accuracy < min_accuracy:
                    should_retrain = True
                    reasons.append(f"Accuracy baixa ({trainer_record.best_accuracy:.3f})")
            
            session.close()
            
            if should_retrain:
                logger.info(f"Retreinando {symbol} - Razões: {', '.join(reasons)}")
                result = self.train_symbol(symbol)
                return result.get('success', False)
            
            return False
            
        except Exception as e:
            logger.error(f"Erro na verificação de retreinamento para {symbol}: {e}")
            return False
    
    def _update_trainer_record(self, symbol: str, model_type: str, metrics: Dict[str, Any]) -> None:
        """
        Atualiza registro do treinador no banco de dados.
        
        Args:
            symbol: Símbolo do ativo
            model_type: Tipo do modelo
            metrics: Métricas do treinamento
        """
        try:
            session = get_session()
            
            # Busca registro existente
            trainer_record = get_model_trainer(symbol, 'M15')
            
            if trainer_record:
                # Atualiza registro existente
                trainer_record.last_training = datetime.now()
                trainer_record.training_count += 1
                trainer_record.best_accuracy = max(
                    trainer_record.best_accuracy,
                    metrics.get('accuracy', metrics.get('direction_accuracy', 0)) / 100
                )
                trainer_record.last_loss = metrics.get('loss', metrics.get('rmse', 0))
                trainer_record.model_state = MODEL_STATES['TRAINED']
                
                session.merge(trainer_record)
                session.commit()
            else:
                # Cria novo registro
                new_trainer = ModelTrainerDB(
                    symbol=symbol,
                    model_type=model_type,
                    last_training=datetime.now(),
                    training_count=1,
                    best_accuracy=metrics.get('accuracy', metrics.get('direction_accuracy', 0)) / 100,
                    last_loss=metrics.get('loss', metrics.get('rmse', 0)),
                    model_state=MODEL_STATES['TRAINED'],
                    hyperparameters=json.dumps({
                        'sequence_length': DEFAULT_LSTM_SEQUENCE_LENGTH,
                        'epochs': metrics.get('epochs_trained', 0),
                        'training_samples': metrics.get('training_samples', 0)
                    })
                )
                
                session.add(new_trainer)
                session.commit()
            
            session.close()
            
        except Exception as e:
            logger.error(f"Erro ao atualizar registro do treinador: {e}")
    
    def get_training_status(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Obtém status do treinamento.
        
        Args:
            symbol: Símbolo específico (opcional)
            
        Returns:
            Status do treinamento
        """
        try:
            session = get_session()
            
            if symbol:
                # Status de um símbolo específico
                trainer_record = get_model_trainer(symbol, 'M15')
                
                if trainer_record:
                    status = {
                        'symbol': symbol,
                        'last_training': trainer_record.last_training,
                        'training_count': trainer_record.training_count,
                        'best_accuracy': trainer_record.best_accuracy,
                        'last_loss': trainer_record.last_loss,
                        'model_state': trainer_record.model_state,
                        'days_since_training': (datetime.now() - trainer_record.last_training).days
                    }
                else:
                    status = {
                        'symbol': symbol,
                        'trained': False,
                        'message': 'Nenhum treinamento encontrado'
                    }
            else:
                # Status geral
                # Aqui você poderia implementar uma query para todos os símbolos
                status = {
                    'training_history': self.training_history,
                    'total_symbols_trained': len(self.training_history)
                }
            
            session.close()
            
            return status
            
        except Exception as e:
            logger.error(f"Erro ao obter status do treinamento: {e}")
            return {'error': str(e)}
    
    def cleanup_old_models(self, max_age_days: int = 30) -> int:
        """
        Remove modelos antigos do disco.
        
        Args:
            max_age_days: Idade máxima em dias
            
        Returns:
            Número de arquivos removidos
        """
        try:
            models_dir = self.model_manager.models_dir
            removed_count = 0
            
            if not os.path.exists(models_dir):
                return 0
            
            cutoff_date = datetime.now() - timedelta(days=max_age_days)
            
            for filename in os.listdir(models_dir):
                file_path = os.path.join(models_dir, filename)
                
                if os.path.isfile(file_path):
                    # Verifica data de modificação
                    mod_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                    
                    if mod_time < cutoff_date:
                        try:
                            os.remove(file_path)
                            removed_count += 1
                            logger.info(f"Modelo antigo removido: {filename}")
                        except Exception as e:
                            logger.error(f"Erro ao remover {filename}: {e}")
            
            logger.info(f"Limpeza concluída - {removed_count} arquivos removidos")
            
            return removed_count
            
        except Exception as e:
            logger.error(f"Erro na limpeza de modelos antigos: {e}")
            return 0
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove valores NaN e outliers"""
        try:
            # Remove NaN
            data = data.dropna()
            
            # Remove outliers usando IQR
            for column in ['close', 'high', 'low', 'open', 'tick_volume']:
                if column in data.columns:
                    Q1 = data[column].quantile(0.25)
                    Q3 = data[column].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    data = data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
            
            return data
            
        except Exception as e:
            logger.error(f"Erro ao limpar dados: {e}")
            return data
    
    def _add_engineered_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features de engenharia"""
        try:
            # Features de preço
            data['price_change'] = data['close'].pct_change()
            data['high_low_ratio'] = data['high'] / data['low']
            
            # Features de volatilidade
            data['volatility'] = data['close'].rolling(window=20).std()
            data['volatility_ratio'] = data['volatility'] / data['volatility'].rolling(window=50).mean()
            
            # Features de momentum
            data['momentum_5'] = data['close'] / data['close'].shift(5)
            data['momentum_10'] = data['close'] / data['close'].shift(10)
            
            return data
            
        except Exception as e:
            logger.error(f"Erro ao adicionar features de engenharia: {e}")
            return data
    
    def _should_retrain(self, symbol: str) -> bool:
        """Verifica se o modelo precisa ser retreinado baseado em critérios avançados"""
        try:
            # Verificar se existe modelo
            if symbol not in self.model_manager.models:
                logger.info(f"Nenhum modelo encontrado para {symbol}, retreinamento necessário")
                return True
            
            # Verificar idade do modelo
            session = get_session()
            trainer_record = get_model_trainer(symbol, 'M15')
            
            if trainer_record:
                hours_since_retrain = (datetime.now() - trainer_record.last_training).total_seconds() / 3600
                if hours_since_retrain > 24:  # 24 horas
                    logger.info(f"Modelo para {symbol} muito antigo ({hours_since_retrain:.1f}h), retreinamento necessário")
                    session.close()
                    return True
                
                # Verificar taxa de vitória
                if trainer_record.best_accuracy < 0.6:
                    logger.info(f"Taxa de vitória baixa para {symbol} ({trainer_record.best_accuracy:.2%}), retreinamento necessário")
                    session.close()
                    return True
            
            session.close()
            return False
            
        except Exception as e:
            logger.error(f"Erro ao verificar necessidade de retreinamento: {e}")
            return True
    
    def _validate_model_performance(self, metrics: Dict[str, Any]) -> bool:
        """Valida se a performance do modelo é aceitável com critérios avançados"""
        try:
            # Critérios mínimos de performance
            min_accuracy = 0.6
            max_rmse = 0.1
            min_precision = 0.55
            min_recall = 0.55
            max_loss = 0.5
            
            # Verificar múltiplas métricas
            accuracy = metrics.get('accuracy', metrics.get('direction_accuracy', 0))
            rmse = metrics.get('rmse', float('inf'))
            precision = metrics.get('precision', 0)
            recall = metrics.get('recall', 0)
            loss = metrics.get('loss', float('inf'))
            
            # Validações
            if accuracy < min_accuracy:
                logger.warning(f"Accuracy muito baixa: {accuracy:.3f} < {min_accuracy}")
                return False
                
            if rmse > max_rmse:
                logger.warning(f"RMSE muito alto: {rmse:.3f} > {max_rmse}")
                return False
                
            if precision > 0 and precision < min_precision:
                logger.warning(f"Precision muito baixa: {precision:.3f} < {min_precision}")
                return False
                
            if recall > 0 and recall < min_recall:
                logger.warning(f"Recall muito baixo: {recall:.3f} < {min_recall}")
                return False
                
            if loss > max_loss:
                logger.warning(f"Loss muito alto: {loss:.3f} > {max_loss}")
                return False
            
            # Verificar se há overfitting
            train_accuracy = metrics.get('train_accuracy', 0)
            val_accuracy = metrics.get('val_accuracy', accuracy)
            
            if train_accuracy > 0 and val_accuracy > 0 and train_accuracy - val_accuracy > 0.1:
                logger.warning(f"Possível overfitting detectado: train_acc={train_accuracy:.3f}, val_acc={val_accuracy:.3f}")
                return False
            
            logger.info(f"Modelo passou na validação de performance: acc={accuracy:.3f}, rmse={rmse:.3f}")
            return True
            
        except Exception as e:
            logger.error(f"Erro na validação de performance: {e}")
            return False