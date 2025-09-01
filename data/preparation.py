"""Funções para preparação de dados para machine learning."""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, List
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from config.constants import MODEL_STATES

logger = logging.getLogger(__name__)

def prepare_lstm_data(df: pd.DataFrame, sequence_length: int = 60, 
                     target_column: str = 'close', 
                     feature_columns: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Prepara dados para treinamento de modelo LSTM.
    
    Args:
        df: DataFrame com dados históricos
        sequence_length: Comprimento da sequência para LSTM
        target_column: Coluna alvo para predição
        feature_columns: Lista de colunas de features (se None, usa todas numéricas)
        
    Returns:
        Tuple com (X, y, scaler)
    """
    try:
        if df is None or df.empty:
            logger.error("DataFrame vazio ou None")
            return np.array([]), np.array([]), None
        
        # Define colunas de features se não especificadas
        if feature_columns is None:
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in feature_columns:
                feature_columns.remove(target_column)
        
        # Verifica se as colunas existem
        missing_cols = [col for col in feature_columns + [target_column] if col not in df.columns]
        if missing_cols:
            logger.error(f"Colunas não encontradas: {missing_cols}")
            return np.array([]), np.array([]), None
        
        # Seleciona e limpa dados
        data = df[feature_columns + [target_column]].copy()
        data = data.dropna()
        
        if len(data) < sequence_length + 1:
            logger.error(f"Dados insuficientes: {len(data)} < {sequence_length + 1}")
            return np.array([]), np.array([]), None
        
        # Normaliza os dados
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        # Cria sequências
        X, y = create_sequences(scaled_data, sequence_length, len(feature_columns))
        
        logger.info(f"Dados preparados: X shape {X.shape}, y shape {y.shape}")
        return X, y, scaler
        
    except Exception as e:
        logger.error(f"Erro ao preparar dados LSTM: {e}")
        return np.array([]), np.array([]), None

def create_sequences(data: np.ndarray, sequence_length: int, 
                    n_features: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria sequências para treinamento LSTM.
    
    Args:
        data: Dados normalizados
        sequence_length: Comprimento da sequência
        n_features: Número de features
        
    Returns:
        Tuple com (X, y)
    """
    try:
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            # Features (todas as colunas exceto a última que é o target)
            X.append(data[i-sequence_length:i, :n_features])
            # Target (última coluna)
            y.append(data[i, -1])
        
        return np.array(X), np.array(y)
        
    except Exception as e:
        logger.error(f"Erro ao criar sequências: {e}")
        return np.array([]), np.array([])

def prepare_classification_data(df: pd.DataFrame, target_column: str = 'signal',
                              feature_columns: Optional[List[str]] = None,
                              test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Prepara dados para classificação (sinais de trading).
    
    Args:
        df: DataFrame com dados
        target_column: Coluna com sinais (0=hold, 1=buy, -1=sell)
        feature_columns: Lista de features
        test_size: Proporção para teste
        
    Returns:
        Tuple com (X_train, X_test, y_train, y_test, scaler)
    """
    try:
        if df is None or df.empty:
            logger.error("DataFrame vazio ou None")
            return np.array([]), np.array([]), np.array([]), np.array([]), None
        
        # Define features se não especificadas
        if feature_columns is None:
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in feature_columns:
                feature_columns.remove(target_column)
        
        # Verifica colunas
        missing_cols = [col for col in feature_columns + [target_column] if col not in df.columns]
        if missing_cols:
            logger.error(f"Colunas não encontradas: {missing_cols}")
            return np.array([]), np.array([]), np.array([]), np.array([]), None
        
        # Prepara dados
        X = df[feature_columns].copy()
        y = df[target_column].copy()
        
        # Remove NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            logger.error("Nenhum dado válido após limpeza")
            return np.array([]), np.array([]), np.array([]), np.array([]), None
        
        # Normaliza features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Divide em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )
        
        logger.info(f"Dados de classificação preparados: Train {X_train.shape}, Test {X_test.shape}")
        return X_train, X_test, y_train, y_test, scaler
        
    except Exception as e:
        logger.error(f"Erro ao preparar dados de classificação: {e}")
        return np.array([]), np.array([]), np.array([]), np.array([]), None

def prepare_classification_data(df: pd.DataFrame, sequence_length: int = 60,
                              feature_columns: Optional[List[str]] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Prepara dados para classificação de sinais com sequências LSTM.
    
    Args:
        df: DataFrame com dados históricos
        sequence_length: Comprimento da sequência para LSTM
        feature_columns: Lista de colunas de features
        
    Returns:
        Tuple com (X, y) onde X tem shape (samples, sequence_length, features)
    """
    try:
        if df is None or df.empty:
            logger.error("DataFrame vazio ou None")
            return None, None
        
        # Define features se não especificadas
        if feature_columns is None:
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove colunas que não são features
            exclude_cols = ['signal', 'target', 'close_future']
            feature_columns = [col for col in feature_columns if col not in exclude_cols]
        
        # Verifica se as colunas existem
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            logger.error(f"Colunas de features não encontradas: {missing_cols}")
            return None, None
        
        # Cria sinais se não existirem
        if 'signal' not in df.columns:
            df = df.copy()
            df['signal'] = create_target_signals(df, method='price_change', threshold=0.001)
        
        # Seleciona dados
        data = df[feature_columns + ['signal']].copy()
        data = data.dropna()
        
        if len(data) < sequence_length + 1:
            logger.error(f"Dados insuficientes: {len(data)} < {sequence_length + 1}")
            return None, None
        
        # Cria sequências
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            # Features (sequência de features)
            X.append(data[feature_columns].iloc[i-sequence_length:i].values)
            # Target (sinal atual)
            signal = data['signal'].iloc[i]
            # Converte sinal para classe (0=hold, 1=buy, 2=sell)
            if signal == 1:  # buy
                y.append(1)
            elif signal == -1:  # sell
                y.append(2)
            else:  # hold
                y.append(0)
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Sequências de classificação criadas: X shape {X.shape}, y shape {y.shape}")
        logger.info(f"Distribuição de classes: Hold={sum(y==0)}, Buy={sum(y==1)}, Sell={sum(y==2)}")
        
        return X, y
        
    except Exception as e:
        logger.error(f"Erro ao preparar sequências de classificação: {e}")
        return None, None

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features adicionais para machine learning.
    
    Args:
        df: DataFrame com dados básicos e indicadores
        
    Returns:
        DataFrame com features adicionais
    """
    try:
        if df is None or df.empty:
            return df
        
        df_features = df.copy()
        
        # Features de preço
        df_features['price_change'] = df_features['close'].pct_change()
        df_features['price_change_2'] = df_features['close'].pct_change(2)
        df_features['price_change_5'] = df_features['close'].pct_change(5)
        
        # Features de volume
        if 'tick_volume' in df_features.columns:
            df_features['volume_change'] = df_features['tick_volume'].pct_change()
            df_features['volume_sma'] = df_features['tick_volume'].rolling(20).mean()
            df_features['volume_ratio'] = df_features['tick_volume'] / df_features['volume_sma']
        
        # Features de volatilidade
        df_features['volatility'] = df_features['close'].rolling(20).std()
        df_features['high_low_ratio'] = (df_features['high'] - df_features['low']) / df_features['close']
        
        # Features de momentum
        if 'rsi' in df_features.columns:
            df_features['rsi_change'] = df_features['rsi'].diff()
            df_features['rsi_oversold'] = (df_features['rsi'] < 30).astype(int)
            df_features['rsi_overbought'] = (df_features['rsi'] > 70).astype(int)
        
        # Features de MACD
        if all(col in df_features.columns for col in ['macd', 'macd_signal']):
            df_features['macd_cross'] = (df_features['macd'] > df_features['macd_signal']).astype(int)
            df_features['macd_divergence'] = df_features['macd'] - df_features['macd_signal']
        
        # Features de tendência
        if all(col in df_features.columns for col in ['sma_20', 'sma_50']):
            df_features['trend_short'] = (df_features['close'] > df_features['sma_20']).astype(int)
            df_features['trend_long'] = (df_features['sma_20'] > df_features['sma_50']).astype(int)
        
        # Features de Bollinger Bands
        if all(col in df_features.columns for col in ['bb_upper', 'bb_lower']):
            df_features['bb_position'] = (df_features['close'] - df_features['bb_lower']) / (df_features['bb_upper'] - df_features['bb_lower'])
            df_features['bb_squeeze'] = (df_features['bb_upper'] - df_features['bb_lower']) / df_features['close']
        
        # Features de tempo
        if df_features.index.dtype == 'datetime64[ns]':
            df_features['hour'] = df_features.index.hour
            df_features['day_of_week'] = df_features.index.dayofweek
            df_features['is_session_start'] = (df_features['hour'] == 9).astype(int)
            df_features['is_session_end'] = (df_features['hour'] == 17).astype(int)
        
        logger.info(f"Features criadas: {len(df_features.columns)} colunas")
        return df_features
        
    except Exception as e:
        logger.error(f"Erro ao criar features: {e}")
        return df

def create_target_signals(df: pd.DataFrame, method: str = 'price_change',
                         threshold: float = 0.001) -> pd.Series:
    """
    Cria sinais alvo para treinamento.
    
    Args:
        df: DataFrame com dados
        method: Método para criar sinais ('price_change', 'trend', 'rsi')
        threshold: Threshold para classificação
        
    Returns:
        Series com sinais (-1=sell, 0=hold, 1=buy)
    """
    try:
        if df is None or df.empty:
            return pd.Series(dtype=int)
        
        signals = pd.Series(0, index=df.index)
        
        if method == 'price_change':
            # Baseado em mudança de preço futura
            future_return = df['close'].shift(-1) / df['close'] - 1
            signals[future_return > threshold] = 1  # Buy
            signals[future_return < -threshold] = -1  # Sell
            
        elif method == 'trend':
            # Baseado em tendência de médias móveis
            if all(col in df.columns for col in ['sma_20', 'sma_50']):
                bullish = (df['sma_20'] > df['sma_50']) & (df['close'] > df['sma_20'])
                bearish = (df['sma_20'] < df['sma_50']) & (df['close'] < df['sma_20'])
                signals[bullish] = 1
                signals[bearish] = -1
                
        elif method == 'rsi':
            # Baseado em RSI
            if 'rsi' in df.columns:
                oversold = df['rsi'] < 30
                overbought = df['rsi'] > 70
                signals[oversold] = 1  # Buy em oversold
                signals[overbought] = -1  # Sell em overbought
        
        logger.info(f"Sinais criados: Buy={sum(signals==1)}, Sell={sum(signals==-1)}, Hold={sum(signals==0)}")
        return signals
        
    except Exception as e:
        logger.error(f"Erro ao criar sinais alvo: {e}")
        return pd.Series(0, index=df.index if df is not None else [])

def validate_data_quality(df: pd.DataFrame, required_columns: List[str]) -> dict:
    """
    Valida a qualidade dos dados.
    
    Args:
        df: DataFrame para validar
        required_columns: Colunas obrigatórias
        
    Returns:
        Dict com resultados da validação
    """
    try:
        if df is None or df.empty:
            return {'valid': False, 'errors': ['DataFrame vazio ou None']}
        
        errors = []
        warnings = []
        
        # Verifica colunas obrigatórias
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            errors.append(f"Colunas faltando: {missing_cols}")
        
        # Verifica valores NaN
        nan_counts = df[required_columns].isna().sum()
        high_nan_cols = nan_counts[nan_counts > len(df) * 0.1].index.tolist()
        if high_nan_cols:
            warnings.append(f"Muitos NaN (>10%): {high_nan_cols}")
        
        # Verifica duplicatas no índice
        if df.index.duplicated().any():
            warnings.append("Índices duplicados encontrados")
        
        # Verifica valores infinitos
        inf_cols = []
        for col in df.select_dtypes(include=[np.number]).columns:
            if np.isinf(df[col]).any():
                inf_cols.append(col)
        if inf_cols:
            warnings.append(f"Valores infinitos em: {inf_cols}")
        
        # Verifica consistência de preços OHLC
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            invalid_ohlc = (
                (df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close'])
            ).sum()
            if invalid_ohlc > 0:
                errors.append(f"Dados OHLC inválidos: {invalid_ohlc} barras")
        
        return {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'total_rows': len(df),
            'nan_percentage': (df.isna().sum().sum() / (len(df) * len(df.columns))) * 100
        }
        
    except Exception as e:
        logger.error(f"Erro na validação de dados: {e}")
        return {'valid': False, 'errors': [f'Erro na validação: {e}']}

def clean_data(df: pd.DataFrame, method: str = 'forward_fill') -> pd.DataFrame:
    """
    Limpa e corrige dados.
    
    Args:
        df: DataFrame para limpar
        method: Método de limpeza ('forward_fill', 'interpolate', 'drop')
        
    Returns:
        DataFrame limpo
    """
    try:
        if df is None or df.empty:
            return df
        
        df_clean = df.copy()
        
        # Remove duplicatas no índice
        df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
        
        # Trata valores infinitos
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        
        # Trata valores NaN
        if method == 'forward_fill':
            df_clean = df_clean.fillna(method='ffill')
        elif method == 'interpolate':
            df_clean = df_clean.interpolate(method='linear')
        elif method == 'drop':
            df_clean = df_clean.dropna()
        
        # Remove outliers extremos (opcional)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.01)
            Q3 = df_clean[col].quantile(0.99)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
        
        logger.info(f"Dados limpos: {len(df_clean)} linhas restantes")
        return df_clean
        
    except Exception as e:
        logger.error(f"Erro ao limpar dados: {e}")
        return df