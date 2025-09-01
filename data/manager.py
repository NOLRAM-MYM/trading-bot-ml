"""Gerenciador de dados históricos do MetaTrader 5."""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from config.constants import TIMEFRAMES
from utils.mt5_connection import initialize_mt5, get_mt5_connection

logger = logging.getLogger(__name__)

class DataManager:
    """Classe para gerenciar dados históricos do MetaTrader 5."""
    
    def __init__(self):
        self.data_cache = {}
        self.last_update = {}
        self.cache_duration = timedelta(minutes=5)  # Cache por 5 minutos
    
    def get_historical_data(self, symbol: str, timeframe: str, count: int = 1000) -> Optional[pd.DataFrame]:
        """
        Obtém dados históricos do MetaTrader 5.
        
        Args:
            symbol: Símbolo do ativo
            timeframe: Timeframe (H1, M15, etc.)
            count: Número de barras a obter
            
        Returns:
            DataFrame com dados históricos ou None se erro
        """
        try:
            # Verifica cache
            cache_key = f"{symbol}_{timeframe}_{count}"
            if self._is_cache_valid(cache_key):
                logger.debug(f"Usando dados em cache para {cache_key}")
                return self.data_cache[cache_key].copy()
            
            # Conecta ao MT5 se necessário
            connection = get_mt5_connection()
            if not connection.check_connection():
                logger.error("Falha ao conectar com MetaTrader 5")
                return None
            
            # Converte timeframe
            mt5_timeframe = self._get_mt5_timeframe(timeframe)
            if mt5_timeframe is None:
                logger.error(f"Timeframe inválido: {timeframe}")
                return None
            
            # Obtém dados do MT5
            rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, count)
            
            if rates is None or len(rates) == 0:
                logger.error(f"Nenhum dado obtido para {symbol} {timeframe}")
                return None
            
            # Converte para DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            
            # Renomeia colunas para padrão
            df.columns = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
            
            # Valida dados
            if not self._validate_data(df):
                logger.error(f"Dados inválidos para {symbol} {timeframe}")
                return None
            
            # Atualiza cache
            self.data_cache[cache_key] = df.copy()
            self.last_update[cache_key] = datetime.now()
            
            logger.info(f"Dados obtidos para {symbol} {timeframe}: {len(df)} barras")
            return df
            
        except Exception as e:
            logger.error(f"Erro ao obter dados históricos: {e}")
            return None
    
    def get_latest_price(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Obtém o preço mais recente de um símbolo.
        
        Args:
            symbol: Símbolo do ativo
            
        Returns:
            Dicionário com bid, ask, last ou None se erro
        """
        try:
            connection = get_mt5_connection()
            if not connection.check_connection():
                return None
            
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.error(f"Não foi possível obter tick para {symbol}")
                return None
            
            return {
                'bid': tick.bid,
                'ask': tick.ask,
                'last': tick.last,
                'time': datetime.fromtimestamp(tick.time)
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter preço atual: {e}")
            return None
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Obtém informações do símbolo.
        
        Args:
            symbol: Símbolo do ativo
            
        Returns:
            Dicionário com informações do símbolo ou None se erro
        """
        try:
            connection = get_mt5_connection()
            if not connection.check_connection():
                return None
            
            info = mt5.symbol_info(symbol)
            if info is None:
                logger.error(f"Símbolo não encontrado: {symbol}")
                return None
            
            return {
                'name': info.name,
                'currency_base': info.currency_base,
                'currency_profit': info.currency_profit,
                'currency_margin': info.currency_margin,
                'digits': info.digits,
                'point': info.point,
                'spread': info.spread,
                'volume_min': info.volume_min,
                'volume_max': info.volume_max,
                'volume_step': info.volume_step,
                'trade_contract_size': info.trade_contract_size,
                'trade_mode': info.trade_mode,
                'margin_initial': info.margin_initial,
                'margin_maintenance': info.margin_maintenance
            }
            
        except Exception as e:
            logger.error(f"Erro ao obter informações do símbolo: {e}")
            return None
    
    def get_pip_value(self, symbol: str) -> float:
        """
        Calcula o valor do pip para um símbolo.
        
        Args:
            symbol: Símbolo do ativo
            
        Returns:
            Valor do pip
        """
        try:
            info = self.get_symbol_info(symbol)
            if info is None:
                return 0.0001  # Valor padrão para forex
            
            # Para a maioria dos pares forex
            if info['digits'] == 5 or info['digits'] == 3:
                return info['point'] * 10
            else:
                return info['point']
                
        except Exception as e:
            logger.error(f"Erro ao calcular valor do pip: {e}")
            return 0.0001
    
    def get_asset_type_and_timeframe(self, symbol: str, timeframe: str) -> tuple:
        """
        Determina o tipo de ativo e valida o timeframe.
        
        Args:
            symbol: Símbolo do ativo
            timeframe: Timeframe
            
        Returns:
            Tupla (tipo_ativo, timeframe_validado)
        """
        # Determina tipo de ativo baseado no símbolo
        if any(curr in symbol.upper() for curr in ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']):
            asset_type = 'forex'
        elif any(crypto in symbol.upper() for crypto in ['BTC', 'ETH', 'LTC', 'XRP']):
            asset_type = 'crypto'
        elif symbol.upper().endswith('.US') or symbol.upper().endswith('.NYSE'):
            asset_type = 'stock'
        else:
            asset_type = 'unknown'
        
        # Valida timeframe
        valid_timeframe = timeframe if timeframe in TIMEFRAMES else 'H1'
        
        return asset_type, valid_timeframe
    
    def _get_mt5_timeframe(self, timeframe: str) -> Optional[int]:
        """Converte string de timeframe para constante do MT5."""
        return TIMEFRAMES.get(timeframe)
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Verifica se o cache ainda é válido."""
        if cache_key not in self.data_cache or cache_key not in self.last_update:
            return False
        
        time_diff = datetime.now() - self.last_update[cache_key]
        return time_diff < self.cache_duration
    
    def _validate_data(self, df: pd.DataFrame) -> bool:
        """
        Valida se os dados estão corretos.
        
        Args:
            df: DataFrame com dados
            
        Returns:
            True se dados válidos, False caso contrário
        """
        if df is None or df.empty:
            return False
        
        required_columns = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_columns):
            return False
        
        # Verifica se há valores nulos
        if df[required_columns].isnull().any().any():
            logger.warning("Dados contêm valores nulos")
            return False
        
        # Verifica se high >= low
        if (df['high'] < df['low']).any():
            logger.warning("Dados inconsistentes: high < low")
            return False
        
        # Verifica se open e close estão entre high e low
        if ((df['open'] > df['high']) | (df['open'] < df['low']) |
            (df['close'] > df['high']) | (df['close'] < df['low'])).any():
            logger.warning("Dados inconsistentes: open/close fora do range high/low")
            return False
        
        return True
    
    def get_market_data(self, symbol: str = 'EURUSD', timeframe: str = 'H1', count: int = 100) -> Optional[pd.DataFrame]:
        """
        Obtém dados de mercado para análise.
        
        Args:
            symbol: Símbolo do ativo
            timeframe: Timeframe dos dados
            count: Número de barras
            
        Returns:
            DataFrame com dados de mercado ou None se erro
        """
        try:
            # Usa o método get_historical_data existente
            data = self.get_historical_data(symbol, timeframe, count)
            if data is not None:
                logger.info(f"Dados de mercado obtidos para {symbol}: {len(data)} barras")
            return data
        except Exception as e:
            logger.error(f"Erro ao obter dados de mercado: {e}")
            return None
    
    def clear_cache(self):
        """Limpa o cache de dados."""
        self.data_cache.clear()
        self.last_update.clear()
        logger.info("Cache de dados limpo")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Retorna informações sobre o cache."""
        return {
            'cached_items': len(self.data_cache),
            'cache_keys': list(self.data_cache.keys()),
            'last_updates': {k: v.isoformat() for k, v in self.last_update.items()}
        }