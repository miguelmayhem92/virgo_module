import numpy as np
import polars as pl
from ta.momentum import (
    ROCIndicator,
    RSIIndicator,
    StochasticOscillator,
    StochRSIIndicator,
    WilliamsRIndicator,
)
from ta.trend import VortexIndicator


class DataTransformations:
    def __init__(self):
        self.last_produced_feature_name = None
        self.param_collector = {"features": [], "signals": []}

    def compute_log_return(self, df:pl.DataFrame, lags:int=3, apply_to:str="Close", feature_name:bool   =False, save_params: bool = True)-> pl.DataFrame:
        """
        compute log return given some lags

        Parameters
        ----------
        lags (int): lag to apply log return
        apply_to (str): column to apply log return
        feature_name (str): rename resuling name

        Returns
        -------
        None
        """

        feature_name = feature_name if feature_name else f"{apply_to}_log_return"
        df = df.with_columns(
            (pl.col(apply_to) / pl.col(apply_to).shift(lags)).log().alias(feature_name)
        )
        if save_params:
            self.param_collector[feature_name] = {"lags": lags, "apply_to": apply_to}
        self.last_produced_feature_name = feature_name
        return df

    def compute_log_volatility(self, df:pl.DataFrame, apply_to:str, trad_days:int=20, feature_name:bool = False, save_params: bool = True)-> pl.DataFrame:
        """
        compute log volatility given some trading days

        Parameters
        ----------
        trad_days (int): window function to calculate standard deviation
        apply_to (str): column to apply computation
        feature_name (str): resulting feature name

        Returns
        -------
        None
        """
        feature_name = feature_name if feature_name else f"{apply_to}_volatility_{trad_days}td"
        df = df.with_columns(
            (pl.col(apply_to).rolling_std(trad_days) * np.sqrt(252)).alias(feature_name)
        )
        if save_params:
            self.param_collector[feature_name] = {"trad_days": trad_days, "apply_to": apply_to}
        self.last_produced_feature_name = feature_name
        return df

    def compute_rsi(self, df:pl.DataFrame, window:int = 14, apply_to:str = 'Close',
                     compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True) -> pl.DataFrame:
        feature_name = f"RSI_{window}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        rsi = RSIIndicator(close = close, window = window).rsi()
        rsi = rsi.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, rsi))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_to": apply_to}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_relative_ma(self, df:pl.DataFrame, ma1:int=4, ma2:int=7, apply_to:str = 'Close', threshold:float = 1.5, compute_clip_bands: bool = False, save_params: bool = True)-> pl.DataFrame:
        feature_name = f"rel_ma_spread_{ma1}d_{ma2}d_on_{apply_to}"

        ma1_col = f"MA_{ma1}"
        ma2_col = f"MA_{ma2}"

        df = (
            df.with_row_index("_row")
            .sort("Date")
            .with_columns(
                pl.col("Close").rolling_mean(window_size=ma1, min_samples=1).alias(ma1_col),
                pl.col("Close").rolling_mean(window_size=ma2, min_samples=1).alias(ma2_col),
            )
            # Restore original row order
            .sort("_row")
            .with_columns((pl.col(ma1_col) / pl.col(ma2_col)).alias(feature_name))
            .drop("_row", ma1_col, ma2_col)
        )
        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"ma1": ma1, "ma2": ma2, "apply_to": apply_to}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_roc(self, df:pl.DataFrame, window:int = 14, apply_to:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True)-> pl.DataFrame:
        feature_name = f"ROC_{window}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        roc = ROCIndicator(close = close, window = window).roc()
        roc = roc.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, roc))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_to": apply_to}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_stoch_rsi(self, df:pl.DataFrame, window:int = 14, smooth1:int = 3, smooth2:int = 3, apply_to:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True)-> pl.DataFrame:
        feature_name = f"StochRSI_{window}d_{smooth1}d_{smooth2}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        stoch_rsi = StochRSIIndicator(close = close, window = window, smooth1 = smooth1, smooth2 = smooth2).stochrsi()
        stoch_rsi = stoch_rsi.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, stoch_rsi))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "smooth1": smooth1, "smooth2": smooth2, "apply_to": apply_to}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_stochastic_oscillator(
            self,df:pl.DataFrame, window:int = 14, smooth_window:int = 3, 
            apply_to:str = 'Close', apply_to_high:str = 'High', apply_to_low:str = 'Low',
            compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True
            )-> pl.DataFrame:
        feature_name = f"StochasticOscillator_{window}d_{smooth_window}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        high = df.select(apply_to_high).to_pandas()[apply_to_high]
        low = df.select(apply_to_low).to_pandas()[apply_to_low]
        stoch_osc = StochasticOscillator(close = close, high = high, low = low, window = window, smooth_window = smooth_window).stoch()
        stoch_osc = stoch_osc.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, stoch_osc))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "smooth_window": smooth_window, "apply_to": apply_to, "apply_to_high": apply_to_high, "apply_to_low": apply_to_low}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_williams_r(
            self, df:pl.DataFrame, lbp:int = 14, 
            apply_to:str = 'Close', apply_to_high:str = 'High', apply_to_low:str = 'Low',
            compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True
            )-> pl.DataFrame:
        feature_name = f"WilliamsR_{lbp}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        high = df.select(apply_to_high).to_pandas()[apply_to_high]
        low = df.select(apply_to_low).to_pandas()[apply_to_low]
        williams_r = WilliamsRIndicator(close = close, high = high, low = low, lbp = lbp).williams_r()
        williams_r = williams_r.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, williams_r))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"lbp": lbp, "apply_to": apply_to, "apply_to_high": apply_to_high, "apply_to_low": apply_to_low}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    def compute_vortex(
            self, df:pl.DataFrame, window:int = 14, 
            apply_to:str = 'Close', apply_to_high:str = 'High', apply_to_low:str = 'Low',
            compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True
            )-> pl.DataFrame:
        feature_name = f"Vortex_{window}d_on_{apply_to}"
        close = df.select(apply_to).to_pandas()[apply_to]
        high = df.select(apply_to_high).to_pandas()[apply_to_high]
        low = df.select(apply_to_low).to_pandas()[apply_to_low]
        vortex = VortexIndicator(close = close, high = high, low = low, window = window).vortex_indicator_pos()
        vortex = vortex.replace([np.inf, -np.inf], 0).ffill()
        df = df.with_columns(pl.Series(feature_name, vortex))

        if compute_clip_bands:
            df = self._compute_clip_bands(df, feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_to": apply_to, "apply_to_high": apply_to_high, "apply_to_low": apply_to_low}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)
        self.last_produced_feature_name = feature_name
        return df

    @staticmethod
    def _compute_clip_bands(df:pl.DataFrame, feature_name:str, threshold:float)-> pl.DataFrame:

        """
        compute outlier detection for a given signal, Note that this follows mean reversion procedure and feature has to be stationary. Also botton and roof resulting signals is attached to the dataframe

        Parameters
        ----------
        feature_name (str): feature name
        threshold (float): alpha or z thresholds for normalized returns

        Returns
        -------
        None
        """

        f = feature_name
        norm = f"norm_{f}"
        up_rs = f"up_rollstd_{f}"
        low_rs = f"low_rollstd_{f}"

        df = (
            df.with_row_index("_row")
            .with_columns(
                ((pl.col(f) - pl.col(f).mean()) / pl.col(f).std()).alias(norm)
            )
            # Rolling stats run in Date order, as in the pandas version
            .sort("Date")
            .with_columns(
                pl.col(norm).clip(0, 100).rolling_std(50).alias(up_rs),
                pl.col(norm).clip(-100, 0).rolling_std(50).alias(low_rs),
            )
            # Restore original row order
            .sort("_row")
            .with_columns(
                (threshold * pl.col(up_rs) + pl.col(norm).mean()).alias(f"upper_{f}"),
                (-threshold * pl.col(low_rs) + pl.col(norm).mean()).alias(f"lower_{f}"),
            )
            .with_columns(
                (pl.col(norm) < pl.col(f"lower_{f}")).fill_null(False).cast(pl.Int64).alias(f"signal_low_{f}"),
                (pl.col(norm) > pl.col(f"upper_{f}")).fill_null(False).cast(pl.Int64).alias(f"signal_up_{f}"),
            )
            .drop(["_row", up_rs, low_rs, f"lower_{f}", f"upper_{f}"])
        )
        return df

    def log_features_standard(self, feature_name):
        """
        save resulting feature names in an standard structure

        Parameters
        ----------
        feature_name (str): feature name

        Returns
        -------
        None
        """
        self.param_collector["features"].append(feature_name)
        self.param_collector["features"].append(f'norm_{feature_name}')
        self.param_collector["signals"].append(f'signal_up_{feature_name}')
        self.param_collector["signals"].append(f'signal_low_{feature_name}')

    def produce_order_features(self, df:pl.DataFrame, feature_name: str, save_features: bool = False):
        """
        perform a feature that captures high and low values in an index. this is usefull to know duration/persistence of a signal

        Parameters
        ----------
        feature_name (str): name of the feature
        save_features (boolean): True to save feature configuration and feature names
        
        Returns
        -------
        None
        """
        signal_feature_name = f'discrete_signal_{feature_name}'
        order_feature_name = f'order_signal_{feature_name}'

        df = df.with_columns(
            pl.when(pl.col(f'signal_up_{feature_name}') == 1).then(1)
            .when(pl.col(f'signal_low_{feature_name}') == 1).then(-1)
            .otherwise(0)
            .alias(signal_feature_name)
        ).sort('Date')

        ## indexing chains
        df = df.with_columns(
            pl.col(signal_feature_name).shift(1).alias(f'lag_{signal_feature_name}')
        )
        df = df.with_columns(
            pl.when(pl.col(f'lag_{signal_feature_name}') != pl.col(signal_feature_name)).then(1).otherwise(0).alias('breack')
        )
        df = (
            df.with_columns(
                pl.col("Date").rank(method="ordinal").over("breack").alias("chain_id")
            )
            .with_columns(
                pl.when(pl.col("breack") == 1)
                .then(pl.col("chain_id"))
                .otherwise(None)
                .fill_null(strategy="forward")
                .alias("chain_id")
            )
            .with_columns(
                pl.when(pl.col("chain_id").is_not_null())
                .then(
                    pl.col("Date").rank(method="ordinal").over("chain_id")
                    * pl.col(signal_feature_name)
                )
                .otherwise(None)
                .alias(order_feature_name)
            )
            .drop([f"lag_{signal_feature_name}", "breack", "chain_id"])
        )

        ## saving features
        if save_features:
            self.param_collector["signals"].append(order_feature_name)
            self.param_collector["signals"].append(signal_feature_name)
        return df
    
    def get_order_feature_nosignal(self, df:pl.DataFrame, feature_name: str, save_features: bool = False):
        """
        perform a feature that captures number of steps after the end of a signal

        Parameters
        ----------
        feature_name (str): name of the feature
        save_features (boolean): True to save feature configuration and feature names
        
        Returns
        -------
        None
        """
        order_feature_name = f'order_signal_{feature_name}'
        ns_order_feature_name = f'ns_order_{feature_name}'
        norm_feature = f'norm_{feature_name}'

        ev = pl.col("flag").is_not_null().cum_sum()  # running count of flag events
        df = (
            df.sort("Date")
            .with_columns(pl.col(order_feature_name).shift(1).alias("lag_"))
            .with_columns(
                pl.when(
                    (pl.col(order_feature_name) == 0) & pl.col("lag_").ne_missing(0)
                )
                .then(1)
                .otherwise(None)
                .alias("flag")
            )
            .drop("lag_")
            .with_columns(
                pl.when(ev > 0).then(ev).otherwise(None).alias("order_")
            )
            .with_columns(
                pl.when(pl.col(order_feature_name) == 0)
                .then(pl.col("order_"))
                .otherwise(0)
                .alias("order_")
            )
            .drop("flag")
            .with_columns(
                pl.when(pl.col("order_").is_not_null())
                .then(pl.col("order_").cum_count().over("order_"))
                .otherwise(None)
                .alias("order_")
            )
        )
        
        df = df.with_columns(
            pl.when(pl.col(order_feature_name) == 0)
            .then(pl.col(norm_feature).sign() * pl.col("order_"))
            .otherwise(0)
            .alias(ns_order_feature_name)
        )
        df=df.drop("order_")
        if save_features:
            self.param_collector["signals"].append(ns_order_feature_name)
        return df
