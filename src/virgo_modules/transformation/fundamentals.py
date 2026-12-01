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

GLOBAL_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


class DataTransformations:
    def __init__(self, data:pl.DataFrame):
        self.df = data
        self._inspect(data.columns)
        self.param_collector = {"features": [], "signals": []}

    def compute_log_return(self, lags, apply_on, feature_name=False, save_params: bool = True):
        """
        compute log return given some lags

        Parameters
        ----------
        lags (int): lag to apply log return
        apply_on (str): column to apply log return
        feature_name (str): rename resuling name

        Returns
        -------
        None
        """

        feature_name = feature_name if feature_name else f"{apply_on}_log_return"
        self.df = self.df.with_columns(
            (pl.col(apply_on) / pl.col(apply_on).shift(lags)).log().alias(feature_name)
        )
        if save_params:
            self.param_collector[feature_name] = {"lags": lags, "apply_on": apply_on}

    def compute_log_volatility(self, trad_days, apply_on, feature_name=False, save_params: bool = True):
        """
        compute log return given some lags

        Parameters
        ----------
        trad_days (int): window function to calculate standard deviation
        apply_on (str): column to apply computation
        feature_name (str): resulting feature name

        Returns
        -------
        None
        """
        feature_name = feature_name if feature_name else f"{apply_on}_log_return_{trad_days}"
        self.df = self.df.with_columns(
            (pl.col(apply_on).rolling_std(trad_days) * np.sqrt(252)).alias(feature_name)
        )
        if save_params:
            self.param_collector[feature_name] = {"trad_days": trad_days, "apply_on": apply_on}

    def compute_rsi(self, window:int = 14, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"RSI_{window}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        rsi = RSIIndicator(close = close, window = window).rsi()
        rsi = rsi.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, rsi))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_relative_ma(self, ma1, ma2, apply_on:str = 'Close', threshold:float = 1.5, compute_clip_bands: bool = False, save_params: bool = True):
        feature_name = f"rel_ma_spread_{ma1}d_{ma2}d_on_{apply_on}"

        ma1_col = f"MA_{ma1}"
        ma2_col = f"MA_{ma2}"

        self.df = (
            self.df.with_row_index("_row")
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
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"ma1": ma1, "ma2": ma2, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_roc(self, window:int = 14, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"ROC_{window}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        roc = ROCIndicator(close = close, window = window).roc()
        roc = roc.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, roc))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_stoch_rsi(self, window:int = 14, smooth1:int = 3, smooth2:int = 3, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"StochRSI_{window}d_{smooth1}d_{smooth2}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        stoch_rsi = StochRSIIndicator(close = close, window = window, smooth1 = smooth1, smooth2 = smooth2).stochrsi()
        stoch_rsi = stoch_rsi.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, stoch_rsi))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "smooth1": smooth1, "smooth2": smooth2, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_stochastic_oscillator(self, window:int = 14, smooth1:int = 3, smooth2:int = 3, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"StochasticOscillator_{window}d_{smooth1}d_{smooth2}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        stoch_osc = StochasticOscillator(close = close, window = window, smooth1 = smooth1, smooth2 = smooth2).stoch()
        stoch_osc = stoch_osc.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, stoch_osc))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "smooth1": smooth1, "smooth2": smooth2, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_williams_r(self, window:int = 14, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"WilliamsR_{window}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        williams_r = WilliamsRIndicator(close = close, window = window).williams_r()
        williams_r = williams_r.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, williams_r))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def compute_vortex(self, window:int = 14, apply_on:str = 'Close', compute_clip_bands: bool = False, threshold:float = 1.5, save_params: bool = True):
        feature_name = f"Vortex_{window}d_on_{apply_on}"
        close = self.df.select(apply_on).to_numpy()
        vortex = VortexIndicator(close = close, window = window).vortex_indicator_pos()
        vortex = vortex.replace([np.inf, -np.inf], 0).fillna(method = 'ffill')
        self.df = self.df.with_columns(pl.Series(feature_name, vortex))

        if compute_clip_bands:
            self._compute_clip_bands(feature_name, threshold)

        if save_params:
            self.param_collector[feature_name] = {"window": window, "apply_on": apply_on}
            if compute_clip_bands:
                self.param_collector[feature_name]["threshold"] = threshold
                self.log_features_standard(feature_name)

    def _inspect(self, columns: list):
        for col in columns:
            if col not in GLOBAL_COLUMNS:
                raise ValueError(f"Column '{col}' not found in the DataFrame.")


    def _compute_clip_bands(self,feature_name:str, threshold:float):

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

        self.df = (
            self.df.with_row_index("_row")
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
            .drop(["_row", norm, up_rs, low_rs, f"lower_{f}", f"upper_{f}"])
        )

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
        self.param_collector["signals"].append(f'signal_up_{feature_name}')
        self.param_collector["signals"].append(f'signal_low_{feature_name}')