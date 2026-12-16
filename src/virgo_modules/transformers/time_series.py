import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from tsfresh.feature_extraction import feature_calculators


class MySmartLag(BaseEstimator, TransformerMixin):
    def __init__(self, config:dict, groupby_col:str="asset", date_col:str="Date"):
        self.config = config
        self.groupby_col = groupby_col
        self.date_col = date_col

    def fit(self, X: pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pl.DataFrame, y=None):
        for feature_name, lags in self.config.items():
            for lag in lags:
                feature_name_result = f"{feature_name}_{lag}_lag_skpipe"
                X = (
                    X.with_row_index("_row") # to preserve initial order
                    .sort(self.date_col)
                    .with_columns(
                        pl.col(feature_name)
                        .shift(lag)
                        .over(self.groupby_col, order_by=self.date_col)
                        .alias(feature_name_result)
                    )
                    .with_columns(
                        pl.col(feature_name_result)
                        .fill_null(strategy="backward")
                        .over(self.groupby_col, order_by=self.date_col)
                    )
                    .sort("_row")
                    .drop("_row")
                )
        return X

class MinMaxScalerTs(BaseEstimator, TransformerMixin):
    
    def __init__(self, configs: dict, date_col:str="Date", groupby_col:str="asset"):
        self.configs = configs
        self.date_col = date_col
        self.groupby_col = groupby_col

    def fit(self, X:pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True 
        return self
    
    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        for feature, config in self.configs.items():
            window = config["window"]
            feature_result_name = f"minmax_scaled_{window}d_{feature}"
            X = (
                X
                .with_row_index("_row") # to preserve initial order
                .sort(self.date_col)
                .with_columns(
                    min_ = pl.col(feature).rolling_min_by(
                        self.date_col,
                        window_size=window,
                        min_samples=1
                    ).over(self.groupby_col),
                    max_ = pl.col(feature).rolling_max_by(
                        self.date_col,
                        window_size=window,
                        min_samples=1
                    ).over(self.groupby_col)
                )
                .with_columns(
                    ((pl.col(feature) - pl.col("min_"))
                    /
                    (pl.col("max_") - pl.col("min_")))
                    .alias(feature_result_name)
                )
                .drop(["min_", "max_"])
                .sort("_row")
                .drop("_row")
            )

        return X

class MyTsTransformer(BaseEstimator, TransformerMixin):

    """
    Class that applies inverse hyperbolic sine for feature transformation.
    this class is compatible with scikitlearn pipeline

    Attributes
    ----------
    features : list
        list of features to apply the transformation
    prefix : str
        prefix for the new features. is '' the features are overwrite

    Methods
    -------
    fit(additional="", X=DataFrame, y=None):
        fit transformation.
    transform(X=DataFrame, y=None):
        apply feature transformation
    """

    def __init__(self, feature_base:str, func_config:dict,
                 groupby_col:str="asset", date_col:str="Date"):
        self.feature_base = feature_base
        self.func_config = self._sort_config_items(func_config)
        self.groupby_col = groupby_col
        self.date_col = date_col

    def fit(self, X: pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        for func_name, config in self.func_config.items():
            func_name = func_name.split("__")[1]
            args = config.get("args",{})
            base_window = config["base_window"]
            result_feature_name = config["result_feature_name"]
            udf_func = lambda x: getattr(feature_calculators, func_name)(x.to_numpy(), **args)  # noqa: B023
            X = (
                X.with_row_index("_row")  # to preserve initial order
                .sort(self.date_col)
                .with_columns(
                    pl.col(self.feature_base)
                    .rolling_map(
                        udf_func,
                        window_size=base_window,
                    )
                    .over(self.groupby_col, order_by=self.date_col)
                    .alias(result_feature_name)
                )
                .sort("_row")
                .drop("_row")
            )
        return X
    
    @staticmethod
    def _sort_config_items(config:dict)->dict:
        pairs = [(int(x.split("__")[0]), x) for x in list(config.keys())]
        sorted_pairs = sorted(pairs, key=lambda x: x[0])
        sorted_pairs = [x[1] for x in sorted_pairs]
        return {k:config[k] for k in sorted_pairs}.copy()

class PartialDifferentiation(BaseEstimator, TransformerMixin):
    def __init__(self, apply_on:str, d:float, threshold:float,
                apply_log:bool=True, drop_apply_on:bool=True,
                result_feature_name:str="frac_diff",
                groupby_col:str="asset", date_col:str="Date"
                ):
        self.apply_on = apply_on
        self.d = d
        self.threshold = threshold
        self.apply_log = apply_log
        self.drop_apply_on = drop_apply_on
        self.result_feature_name = result_feature_name
        self.groupby_col = groupby_col
        self.date_col = date_col

    def fit(self, X, y=None):
        self.weigh_matrix = self._get_vector()
        self.weigh_width = len(self.weigh_matrix)
        self.is_fitted_ = True
        return self

    def transform(self, X:pl.DataFrame, y:pl.DataFrame=None):
        X = X.with_row_index("_row") # to preserve initial order
        X = X.sort("Date").with_columns(
                pl.col(self.apply_on).alias("apply_on")
            )

        if self.apply_log:
            X = X.with_columns(
                pl.col("apply_on").log().alias("apply_on")
            )

        X = X.with_columns(
            pl.col("apply_on")
            .map_batches(self._frac_diff, return_dtype=pl.Float64)
            .over(self.groupby_col, order_by=self.date_col)
            .alias(self.result_feature_name)
        )
        X = X.sort("_row").drop("_row")
        X = X.drop(["apply_on"])
        if self.drop_apply_on:
            X = X.drop([self.apply_on])
        return X

    def _frac_diff(self, s: pl.Series) -> pl.Series:
        w = self.weigh_matrix.ravel()

        return s.rolling_map(
            lambda window: float(np.dot(w, window.to_numpy())),
            window_size=self.weigh_width,
            min_samples=self.weigh_width,
        )

    def _get_vector(self):
        """
        no matter the time seires
        the vector does not change
        """
        w = [1.0]
        k = 1
        while True:
            w_ = -w[-1] * (self.d - k + 1) / k
            if abs(w_) < self.threshold:
                break
            w.append(w_)
            k += 1
        return np.array(w[::-1]).reshape(-1, 1)