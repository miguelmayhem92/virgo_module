import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Class that applies selection of features.
    this class is compatible with scikitlearn pipeline

    Attributes
    ----------
    columns : list
        list of features to select

    Methods
    -------
    fit(additional="", X=DataFrame, y=None):
        fit transformation.
    transform(X=DataFrame, y=None):
        apply feature transformation
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X: pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        return X.select(self.columns)

class SmartDropFeatures(BaseEstimator, TransformerMixin):
    """
    Class that applies drop feature if feature exists.
    this class is compatible with scikitlearn pipeline

    Attributes
    ----------
    columns : list
        list of features to drop

    Methods
    -------
    fit(additional="", X=DataFrame, y=None):
        fit transformation.
    transform(X=DataFrame, y=None):
        apply feature transformation
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X: pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        drop_list = [x for x in self.columns if x in X.columns]
        return X.drop(drop_list)

class DuplicatorTransformer(BaseEstimator, TransformerMixin):
    """
    duplicates a feature
    
    Attributes
    ----------
    q : int
        number of bins or splits
    feature: str
        feature name to apply transformation
    target: str
        target name to apply filtering

    Methods
    -------
    fit(additional="", X=DataFrame, y=None):
        fit transformation.
    transform(X=DataFrame, y=None):
        apply feature transformation
    """
    def __init__(self, features, suffix="_copy"):
        self.feature = features
        self.suffix = suffix

    def fit(self, X: pl.DataFrame, y: pl.DataFrame=None):
        self.is_fitted_ = True
        return self

    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        for feature in self.features:
            X = X.with_columns(
                pl.col(feature).alias(f"{feature}{self.suffix}")
            )
        return X

class PolarsDropCorrelatedFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.8, method="pearson"):
        self.threshold = threshold
        self.method = method

    def fit(self, X:pl.DataFrame, y=None):

        if self.method not in {"pearson", "spearman", "kendall"}:
            raise ValueError(
                "method must be pearson, spearman, or kendall"
            )

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        numeric_columns = [
            name for name, dtype in zip(X.columns, X.dtypes)
            if dtype.is_numeric()
        ]

        if not numeric_columns:
            drop_mask = np.array([], dtype=bool)
        else:
            numeric_df = X.select(numeric_columns)

            if self.method == "pearson":
                # Polars’ native correlation matrix.
                corr = numeric_df.corr().to_numpy()

            elif self.method == "spearman":
                # Spearman correlation is Pearson correlation on ranked data.
                ranked_df = numeric_df.select(
                    pl.all().rank(method="average")
                )
                corr = ranked_df.corr().to_numpy()

            else:  # Kendall
                # Polars does not provide a native Kendall matrix.
                # SciPy’s broadcasting computes all column pairs at once.
                from scipy.stats import kendalltau

                values = numeric_df.to_numpy()
                corr = kendalltau(
                    values[:, :, None],
                    values[:, None, :],
                    axis=0,
                    nan_policy="omit",
                ).statistic

            corr = np.asarray(corr, dtype=float)
            upper_triangle = np.triu(
                np.ones(corr.shape, dtype=bool),
                k=1,
            )
            drop_mask = np.any(
                upper_triangle
                & np.isfinite(corr)
                & (np.abs(corr) > self.threshold),
                axis=0,
            )

        self.features_to_drop_ = (
            np.asarray(numeric_columns, dtype=object)[drop_mask].tolist()
        )
        self.features_to_drop = self.features_to_drop_
        self.is_fitted_ = True
        return self

    def transform(self, X:pl.DataFrame):
        return X.drop(self.features_to_drop_, strict=False)

    def get_feature_names_out(self, input_features=None):
        feature_names = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(input_features, dtype=object)
        )
        return feature_names[
            ~np.isin(feature_names, self.features_to_drop_)
        ]
