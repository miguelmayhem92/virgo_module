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
        return self

    def transform(self, X: pl.DataFrame, y: pl.DataFrame=None):
        for feature in self.features:
            X = X.with_columns(
                pl.col(feature).alias(f"{feature}{self.suffix}")
            )
        return X