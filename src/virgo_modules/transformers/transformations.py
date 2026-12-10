import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin


class SmartLogScaling(BaseEstimator, TransformerMixin):
    """
    Class that applies log scaling and error with negatives or zeros
    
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
    def __init__(self, feature:str, overwrite_var=False):
        self.feature = feature
        self.overwrite_var = overwrite_var

        self.new_feature_name = self.feature if overwrite_var else f"log_{self.feature}"
    def fit(self, X, y=None):
        return self
    
    def transform(self, X:pl.DataFrame, y=None):
        X = (
            X
            .with_columns(
                sign = pl.col(self.feature).sign()
            )
        )
        X = (
            X
            .with_columns(
                pl.col(self.feature).abs().log().alas(self.new_feature_name)
            )
        )
        X = X.with_columns(
            pl.when(pl.col(self.new_feature_name).is_infinite())
            .then(0)
            .otherwise(pl.col(self.new_feature_name))
            .alias(self.new_feature_name)
        )
        X = X.with_columns(
            pl.col(self.new_feature_name) * pl.col("sign")
        )
        X = X.drop("sign")
        return X


class InteractionFeatures(BaseEstimator, TransformerMixin):
    """
    Class that applies feature interaction.
    this class is compatible with scikitlearn pipeline

    Attributes
    ----------
    feature_list1 : list
        list of features to combine
    feature_list2 : list
        list of features to combine

    Methods
    -------
    fit(additional="", X=DataFrame, y=None):
        fit transformation.
    transform(X=DataFrame, y=None):
        apply feature transformation
    """

    def __init__(self, feature_list1:list[str], feature_list2:list[str]):
        self.feature_list1 = feature_list1
        self.feature_list2 = feature_list2

    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        for f1 in self.feature_list1:
            for f2 in self.feature_list2:
                fn = f"interact_{f1}_{f2}"
                X = self.simple_div_interaction(X, f1, f2, fn)
        return X

    def _simple_div_interaction(self, data, feature1, feature2, feature_name):
            data = (
                data
                .with_columns(
                    (pl.col(feature1)*pl.col(feature2)).alias(feature_name)
                )
            )
            data = (
                pl.when(pl.col(feature_name).is_infinite())
                .then(0)
                .otherwise(pl.col(feature_name))
                .alias(feature_name)
            )
            data = data.with_columns(
                pl.col(feature_name).fill_null(0)
            )
            return data


class InverseHyperbolicSine(BaseEstimator, TransformerMixin):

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

    def __init__(self, features:list[str], prefix = ''):
        self.features = features
        self.prefix = prefix

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        for feature in self.features:
            X = X.with_columns(
                pl.col(feature).arcsinh().alias(f"{self.prefix}{feature}")
            )
        return X
