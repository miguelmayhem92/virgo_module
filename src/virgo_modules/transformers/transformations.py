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
    def __init__(self, feature, overwrite_var=False):
        self.feature = feature
        self.overwrite_var = overwrite_var

        self.new_feature_name = self.feature if overwrite_var else f"log_{self.feature}"
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X["sign"] = np.sign(X[self.feature])
        X[self.new_feature_name] = np.log(np.abs(X[self.feature]))
        X[self.new_feature_name] = np.nan_to_num(np.log(X[self.feature]), neginf=0)
        X[self.new_feature_name] = X[self.new_feature_name] * X["sign"]
        X = X.drop(columns=["sign"])
        return X

class SmartDiscretizer(BaseEstimator, TransformerMixin):
    """
    Class that applies discretizer based on true values distribution during fit and then onehot encoding of the same variable
    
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
    def __init__(self, q, feature, target):
        self.q = q
        self.feature = feature
        self.target = target

    def fit(self, X, y=None):
        ycols = y.columns
        X_y = pd.concat([X,y], axis=1)
        self.inner_pipe = Pipeline([
            ("dicrete",EqualFrequencyDiscretiser(q=self.q, variables=self.feature,return_object=True)),
            ("onehot", OneHotEncoder(variables=self.feature,ignore_format=True))
        ])
        self.inner_pipe.fit(X_y[X_y[self.target]==1].drop(columns=ycols))
        return self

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

    def __init__(self, feature_list1, feature_list2):
        self.feature_list1 = feature_list1
        self.feature_list2 = feature_list2

    def fit(self, X, y=None):
        return self
    
    def simple_div_interaction(self, data, feature1, feature2, feature_name):
        data[feature_name] = data[feature1]*data[feature2]
        data[feature_name] = data[feature_name].replace([np.inf, -np.inf], 0)
        data[feature_name] = data[feature_name].fillna(0)
        return data

    def transform(self, X, y=None):
        for f1 in self.feature_list1:
            for f2 in self.feature_list2:
                fn = 'iterm_'+f1.replace("norm_","")+"_"+f2.replace("norm_","")
                X = self.simple_div_interaction(X, f1, f2, fn)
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

    def __init__(self, feature_list1, feature_list2):
        self.feature_list1 = feature_list1
        self.feature_list2 = feature_list2

    def fit(self, X, y=None):
        return self
    
    def simple_div_interaction(self, data, feature1, feature2, feature_name):
        data[feature_name] = data[feature1]*data[feature2]
        data[feature_name] = data[feature_name].replace([np.inf, -np.inf], 0)
        data[feature_name] = data[feature_name].fillna(0)
        return data

    def transform(self, X, y=None):
        for f1 in self.feature_list1:
            for f2 in self.feature_list2:
                fn = 'iterm_'+f1.replace("norm_","")+"_"+f2.replace("norm_","")
                X = self.simple_div_interaction(X, f1, f2, fn)
        return X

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

    def __init__(self, features, prefix = ''):
        self.features = features
        self.prefix = prefix

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        for feature in self.features:
            X[f'{self.prefix}{feature}'] = np.arcsinh(X[feature])
        return X
