import gc

import numpy as np
import polars as pl
import statsmodels.api as sm
from matplotlib import pyplot as plt
from patsy import dmatrix
from sklearn.base import BaseEstimator, TransformerMixin


class SplineMarketReturnJumpWaves(BaseEstimator, TransformerMixin):
     """
     Class that gets a feature returns and performs countings so that a spline regression model can be fitted
 
     Attributes
     ----------
     return_feature_names : list
         list of the name of the features to apply spline regresion
     target_variables : list
         list of target features
     feature_label : str
         prefix for the new features.
     sample_perc : float
         sample size of the traninig data taking into consideration time
 
     Methods
     -------
     fit(additional="", X=DataFrame, y=DataFrame):
         fit transformation.
     transform(X=DataFrame, y=None):
         apply feature transformation
     """
 
     def _init_(self, return_feature_names:list, target_variables:list, feature_label:str,
                  sample_perc:float=0.5,parts = 6, e_floor:float=-0.001,e_top:float=0.0001, d:int=3):
         self.sample_perc = sample_perc
         self.return_feature_names=return_feature_names
         self.target_variables = target_variables
         self.glms = dict()
         self.feature_label = feature_label
         self.parts = parts
         self.e_floor = e_floor
         self.e_top = e_top
         self.d = d
 
     def fit(self, X:pl.DataFrame, y:pl.DataFrame, plot:bool=False):
         #complete dataset with y
         X_set=X.clone()
         X_set = X_set.with_columns(
             [y.get_column(col).alias(col) for col in self.target_variables]
         )
         #sampling
         if plot:
             fig, ax = plt.subplots(len(self.return_feature_names),1)
         for i,return_feature_name in enumerate(self.return_feature_names):
             X_aggregated = (
                 X_set
                 .group_by("Date")
                 .agg(
                     pl.col("target_up").sum().alias("count_target_up"),
                     pl.col("target_down").sum().alias("count_target_down"),
                     pl.col(return_feature_name).max().alias("return_feature"),
                 )
                 .sort("Date")
                 .drop_nulls()
             )
             del X
             gc.collect()
             nlines = X_aggregated.shape[0]
             threshold = int(round((1-nlines*self.sample_perc),0))
             train_ = X_aggregated.slice(0, threshold)
             self.glms[return_feature_name] = dict()
             for target in self.target_variables:
                 train_clean = train_.drop_nulls()
                 X = (
                     train_clean
                     .select(pl.col("return_feature").round(4))
                     .to_numpy()
                     .reshape(-1, 1)
                 )
 
                 y = np.log(
                     train_clean.get_column(f"count_{target}")
                     .to_numpy() + 1
                 )
                 knot_str = self._get_knot(X)
                 transformed_x = dmatrix(f"bs(train, knots=({knot_str}), degree=3, include_intercept=False)", {"train": X}, return_type='dataframe')
                 model = sm.GLM(y, transformed_x).fit()
                 self.glms[return_feature_name][target] = {
                     "model":model,
                 }
                 if plot:
                     x_transfomed = dmatrix(f"bs(valid, knots=({knot_str}), degree={self.d}, include_intercept=False)", {"valid":X}, return_type='dataframe')
                     pred = model.predict(x_transfomed)
                     ax[i].scatter(X, np.exp(y),s=2,alpha=0.2)
                     ax[i].scatter(X, np.exp(pred), alpha=0.2, s=1)
             #self.X_aggregated = X_aggregated
         return self
 
     def transform(self, X:pl.DataFrame, y:pl.DataFrame=None, plot:bool =False):
         if plot:
             fig, ax = plt.subplots(len(self.return_feature_names),1)
         for i, return_feature_name in enumerate(self.return_feature_names):
             for target in self.target_variables:
                 model = self.glms[return_feature_name][target].get("model")
                 vect = X.select(return_feature_name).to_numpy()
                 knot_str = self._get_knot(vect)
                 X_transformed = dmatrix(f"bs(valid, knots=({knot_str}), degree={self.d}, include_intercept=False)",
                                         {"valid":vect.fillna(0)},
                                         return_type='dataframe')
                 column_name = f"{self.feature_label}{return_feature_name}{target}"
                 predictions = model.predict(X_transformed).ravel()
 
                 X = X.with_columns(
                     pl.Series(name=column_name, values=predictions)
                 )
                 if plot:
                     pred = model.predict(X_transformed)
                     ax[i].scatter(X.to_numpy(), np.exp(pred), alpha=0.2, s=1)
         return X
 
     def _get_knot(self, input:np.array):
         min_, max_ = np.min(input)-self.e_floor, np.max(input)+self.e_top
         r = (max_ - min_)/self.parts
         knot_tuple = [str(i*r+min_) for i,_ in enumerate(range(self.parts),start=0)]
         knot_str = ",".join(knot_tuple)
         knot_str = f"({knot_str})"
         return knot_str