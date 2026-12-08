import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin

DATE_TRANSFORMATIONS = {
     "month": lambda column: column.dt.month(),
     "day_of_month": lambda column: column.dt.day(),
     # Feature-engine/pandas: Monday=0, Sunday=6
     "day_of_week": lambda column: column.dt.weekday() - 1,
     "hour": lambda column: column.dt.hour(),
 }

class PolarsDatetimeFeatures(BaseEstimator, TransformerMixin):
     def _init_(
             self,
             datetime_column,
             transformations,
             drop_original=False,
     ):
         self.datetime_column = datetime_column
         self.transformations = transformations
         self.drop_original = drop_original
 
     def fit(self, X:pl.DataFrame, y=None):
         return self
 
     def transform(self, X):
         expressions = []
         datetime_column = pl.col(self.datetime_column)
         for transformation in self.transformations:
             if transformation not in DATE_TRANSFORMATIONS:
                 raise ValueError(
                     f"Unsupported transformation: {transformation}"
                 )
             output_name = (
                 f"{self.datetime_column}_{transformation}"
             )
             expressions.append(
                 DATE_TRANSFORMATIONS[transformation](datetime_column)
                 .alias(output_name)
             )
         X = X.with_columns(expressions)
         if self.drop_original:
             X = X.drop(self.datetime_column)
         return X