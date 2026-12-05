import random
import math

import numpy as np
import polars as pl



class ExpandingMultipleTimeSeriesKFold:
     """
     class that creates a custom cv schema that is compatible with sklearn cv arguments.
 
     Attributes
     ----------
     df : pd.DataFrame
         dataset
     number_window : int
         number of train splits
     window_size : int
         window size data
     overlap_size : int
         overlap size
 
     Methods
     -------
     split(X=pd.DataFrame, y=pd.DataFrame, groups=boolean):
         custom split procedure
     get_n_splits(X=pd.DataFrame, y=pd.DataFrame, groups=boolean):
         get number of splits
     """
 
     def __init__(self,
                  df:pl.DataFrame,
                  window_size:int = 100,
                  number_window:int=3,
                  overlap_size:float = 0,
                  sample_parts:dict|None = None,
                  embargo:float = 0,
                  date_column_name="Date",
                  index_column_name="i",
 
         ):
         """
         Initialize object
 
         Parameters
         ----------
         df (pd.DataFrame): dataset
         number_window (int): number of train splits
         window_size (int): window size data
         overlap_size (int): overlap size
         sample_individuals (tuple(float, str)): sample partition units to remove from the train set, tuple()
         embargo int: drop tail on training data
 
         Returns
         -------
         None
         """
         self.df = df
         self.number_window = number_window
         self.window_size = window_size
         self.overlap_size = overlap_size
         self.sample_parts = sample_parts
         self.embargo = embargo
         self.date_column_name = date_column_name
         self.index_column_name = index_column_name
 
     def split(self, X:pl.DataFrame, y:pl.DataFrame, groups=None)->[np.array,np.array]:
         """
         custom split procedure
 
         Parameters
         ----------
         X (pd.DataFrame): input data (required for sklearn classes)
         y (pd.DataFrame): target data (required for sklearn classes)
         groups (boolean): to apply groups (required for sklearn classes)
 
         Returns
         -------
         None
         """
         if self.date_column_name not in self.df.columns or self.index_column_name not in self.df.columns:
             raise Exception('no date and/or index in the index dataframe')
 
         if self.overlap_size > self.window_size:
             raise Exception('overlap can not be higher than the window size')
 
         unique_dates = pl.Series(self.df.select(self.date_column_name).unique().sort(self.date_column_name)).to_list()
 
         total_test_size = self.window_size * self.number_window
         total_test_size = total_test_size - (self.number_window - 1)*self.overlap_size
 
         if total_test_size > len(unique_dates):
             raise Exception('test size is higher than the data length')
 
         cut = total_test_size
 
         if self.sample_parts:
             to_keep, to_drop = self._get_parts()
             part_col = self.sample_parts.get("partition", "asset")
             iterate_part = self.sample_parts.get("iterate", False)
 
         for fold in range(self.number_window):
 
             topcut = cut-self.window_size
             train_dates = unique_dates[:-(cut+self.embargo)]
             test_dates = unique_dates[-cut:-topcut]
 
             if topcut == 0:
                 test_dates = unique_dates[-cut:]
 
             max_train_date = max(train_dates)
             min_test_date, max_test_date = min(test_dates), max(test_dates)
 
             cut = cut - (self.window_size - self.overlap_size)
 
             if self.sample_parts:
                 if iterate_part:
                     to_keep, to_drop = self._get_parts()
                 train_index = (
                     self.df
                     .filter(
                         (pl.col(self.date_column_name)  <= max_train_date)
                         &
                         pl.col(part_col).is_in(to_keep)
                     )
                     .select(self.index_column_name)
                 )
                 test_index = (
                     self.df
                     .filter(
                         pl.col(self.date_column_name).is_between(min_test_date, max_test_date, closed="both")
                         &
                         pl.col(part_col).is_in(to_drop)
                     )
                     .select(self.index_column_name)
                 )
             else:
                 train_index = (
                     self.df
                     .filter(
                         (pl.col(self.date_column_name)  <= max_train_date)
                     )
                     .select(self.index_column_name)
                 )
                 test_index = (
                     self.df
                     .filter(
                         pl.col(self.date_column_name).is_between(min_test_date, max_test_date, closed="both")
                     )
                     .select(self.index_column_name)
                 )
             train_index = pl.Series(train_index).to_numpy()
             test_index = pl.Series(test_index).to_numpy()
             yield train_index, test_index
 
     def get_n_splits(self, X, y, groups=None):
         """
         get number of splits
 
         Parameters
         ----------
         X (pd.DataFrame): input data (required for sklearn classes)
         y (pd.DataFrame): target data (required for sklearn classes)
         groups (boolean): to apply groups (required for sklearn classes)
 
         Returns
         -------
         number_window (int): number of splits
         """
         return self.number_window
 
     def _get_parts(self):
         sample_part = self.sample_parts.get("sample_keep", 1.0)
         part_col = self.sample_parts.get("partition", "asset")
         overlap = self.sample_parts.get("overlap", 0)
         unique_parts = pl.Series(self.df.select(part_col).unique()).to_list()
         random.shuffle(unique_parts)
         n_select = math.ceil(len(unique_parts)*sample_part)
         n_overlap = math.ceil(len(unique_parts)*overlap)
         to_keep = unique_parts[0:n_select]
         to_drop = unique_parts[(n_select - n_overlap):]
         return to_keep, to_drop