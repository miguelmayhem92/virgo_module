import gc

import polars as pl
import numpy as np

from sklearn.linear_model import HuberRegressor
from scipy import stats

from matplotlib import cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt


class MarketAnalysis:
    """
    Class that perform market analysis using robust linear regression

    Attributes
    ----------
    data : pd.DataFrame
        input data
    market_features : list
        list of market feature (log returns) to apply analysis
    return_cols: str
        main log return feature
    col_map: dict
        dictionary containing rename of market features

    Methods
    -------
    compute_beta(data=pd.DataFrame, feature_x=str, feature_y=str):
        compute betas given x and y using robust linear regression
    get_correlation(data=pd.DataFrame, feature_x=str, feature_y=str):
        compute correlation given x and y
    produce_beta_report(data=pd.DataFrame):
        produce beta report
    compute_general_report(sample_size=int, offset=int, index=str, subsample_ts=int, show_plot=bool):
        compute full report, global and latest window
    """

    def __init__(self, data: pl.DataFrame, market_features: list, return_col: str, col_map: dict = None):
        self.data = data.drop_null()
        self.market_features = market_features
        self.return_cols = return_col
        self.col_map=col_map
        
    def compute_beta(self, data: pl.DataFrame, feature_x: str, feature_y: str):
        """
        compute betas given x and y using robust linear regression

        Parameters
        ----------
        data (pl.DataFrame): input data containing analysis features
        feature_x (str): name of the feature x
        feature_y (str): name of the feature y

        Returns
        -------
        (beta(str), alpha(str))
        """
        x = data.select(feature_x).to_numpy().reshape(-1,1)
        y = data.select(feature_y).to_numpy().reshape(-1,1)
        huber_regr = HuberRegressor(fit_intercept = True)
        huber_regr.fit(x, y)
        beta, alpha = huber_regr.coef_[0], huber_regr.intercept_
        return beta, alpha

    def get_correlation(self, data: pl.DataFrame, feature_x: str, feature_y: str):
        """
        compute correlation given x and y

        Parameters
        ----------
        data (pl.DataFrame): input data containing analysis features
        feature_x (str): name of the feature x
        feature_y (str): name of the feature y

        Returns
        -------
        r (float)
        """
        x = data.select(feature_x).to_numpy()
        y = data.select(feature_y).to_numpy()
        r = stats.mstats.pearsonr(x, y)[0]
        return r

    def produce_beta_report(self, data:pl.DataFrame):
        """
        produce beta report

        Parameters
        ----------
        data (pl.DataFrame): input data containing analysis features

        Returns
        -------
        report (pd.DataFrame)
        """
        result = {
            "market_index": list(),
            "beta": list(),
            "alpha": list(),
            "r": list()
        }
        for index in self.market_features:
            beta, alpha = self.compute_beta( data, self.return_cols, index)
            r = self.get_correlation( data, self.return_cols, index)
            result["market_index"].append(index)
            result["beta"].append(beta)
            result["alpha"].append(alpha)
            result["r"].append(r)
        pl_result = pl.DataFrame(result)
        pl_result = pl_result.sort("r", descending=True)
        if self.col_map:
            pl_result = pl_result.with_columns(
                pl.col("market_index")
                .replace_strict(self.col_map, default=None)
                .alias("map_market_index")
            )
        return pl_result
        
    def compute_general_report(self, sample_size, offset, index=False, subsample_ts=False, show_plot=True):
        """
        compute full report, global and latest window

        Parameters
        ----------
        sample_size (int): sample size for every beta computation
        offset (int): offset or overlap between samples
        index (str): if provided, bet fit index is taken
        subsample_ts (int): subsample for iterative beta calculation
        show_plot (bool): whether to show plot

        Returns
        -------
        (report (pl.DataFrame), latest_report (pl.DataFrame), figure (mtpl.plt))
        """
        general_report = self.produce_beta_report(self.data)
        current_report = self.produce_beta_report(self.data.slice(sample_size, self.data.height - sample_size))
        if not index:
            index = general_report.head(1).select("market_index").item(0, "market_index")
        b = general_report.filter(pl.col("market_index") == index).select("beta").to_numpy()
        a = general_report.filter(pl.col("market_index") == index).select("alpha").to_numpy()

        figure, ax = plt.subplot_mosaic(
            [["scatter_total", "scatter_sample",'ts','ts']],
            layout="constrained",
            figsize=(18, 5)
        )
        x = self.data.select(self.return_cols).to_numpy()
        y = self.data.select(index).to_numpy()
        ax['scatter_total'].scatter(x, y)
        ax['scatter_total'].plot(x, b*x+a, color='red')

        if subsample_ts:
            merger_df = self.data.slice(-subsample_ts, self.data.height).clone()
        else:
            merger_df = self.data.clone()
        ax['ts'].plot(merger_df.select("Date").to_numpy(), merger_df.select("Close").to_numpy(), color = 'grey', alpha = 0.3)
        b_array = list()
        for i in range(0,len(merger_df)-sample_size,offset):
            merger_ = merger_df.sort('Date', descending=True).slice(i, i+sample_size)
            b, a = self.compute_beta(merger_, self.return_cols, index)
            x = merger_.select(self.return_cols).to_numpy()
            y = merger_.select(index).to_numpy()
            normalize_ = mcolors.Normalize(vmin=-2.0, vmax=2.0)
            colormap_ = cm.jet
            ax['scatter_sample'].plot(x, y,'o', color = 'blue', alpha = 0.1)
            ax['scatter_sample'].plot(x, b*x+a, color=colormap_(normalize_(b)))
            ax['scatter_sample'].set_xlim(-0.08, 0.08)
            ax['scatter_sample'].set_ylim(-0.08, 0.08)
            _ = ax['ts'].scatter(merger_.select("Date").to_numpy(), merger_.select("Close").to_numpy(), color=colormap_(normalize_(b)), s = 10)
            b_array.append(b)
        normalize_ = mcolors.Normalize(vmin=np.min(b_array), vmax=np.max(b_array))
        colormap_ = cm.jet
        x_global = self.data.select(self.return_cols).to_numpy()
        scalarmappaple = cm.ScalarMappable(norm=normalize_, cmap=colormap_)
        scalarmappaple.set_array(x_global)
        if self.col_map:
            map_index = self.col_map.get(index)
            title = f'market analysis of {map_index}'
        else:
            title = 'market analysis'
        plt.title(title)
        plt.colorbar(scalarmappaple)
        del merger_df
        gc.collect()
        if show_plot:
            plt.show()
        else:
            plt.close() 
        return general_report, current_report, figure