import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns; sns.set()

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from statsmodels.graphics.tsaplots import plot_acf,plot_pacf

class Visualization: 

    @staticmethod
    def signal_plotter(df: pl.DataFrame, feature_name: str):

        """
        display analysis plot of a feature with high and low signals

        Parameters
        ----------
        df (pl.DataFrame): the DataFrame containing the data
        feature_name (str): feature name

        Returns
        -------
        None
        """

        df = df.to_pandas()

        fig, axs = plt.subplots(1, 3,figsize=(17,5))

        # axs[0].plot(df[f'upper_{feature_name}'],color = 'grey', linestyle='--')
        # axs[0].plot(df[f'lower_{feature_name}'],color = 'grey', linestyle='--')
        axs[0].plot(df[f'{feature_name}'])

        plot_acf(df[feature_name].dropna(),lags=25,ax = axs[1])
        axs[1].set_title(f'acf {feature_name}')

        plot_pacf(df[feature_name].dropna(),lags=25,ax = axs[2])
        axs[2].set_title(f'pacf {feature_name}')

        fig.show()

    @staticmethod
    def plot_price_signal(df, feature, feature_2 = '', opacity = 0.3):

        """
        Display botton and roof signals over the closing prices

        Parameters
        ----------
        feature (str): name of the main feature to plot
        feature_2 (str): name of the alternative feature to plot
        opacity (float): opacity degree of the signals points

        Returns
        -------
        None
        """

        signal_up_list = [f'signal_up_{feature}', f'signal_up_{feature_2}']
        signal_low_list = [f'signal_low_{feature}', f'signal_low_{feature_2}']
        norm_list = [f'norm_{feature}', f'z_{feature}', feature]

        fig = make_subplots(rows=2, cols=1,vertical_spacing = 0.1, shared_xaxes=True, subplot_titles = [f'norm signal - {feature}',f'signal over price'] )

        for norm_feat in norm_list:
            if norm_feat in df.columns:
                fig.add_trace(go.Scatter(x=df['Date'], y=df[norm_feat],legendgroup="up", mode='lines',name = norm_feat, marker_color = 'blue'),col = 1, row = 1)
                break


        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], mode='lines',name = 'history', marker_color = 'grey'),col = 1, row = 2)

        for norm_feat in norm_list:
            if norm_feat in df.columns:
                fig.add_trace(go.Scatter(x=df['Date'], y=np.where(df[norm_feat] > 0, df['Close'], np.nan),legendgroup="up", mode='markers',name = 'up', marker_color = 'green',opacity = opacity),col = 1, row = 2)
                fig.add_trace(go.Scatter(x=df['Date'], y=np.where(df[norm_feat] <= 0, df['Close'], np.nan),legendgroup="low", mode='markers',name = 'low', marker_color = 'red',opacity = opacity),col = 1, row = 2)

        for signal_up in signal_up_list:
            if signal_up in df.columns:
                fig.add_trace(go.Scatter(x=df['Date'], y=np.where(df[signal_up] == 1, df['Close'], np.nan),legendgroup="high up", mode='markers',name = 'high up', marker_color = 'green'),col = 1, row = 2)

        for signal_low in signal_low_list:
            if signal_low in df.columns:
                fig.add_trace(go.Scatter(x=df['Date'], y=np.where(df[signal_low] == 1, df['Close'], np.nan),legendgroup="high low", mode='markers',name = 'high low', marker_color = 'red'),col = 1, row = 2)

        fig.update_layout(height=900, width=1200)
        fig.show()
    