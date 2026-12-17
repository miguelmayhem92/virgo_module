import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

from .utils import sharpe_ratio

warnings.filterwarnings('ignore')


class SignalAnalyserObject:
    """
    Class that produces back-tests analysis for a given feature

    Attributes
    ----------
    symbol_name : str
        stock or asset to assess
    feature_name : str
    test_size: int
        testing data size
    show_plot: boolean
    save_path: str
        if available, save result locally
    save_aws: str
        if available, save result locally
    aws_credentials: dict
    signal_position: int
        if available, signal position to open a position
    df: pd.DataFrame
        transformed data of the selected feature to perform back-test
    median_return: float
        median return after end low signals

    Methods
    -------
    signal_analyser(days_list=list):
        given a signal position for either botton or roof signal, calculate the espected return and distributions for a time scope in the days list (time horizons)
    create_backtest_signal(days_strategy=int, high_exit=float, low_exit=float, open_in_list=list):
        create a back-test analysis using the test data using some opening anc closing postion criterias
    """

    def __init__(
            self, data:pl.DataFrame, feature_name:str, test_size:int,
            signal_position:int|bool = False, correct_signals:int|bool = False, show_plot:bool = True,
            save_path:str|bool = False, return_fig:bool = False
    ):
        """
        Initialize object

        Parameters
        ----------
        data (pd.DataFrame): data
        ticket_name (str): name of the asset
        feature_name (str): name of the features
        test_size (int): size of the test data
        signal_position (int): signal position to open the position, False by default
        correct_signals (int): clean abnormal signals using interpolation
        show_plot (boolean): if true show plot for every method
        save_path (str): if true, save results in file e.g r'C:/path/to/the/file/'
        aws_credentials (dict): credentials for aws
        return_fig (boolean): if true, methods will return objects

        Returns
        -------
        None
        """
        self.feature_name=feature_name
        self.test_size=test_size
        self.show_plot = show_plot
        self.save_path = save_path
        self.return_fig = return_fig
        self.signal_position = signal_position
        self.median_return = None
        ## preprocessing
        up_signal, low_signal= f'signal_up_{feature_name}', f'signal_low_{feature_name}'
        features_base = ['Date', up_signal, low_signal, 'Close','Open','High','Low']

        df = (
            data
            .select(features_base)
            .sort('Date')
            .with_columns(
                pl.when(pl.col(up_signal) == 1)
                .then(pl.lit('up'))
                .when(pl.col(low_signal) == 1)
                .then(pl.lit('down'))
                .otherwise(pl.lit('no signal'))
                .alias('signal_type')
            )
        )


        if correct_signals:
            for correct_i in range(1,correct_signals+1):
                df = self.correct_signals(df,correct_i = correct_i)
            df[up_signal] = np.where(df['signal_type'] == 'up', 1,0)
            df[low_signal] = np.where(df['signal_type'] == 'down', 1,0)

        ## indexing chains
        df = df.with_columns([
            pl.col('signal_type').shift(1).alias('lag_signal_type'),
            pl.col('Date').shift(1).alias('lag_Date'),
        ])
        df = df.with_columns(
            ((pl.col('Date').cast(pl.Date) - pl.col('lag_Date').cast(pl.Date)).dt.
             total_days() - 1).alias('span')
        )
        df = df.with_columns(
            pl.when((pl.col('span') > 3) & (pl.col('lag_signal_type') == pl.col(
                'signal_type')))
            .then(1)
            .otherwise(0)
            .alias('break')
        )
        df = df.with_columns(
            pl.when(pl.col('lag_signal_type') != pl.col('signal_type'))
            .then(1)
            .otherwise(pl.col('break'))
            .alias('break')
        )
        df = df.with_row_index('_orig_idx')
        df = df.sort('Date')
        df = df.with_columns(
            pl.col('break').cum_count().over('break').alias('chain_id')
        )
        df = df.sort('_orig_idx').drop('_orig_idx')
        df = df.with_columns(
            pl.when(pl.col('break') == 1)
            .then(pl.col('chain_id'))
            .otherwise(None)
            .alias('chain_id')
        )
        df = df.with_columns(
            pl.col('chain_id').forward_fill()
        )
        df = df.with_columns(
            pl.col('chain_id').cum_count().over('chain_id').alias('internal_rn')
        )
        df = df.sort('Date', descending=True)
        df = df.with_columns(
            pl.col('chain_id').cum_count().over('chain_id').alias('inv_internal_rn')
        )
        df = df.sort('_orig_idx').drop('_orig_idx')
        df = df.with_columns([
            pl.when(pl.col('internal_rn') == 1).then(True).otherwise(False).alias(
                'first_in_chain'),
            pl.when(pl.col('inv_internal_rn') == 1).then(True).otherwise(False).
            alias('last_in_chain'),
        ])
        df = df.with_columns(
            ((pl.col('Date').cast(pl.Date) - pl.col('lag_Date').cast(pl.Date)).dt.
             total_days() - 1).alias('span')
        )
        self.df = df.drop(['span','break','lag_signal_type','lag_Date']).clone()

    @staticmethod
    def correct_signals(df:pl.DataFrame, correct_i:int=1):
        ### signal cleaning
        for i in range(1+correct_i, df.shape[0]-1):
            start_i, end_i = i-(correct_i+1), i+1
            dfw = df.slice(start_i, end_i - start_i)
            before_type = dfw.item(0, dfw.columns.index('signal_type'))
            after_type = dfw.item(-1, dfw.columns.index('signal_type'))
            window_types = dfw.slice(1,-1).select("signal_type").unique().to_series().to_list()
            n_window_type = len(window_types)
            if n_window_type == 1:  # noqa: SIM102
                if (before_type == after_type) and (window_types[0] != after_type):
                    df = df.with_row_index('_idx').with_columns(
                        pl.when((pl.col('_idx') >= start_i + 1) & (pl.col('_idx') < end_i - 1))
                        .then(pl.lit(before_type))
                        .otherwise(pl.col('signal_type'))
                        .alias('signal_type')
                    ).drop('_idx')
        return df.clone()

    def signal_analyser(self, days_list:list[str]):
        """
        Initialize object

        Parameters
        ----------
        days_list (list): list of integers to calculate expected returns

        Returns
        -------
        if returns_fig is true, returns a matplotlib fig
        """
        signal_position = self.signal_position
        df = self.df.slice(0, -self.test_size).clone()
        returns_list = list()  # noqa: C408

        for days in days_list:
            feature_ = f'return_{days}d'
            df = df.with_columns(
                ((pl.col('Close').shift(-days) / pl.col('Close') - 1) * 100).alias(
                    feature_)
            )
            returns_list.append(feature_)

        df = df.with_columns([
            pl.when(pl.col('last_in_chain') == True)
            .then(pl.lit(True))
            .otherwise(None)
            .alias('open_long'),
            pl.when(pl.col('first_in_chain') == True)
            .then(pl.lit(True))
            .otherwise(None)
            .alias('open_short'),
        ])

        df = df.with_columns(
            pl.col('signal_type').replace({'up': 'go down', 'down': 'go up'}).alias(
                'signal_type')
        )

        # median return
        returns_list = [f'return_{days}d' for days in days_list]
        df_filtered = df.filter(pl.col('open_long') == True)
        df_melt = df_filtered.group_by('signal_type').agg(
            [pl.col(c).median().alias(c) for c in returns_list]
        )
        df_melt = df_melt.with_columns(
            pl.concat_list(returns_list).list.median().alias('median')
        )
        self.median_return = df_melt.filter(pl.col('signal_type') == 'go up')['median'][0]

        # plotting
        fig, axs = plt.subplots(1, 4, figsize = (20,5))
        palette ={"go down": "tomato", "go up": "lightblue"}

        df2 = df.filter(pl.col('signal_type').is_in(['go down', 'go up']))
        df2 = df2.with_columns([
            pl.col('Date').shift(1).alias('lag_Date'),
            pl.col('signal_type').shift(1).alias('lag_signal_type'),
        ])
        df2 = df2.filter(pl.col('lag_signal_type') != pl.col('signal_type'))
        df2 = df2.with_columns(
            ((pl.col('Date').cast(pl.Date) - pl.col('lag_Date').cast(pl.Date)).dt.
             total_days() - 1).alias('span')
        )
        sns.violinplot(data=df2.to_pandas(), y="span",ax = axs[0], color = 'lightblue', linewidth=0.7,inner="quart")
        sns.stripplot(data=df2.to_pandas(), y="span",ax = axs[0], jitter=True, zorder=1)
        axs[0].set_title('span between last signals')

        df_ = df.filter(pl.col('last_in_chain') == True)
        df_ = df_.with_columns(pl.lit('-').alias('part'))
        sns.violinplot(data=df_.to_pandas(), y="internal_rn", x='part', ax = axs[1], hue="signal_type", inner="quart",palette = palette,gap=0.1, split=True, linewidth=0.7)
        axs[1].set_title('signal duration distribution')

        if signal_position:
            for feature in returns_list:
                df = df.with_columns(
                    pl.col(feature).shift(-signal_position).alias(feature)
                )

        df_melt = df.filter(pl.col('open_long') == 1).melt(
                id_vars=['signal_type'],
                value_vars=returns_list,
                variable_name='time',
                value_name='value'
            )
        df_melt = df_melt.drop_nulls()
        sns.violinplot(data=df_melt.to_pandas(), x="time", y="value", hue="signal_type",ax = axs[2], split=True, gap=0.1, inner="quart",palette = palette, linewidth=0.8)
        axs[2].axhline(y=0, color='grey', linestyle='--')
        axs[2].set_title('E. returns - end of the signal')

        df_melt = df.filter(pl.col('open_short') == 1).melt(
                id_vars=['signal_type'],
                value_vars=returns_list,
                variable_name='time',
                value_name='value'
            )
        df_melt = df_melt.drop_nulls()
        sns.violinplot(data=df_melt.to_pandas(), x="time", y="value", hue="signal_type",ax = axs[3], split=True, gap=0.1, inner="quart",palette = palette, linewidth=0.8)
        axs[3].axhline(y=0, color='grey', linestyle='--')
        axs[3].set_title('E. returns - start of the signal')

        if self.show_plot:
            plt.show()

        if self.save_path:
            result_plot_name = f'signals_strategy_distribution_{self.feature_name}.png'
            fig.savefig(self.save_path+result_plot_name)

        if not self.show_plot:
            plt.close()

        del df

        if self.return_fig:
            return fig

    def create_backtest_signal(self,days_strategy:int, high_exit:float|bool = False, low_exit:float|bool = False, open_in_list:list[str]=["down"]):  # noqa: B006
        """
        Initialize object

        Parameters
        ----------
        days_strategy (int): position horizon
        high_exit (float): max threshold to close position
        low_exit (float): min threshold to close position, this parameter has to be positive
        open_in_list (list): list of strings ("down","up") to assess signals
        Returns
        -------
        if returns_fig is true, returns a matplotlib fig and list of dicts containing analysis
        """
        asset_1 = 'Close'
        up_signal, low_signal= f'signal_up_{self.feature_name}', f'signal_low_{self.feature_name}'
        signal_position = self.signal_position
        dft = self.df.slice(-self.test_size).clone()

        dft = dft.with_columns(
            (pl.col(asset_1) / pl.col(asset_1).shift(1)).log().alias('lrets_bench')
        )
        dft = dft.with_columns(
            pl.col('lrets_bench').cum_sum().alias('bench_prod')
        )
        dft = dft.with_columns(
            (pl.col('bench_prod').exp() - 1).alias('bench_prod_exp')
        )

        map_ = {'down':'END LOW TREND', 'up': 'BEGINNING HIGH TREND'}

        open_in_list_items = len(open_in_list)
        fig, axs = plt.subplots(1,open_in_list_items, figsize = (7*open_in_list_items,6))
        messages = list()  # noqa: C408
        for i, open_in in enumerate(open_in_list):
            axs_ = axs if open_in_list_items == 1 else axs[i]
            if open_in == 'down':
                dft = dft.with_columns(
                    pl.when((pl.col('last_in_chain') == True) & (pl.col('signal_type')
                                                                 == 'down'))
                    .then(pl.lit(True))
                    .otherwise(None)
                    .alias('open_long')
                )
            elif open_in == 'up':
                dft = dft.with_columns(
                    pl.when((pl.col('first_in_chain') == True) & (pl.col('signal_type')
                                                                  == 'up'))
                    .then(pl.lit(True))
                    .otherwise(None)
                    .alias('open_long')
                )

            if signal_position:
                dft = dft.sort('Date').with_columns(
                    pl.col('open_long').shift(signal_position).alias('open_long')
                )

            dft = self.chain_position(dft)
            dft = dft.with_columns(
                pl.when(pl.col('open_long_rn') < days_strategy)
                .then(1)
                .otherwise(0)
                .alias('flag')
            )

            if high_exit and low_exit:
                dft = dft.with_columns(
                    pl.when(pl.col('open_long') == True)
                    .then(pl.col('Open'))
                    .otherwise(None)
                    .alias('open_strat')
                )
                dft = dft.with_columns(
                    pl.col('open_strat').forward_fill()
                )
                dft = dft.with_columns(
                    pl.when(pl.col('flag') == 1)
                    .then(pl.col('open_strat'))
                    .otherwise(None)
                    .alias('open_strat')
                )
                dft = dft.with_columns([
                    ((pl.col('High') / pl.col('open_strat') - 1) * 100).alias(
                        'high_strat_ret'),
                    ((pl.col('Low') / pl.col('open_strat') - 1) * 100).alias(
                        'low_strat_ret'),
                ])
                dft = dft.with_columns(
                    pl.col('open_long_rn').max().over('open_long_id').alias(
                        'max_step_chain')
                )
                dft = dft.with_columns([
                    pl.when(
                        (pl.col('high_strat_ret') >= high_exit) |
                        (pl.col('open_long_rn') == days_strategy) |
                        (pl.col('max_step_chain') == pl.col('open_long_rn'))
                    ).then(1).otherwise(None).alias('high_exit'),

                    pl.when(pl.col('low_strat_ret') <= low_exit)
                    .then(-1)
                    .otherwise(None)
                    .alias('low_exit'),
                ])

                dft = dft.with_columns(
                    pl.max_horizontal(['high_exit', 'low_exit']).alias('exit_type')
                )
                dft = dft.with_columns(
                    pl.when(pl.col('exit_type') == 1).then(1)
                    .when(pl.col('exit_type') == -1).then(-1)
                    .otherwise(None)
                    .alias('exit_type')
                )
                dft = dft.with_columns(
                    pl.when(pl.col('exit_type').is_null()).then(None).otherwise(1).alias(
                        'exit')
                )
                dft = dft.with_row_index('_orig_idx')
                dft = dft.sort('Date')
                dft = dft.with_columns(
                    pl.col('open_long_id').cum_count().over(['open_long_id', 'exit']).alias(
                        'exit_order')
                )
                dft = dft.sort('_orig_idx').drop('_orig_idx')
                dft = dft.with_columns(
                    pl.when(pl.col('exit_order') == 1).then(True).otherwise(None).alias(
                        'exit')
                )
                dft = dft.drop('exit_order')

                ## if last signal is near
                max_id = dft['open_long_id'].max()
                dft = dft.with_columns(
                    pl.col('open_long_rn').max().over('open_long_id').alias(
                        'max_internal_rn')
                )
                dft = dft.with_columns(
                    pl.when(
                        (pl.col('open_long_id') == max_id) &
                        (pl.col('max_internal_rn') < days_strategy) &
                        (pl.col('max_internal_rn') == pl.col('open_long_rn'))
                    ).then(1).otherwise(pl.col('exit')).alias('exit')
                )
                dft = dft.with_columns(
                    pl.when(pl.col('exit') == 1)
                    .then(pl.col('open_long_rn'))
                    .otherwise(None)
                    .alias('exit_step')
                )
                dft = dft.with_columns(
                    pl.col('exit_step').max().over('open_long_id').alias('exit_step')
                )
                dft = dft.with_columns(
                    pl.when(pl.col('open_long_rn') <= pl.col('exit_step'))
                    .then(1)
                    .otherwise(0)
                    .alias('flag')
                )

            dft = dft.with_columns(
                ((pl.col(asset_1).shift(-1) / pl.col(asset_1)).log() * pl.col('flag')).
                alias('lrets_strat')
            )
            dft = dft.with_columns(
                pl.when(pl.col('lrets_strat').is_nan() | pl.col('lrets_strat').is_null()
                        )
                .then(-0.0)
                .otherwise(pl.col('lrets_strat'))
                .alias('lrets_strat')
            )
            dft = dft.with_columns(
                pl.col('lrets_strat').cum_sum().alias('lrets_prod')
            )
            dft = dft.with_columns(
                (pl.col('lrets_prod').exp() - 1).alias('strat_prod_exp')
            )

            bench_rets = round(dft['bench_prod_exp'][-1] * 100, 1)
            strat_rets = round(dft['strat_prod_exp'][-1] * 100, 1)

            bench_sr = round(sharpe_ratio(dft['bench_prod_exp'].drop_nulls()), 1)
            strat_sr = round(sharpe_ratio(dft['strat_prod_exp'].drop_nulls()), 1)

            message1 = f'{bench_rets}%'
            message2 = f'{strat_rets}%'

            messages_ = {
                'type strategy':map_[open_in],
                'benchmark return:':message1,
                'benchmark sharpe ratio:': bench_sr,
                'strategy return:':message2,
                'strategy sharpe ratio:': strat_sr,
            }
            messages.append(messages_)
            if self.show_plot:
                print('----------------------------')
                print(messages_)
                print('----------------------------')


            axs_.plot(dft['bench_prod_exp'].to_numpy(), label = 'benchmark', color = 'steelblue')
            axs_.scatter(
                range(len(dft)),np.where(dft[low_signal].to_numpy() == 1, dft['bench_prod_exp'].to_numpy(), np.nan),
                color='red',
                label='signal'
            )
            axs_.scatter(
                range(len(dft)),np.where(dft[up_signal].to_numpy() == 1, dft['bench_prod_exp'].to_numpy(), np.nan),
                color='green',
                label='signal'
            )
            axs_.plot(dft.select("strat_prod_exp").to_numpy(), label = 'strategy', color = 'darksalmon')
            axs_.set_xlabel("index")
            axs_.set_ylabel("cumulative return")
            axs_.set_title(f'{map_[open_in]} strategy and cumulative returns')
            axs_.legend()

        if self.show_plot:
            plt.plot()

        if self.save_path:
            result_json_name = f'signals_strategy_return_{self.feature_name}.json'
            result_plot_name = f'signals_strategy_return_{self.feature_name}.png'
            plt.savefig(self.save_path+result_plot_name)
            with open(self.save_path+result_json_name, "w") as outfile:
                json.dump(messages, outfile)

        if not self.show_plot:
            plt.close()

        del dft

        if self.return_fig:
            return fig, messages

    @staticmethod
    def chain_position(dft:pl.DataFrame):
        dft = dft.with_columns(
            pl.when(pl.col('open_long') == True)
            .then(pl.col('chain_id'))
            .otherwise(None)
            .alias('open_long_id')
        )
        dft = dft.with_columns(
            pl.col('open_long_id').forward_fill()
        )
        dft = dft.with_row_index('_orig_idx')
        dft = dft.sort('Date')
        dft = dft.with_columns(
            pl.col('open_long_id').cum_count().over('open_long_id').alias(
                'open_long_rn')
        )
        dft = dft.sort('_orig_idx').drop('_orig_idx')
        return dft

class IterateSignalAnalyse(SignalAnalyserObject):
    """
    object that is going to iterate backtest given a parameter space

    Attributes
    ----------
    test_data_size : int
    feature_name : str
    days_list: list
        list of integers that serve as time horizons
    arguments_to_test : dict
        paramter space
    method: str
        method to use
    object_stock: obj
        object containing data and methods
    plot: boolean
        show summary plot of median results
    best_result: float
        index of the best result, the index corresponds to the parameter space

    Methods
    -------
    execute(show_plot_iter=boolean):
        display plots for every iteration
    """
    def __init__(self, data:pl.DataFrame, test_data_size:int, feature_name:str, days_list:list[str], arguments_to_test:dict, method:str, object_stock:object, plot:bool = False):
        """
        Parameters
        ----------
        test_data_size (int): size of the test data
        feature_name (str): name of the feature
        days_list (list): list of integers that serve as time horizons
        arguments_to_test (dict): paramter space
        method (str): method to use
        object_stock (obj): object containing data and methods
        plot (boolean): show summary plot of median results

        Returns
        -------
        None
        """
        self.data = data
        self.test_data_size = test_data_size
        self.feature_name = feature_name
        self.days_list = days_list
        self.arguments_to_test = arguments_to_test
        self.method = method
        self.plot = plot
        self.object_stock = object_stock

    def execute(self,show_plot_iter = False):
        """
        Iterate backtest and compute median result for every iteration

        Parameters
        ----------
        show_plot_iter  (boolean): display plots for every iteration

        Returns
        -------
        None
        """
        results = list()  # noqa: C408
        for key in self.arguments_to_test.keys():  # noqa: SIM118
            configuration = self.arguments_to_test.get(key)
            df = getattr(self.object_stock, self.method)(self.data,**configuration)
            signal_assess = SignalAnalyserObject(df, show_plot = show_plot_iter, test_size = self.test_data_size, feature_name = self.feature_name)
            signal_assess.signal_analyser(days_list = self.days_list)
            mean_median_return = signal_assess.median_return
            results.append(mean_median_return)

        df_result = pl.DataFrame({'keys':self.arguments_to_test.keys(),'results':results})
        if self.plot:
            plt.plot(df_result['keys'], df_result['results'])
            plt.scatter(df_result['keys'], df_result['results'])
            plt.title('simulation between configurations')
            plt.ylabel('median expected return')
            plt.show()

        best_result = df_result.sort('results', descending=True)['keys'][0]
        self.best_result = best_result