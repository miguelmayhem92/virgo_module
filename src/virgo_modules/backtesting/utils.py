import numpy as np


def sharpe_ratio(return_series:np.array):

    '''
    calculate sharpe ratio for given array.

            Parameters:
                    return_series (pd.series): pandas series of the asset returns

            Returns:
                    sharpe (float): sharpe ratio
    '''

    N = 255 # Trading days in the year (change to 365 for crypto)
    rf = 0.005 # Half a percent risk free rare
    mean = return_series.mean() * N -rf
    sigma = return_series.std() * np.sqrt(N)
    sharpe = round(mean / sigma, 3)
    return sharpe

def execute_signal_analyser(
        test_data_size:int, feature_name:str, days_list:list[int], configuration:dict,
        method:str, object_stock, 
        analyser_object,
        exit_params:dict,
        plot:bool = False, backtest:bool= False):
    '''
    code snippet that is going run backtest and display analysis messages and plots

            Parameters:
                    test_data_size (int): test data size
                    feature_name (str): name of the feature to assess
                    days_list (list): tome scope to assess the returns
                    configuration (dict): parameters of the method to run
                    object_stock (obj): object with data to assess
                    method (str): method to use
                    analyser_object (obj): signal_analyser object
                    plot (boolean): if true, plot results
                    backtest (boolean): if true, run backtest 
                    exit_params (dict): parameters of exit returns

            Returns:
                    None
    '''
    getattr(object_stock, method)(**configuration)
    signal_assess = analyser_object(object_stock.df,object_stock.stock_code,show_plot = plot, feature_name = feature_name, test_size = test_data_size)
    signal_assess.signal_analyser(days_list = days_list)
    signal_assess.create_backtest_signal(backtest, open_in_list = ['down','up'], **exit_params )