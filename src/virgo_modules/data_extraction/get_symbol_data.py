import datetime
import polars as pl
import yfinance as yf
from dateutils.relativedelta import relativedelta


class SymbolDataExtractor:
    def __init__(self, symbol, n_days, data_window = '5y'):
        self.symbol = symbol
        self.n_days = n_days
        self.data_window = data_window

    
    def get_individual_data(self)->None:
        """
        Fetches historical data for the specified symbol using yfinance.

        Returns:
            pd.DataFrame: A DataFrame containing the historical data.
        """

        today = datetime.date.today()
        begin_date = today - relativedelta(days = self.n_days)

        stock = yf.Ticker(self.stock_code)
        df = stock.history(period=self.data_window)

        df = pl.from_pandas(df)
        df = df.sort('Date')

        df = (
            df
            .with_columns(
                pl.col('Date').str.to_date("%Y-%m-%d")
            )
            .filter(
                pl.col('Date') > begin_date
            )
        )


        self.settings_params = {
            'n_days':self.n_days,
            'begin_date':str(begin_date),
            'data_window': self.data_window,
            'execution_date': str(today)
        }
        self.df = df