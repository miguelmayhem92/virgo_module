import datetime

import polars as pl
import yfinance as yf
from dateutil.relativedelta import relativedelta


class SymbolDataExtractor:
    def __init__(self, symbol:str, n_days:int, data_window:str = '5y'):
        self.symbol = symbol
        self.n_days = n_days
        self.data_window = data_window
        self.settings_params = {}

    def get_data(self):
        self.df = self._individualget_data(self.symbol, collect_params=True, add_symbol_tag=True)

    def extract_secondary_data(self, symbol:str, base_columns: list | None = None, rename_columns: dict | None = None, add_symbol_tag:bool=False):
        right_df = self._individualget_data(symbol, 
                                            base_columns=base_columns, 
                                            rename_columns=rename_columns, 
                                            collect_params=False,
                                            add_symbol_tag=add_symbol_tag
                                            )
        dates_vector = self.df.select("Date")
        right_df = dates_vector.join(right_df, on="Date", how="left")
        right_df = right_df.with_columns(
            pl.all().exclude("Date").fill_null(strategy="backward")
        ).with_columns(
            pl.all().exclude("Date").fill_null(strategy="forward")
        )
        self.df = self.df.join(right_df, on="Date", how="left", maintain_order="left").sort("Date")

    
    def _individualget_data(
            self, 
            symbol:str, 
            base_columns: list | None = None, 
            rename_columns: dict | None = None, 
            collect_params: bool = False,
            add_symbol_tag:bool = False
            ) -> pl.DataFrame:
        """
        Fetches historical data for the specified symbol using yfinance.

        Returns:
            pl.DataFrame: A DataFrame containing the historical data.
        """

        today = datetime.date.today()
        begin_date = today - relativedelta(days = self.n_days)

        stock = yf.Ticker(symbol)
        df = stock.history(period=self.data_window)
        df["Date"] = df.index
        df.reset_index(inplace=True, drop=True)
        df = pl.from_pandas(df)
        df = (
            df
            .with_columns(
                pl.col('Date').dt.convert_time_zone("UTC").dt.date()
            )
            .filter(
                pl.col('Date') > begin_date
            )
            .sort('Date')
        )
        if add_symbol_tag:
            df = df.with_columns(
                pl.lit(symbol).alias("Symbol")
            )
        if base_columns:
            df = df.select(base_columns)
        if rename_columns:
            df = df.rename(rename_columns)

        if collect_params:
            self.settings_params["n_days"] = self.n_days
            self.settings_params["data_window"] = self.data_window
            self.settings_params["begin_date"] = str(begin_date)

        return df