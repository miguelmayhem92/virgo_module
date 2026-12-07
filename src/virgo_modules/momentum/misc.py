import polars as pl

def return_matrix(data:pl.DataFrame, features:list, lags:int, apply_log:bool=False):
    data = data.sort("Date")

    return (
        data.with_columns(
            *[(pl.col(x)/pl.col(x).shift(lags)).log() if apply_log else (pl.col(x)/pl.col(x).shift(lags))-1 for x in features]
        )
    )