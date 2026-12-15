from scipy import optimize
import polars as pl
import numpy as np
from pypfopt.risk_models import risk_matrix
from pypfopt.efficient_frontier import EfficientFrontier


class MarkowitzOptimizer:
    def __init__(self, data, return_cols, window_cov=10, frontier_mode=None):
        self.data_ = data.select(["Date"] + return_cols).drop_null().sort("Date").clone()
        self.window_cov = window_cov
        self.return_cols = return_cols
        self.n_features = len(return_cols)
        self.frontier_mode = frontier_mode
        
    def execute_markowitz(self,rf=0.0000001, clip_negative_returns=0.00001):
        cons = {'type':'eq','fun':self._check_sum}
        bounds = tuple((0,1) for _ in range(self.n_features))  # weights bounds
        init_guess = [1/self.n_features for _ in range(self.n_features)] ## initial guess of weiths
        feature_result_names = [f"optimal_{x}" for x in self.return_cols]
        self.data_ = self.data_.with_columns([pl.lit(np.nan).alias(name) for name in feature_result_names])

        for i in range(self.window_cov,len(self.data_)):
            self.returns = self.data_.slice(i, 1).select(self.return_cols).to_numpy().flatten()
            self.returns[self.returns == -np.inf] = 0.0001
            self.returns[self.returns == +np.inf] = 0.0001
            df_input_cov = self.data_.slice(i-self.window_cov, self.window_cov).select(self.return_cols)
            df_input_cov = df_input_cov.fillna(0.0001)
            self.cov = risk_matrix(
                prices=df_input_cov,
                returns_data=True,
                method="sample_cov"
            )
            match self.frontier_mode:
                case None:
                    opt_results = optimize.minimize(self._neg_sr, init_guess, constraints=cons, bounds=bounds, method='SLSQP')
                    optimal_weights = opt_results.x
                case "max_quadratic":
                    ef = EfficientFrontier(self.returns, self.cov)
                    weights = ef.max_quadratic_utility(risk_aversion=1,market_neutral=True)
                    weights = dict(weights)
                    optimal_weights = weights.values()
                case "max_sharpe":
                    ef = EfficientFrontier(self.returns.clip(clip_negative_returns), self.cov)
                    weights = ef.max_sharpe(risk_free_rate=rf)
                    weights = dict(weights)
                    optimal_weights = weights.values()
                case _:
                    raise Exception("no method defined")

            self.data_.iloc[i,-self.n_features:] = [float(x) for x in optimal_weights] # fixme in claude advanced
            
        self.data_ = self.data_.with_columns(
            pl.col(feature_result_names).cast(pl.Float64).round(6)
        ).with_columns(
            pl.sum_horizontal(feature_result_names).alias("sum_weights")
        )
        self.feature_result_names = feature_result_names
        return self.data_
    
    def _get_ret_vol_sr(self, weights):
        weights = np.array(weights)
        ret = self.returns.dot(weights)
        vol = np.sqrt(weights.T.dot(self.cov.dot(weights)))
        sr = ret / vol
        return np.array([ret, vol, sr])

    def _neg_sr(self, weights):
        return self._get_ret_vol_sr(weights)[-1] * -1
        
    @staticmethod
    def _check_sum(weights):
        return np.sum(weights) - 1