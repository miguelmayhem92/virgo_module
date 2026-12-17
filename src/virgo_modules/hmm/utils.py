import random
from itertools import combinations, chain

import numpy as np
import polars as pl
import plotly.graph_objects as go
from plotly.colors import DEFAULT_PLOTLY_COLORS
from hmm.trainer import CustomHmmPermutationImportance, TrainerHmm


def states_relevance_score(data, default_benchmark_sd = 0.00003, t_threshold = 2)->tuple[float, pl.DataFrame, int]:
    '''
    calculate relevance score and summary report for hmm model

            Parameters:
                    default_benchmark_sd (float): default value to bias SD for t calculation
                    t_threshold (float): alpha or z threshold for the normalized score

            Returns:
                    mean_relevance (float): mean relevance score of the states
                    cluster_returns (pd.DataFrame): summary report of the analysis
                    number_relevant_states (int): number of relevant states
    '''
    ## legnths
    cluster_lengths = (
        data.group_by(["hmm_feature", "chain_id"])
        .agg(
            pl.col("hmm_chain_order").max().alias("chain_length")
        )
        .group_by("hmm_feature")
        .agg(
            pl.col("chain_length").median().alias("cluster_length_median")
        )
    )
    ## means
    cluster_returns = data.group_by("hmm_feature").agg(
        pl.col("chain_id").drop_nulls().n_unique().alias("n_uniques"),
        pl.col("Date").count().alias("n_obs"),
        pl.col("chain_return")
        .quantile(0.25, interpolation="linear")
        .alias("cluster_ret_q25"),
        pl.col("chain_return").median().alias("cluster_ret_median"),
        pl.col("chain_return")
        .quantile(0.75, interpolation="linear")
        .alias("cluster_ret_q75"),
    )
    cluster_returns =  cluster_returns.join(cluster_lengths, on=["hmm_feature"], how = 'left')
    cluster_returns = cluster_returns.with_columns(
        (
                pl.col("cluster_ret_q25").sign()
                != pl.col("cluster_ret_q75").sign()
        )
        .cast(pl.Int8)
        .alias("perc_dispute")
    )
    perc_25 = pl.col("cluster_ret_q25").abs() / pl.col("iqr")
    perc_75 = pl.col("cluster_ret_q75").abs() / pl.col("iqr")
    min_perc = pl.min_horizontal(pl.col("perc_25"), pl.col("perc_75"))

    cluster_returns = (
        cluster_returns
        .with_columns(
            (pl.col("cluster_ret_q75") - pl.col("cluster_ret_q25")).alias("iqr")
            ,
        )
        .with_columns(
            perc_25.alias("perc_25"),
            perc_75.alias("perc_75"),
        )
        .with_columns(
            min_perc.alias("min_perc"),
            pl.when(pl.col("perc_dispute") == 1)
            .then(min_perc)
            .otherwise(0)
            .alias("min_overlap"),
            pl.col("cluster_ret_median").abs().alias("abs_median"),
        )
        .drop("perc_25", "perc_75", "min_perc")
    )

    ## relevance or importance
    # naive aproach
    t_calc = (
            pl.col("cluster_ret_median")
            / (
                    pl.col("iqr") / pl.col("n_obs")
                    + default_benchmark_sd / pl.col("n_obs")
            ) ** 0.5
    )

    cluster_returns = (
        cluster_returns
        .with_columns(
            (
                    pl.col("abs_median") + 0.5 - pl.col("min_overlap")
            ).alias("relevance"),
            t_calc.alias("t_calc"),
        )
        .with_columns(
            t_calc.abs().alias("abs_t_accpted"),
            (t_calc.abs() > t_threshold).alias("t_accpted"),
        )
    )

    mean_relevance = cluster_returns["abs_t_accpted"].mean()
    number_relevant_states = cluster_returns.filter(pl.col("t_accpted")).height

    return mean_relevance, cluster_returns, number_relevant_states

def create_hmm_derived_features(df:pl.DataFrame, lag_returns:int)->pl.DataFrame:
    """
    create features derived from hmm states features. Features are the index of the state, the duration of the state, chain raturn
    note: this is a copy of the method of the ticketer_object with the same name

    Parameters:
            df (pl.DataFrame): dataframe that must have hmm_feature columns
            lag_returns (int): lag paramter (not used)

    Returns:
            df (pd.DataFrame): dataframe with extra hmm features as columns
    """
    df = df.sort("Date")
    ## indexing chains
    df = (
        df.sort("Date")
        .with_columns(
            pl.col("hmm_feature").shift(1).alias("lag_hmm_feature")
        )
        .with_columns(
            pl.when(
                pl.col("lag_hmm_feature").is_null()
                | (pl.col("lag_hmm_feature") != pl.col("hmm_feature"))
            )
            .then(1)
            .otherwise(0)
            .alias("breack")
        )
        .with_columns(
            pl.when(pl.col("breack") == 1)
            .then(pl.col("Date").rank(method="ordinal").over("breack"))
            .otherwise(None)
            .forward_fill()
            .alias("chain_id")
        )
        .with_columns(
            pl.col("Date")
            .rank(method="ordinal")
            .over("chain_id")
            .alias("hmm_chain_order")
        )
    )
    ### returns using the windowsseeds
    df = (
        df.sort("Date")
        .with_columns(
            pl.col("Close")
            .shift(lag_returns)
            .over("chain_id")
            .alias("lag_chain_close")
        )
        .with_columns(
            ((pl.col("Close") / pl.col("lag_chain_close") - 1) * 100)
            .alias("chain_return")
        )
        .drop("breack")
    )
    return df

def evaluate_model_chains(data:pl.DataFrame, n_clusters:int, at_least_states:int, threshold_chain:int, at_least_length:int)->bool:
    """
    function that is going to assess chains or series of states given some sanity chekcs

    Parameters:
            data (pd.DataFrame): dataframe that must have hmm_feature and extra features
            n_clusters (int): n_clusters that are trainned, not observed
            at_least_states (int): number of states that should be ,at least, observed
            threshold_chain (int): number of times that a state should be , at least, observed
            at_least_length (int): minimal lenght that the states should have using a statical measure (median, q75, max, etc)

    Returns:
            result (boolean): true if the model complies with parameters
    """
    tmp_df = (
        data.group_by(["hmm_feature", "chain_id"])
        .agg(pl.col("hmm_chain_order").max().alias("chain_lenght"))
        .group_by("hmm_feature")
        .agg(
            pl.col("chain_id").drop_nulls().n_unique().alias("count"),
            pl.col("chain_lenght").median().alias("median_length"),
            pl.col("chain_lenght")
            .quantile(0.75, interpolation="linear")
            .alias("q3_length"),
        )
    )
    train_observedstates = tmp_df.height

    states_under_threshold = list(tmp_df[tmp_df['count'] <= threshold_chain].hmm_feature)
    n_states_under_threshold = len(states_under_threshold)
    min_count = (
        tmp_df
        .filter(~pl.col("hmm_feature").is_in(states_under_threshold))
        .select(pl.col("count").min())
        .item()
    )

    med_length = tmp_df.select(pl.col("q3_length").min()).item()

    condition_1 = threshold_chain <= min_count
    condition_2 = n_states_under_threshold <=  at_least_states
    condition_3 = at_least_length <= med_length
    condition_4 = (train_observedstates == n_clusters)

    return bool(condition_1 and condition_2 and condition_3 and condition_4)

def iterate_training(trials, train_params, relevance_params):
    """
    iterate valid training

    Parameters:
            trials (int): number of repetitions to iterate
            train_params (dict): dictionary containing training configurations
            relevance_params (dict): dictionary containing validation configurations

    Returns:
            results (list): list of valid relevance scores
            kept_model (obj): model (pipeling) that is kept, if it exists
    """
    results = list()  # noqa: C408
    kept_model=None
    for _ in range(trials):
        try:
            th = TrainerHmm(**train_params)
            th.train()
            result_model = th.hmm_model
            df_train_tmp = train_params.get('data')
            predictions = result_model.predict(df_train_tmp.to_numpy())
            df_train_tmp = df_train_tmp.with_columns(pl.Series("hmm_feature", predictions))
            df_train_tmp = create_hmm_derived_features(df = df_train_tmp, lag_returns = relevance_params.get('lag'))
            relev, _, _ = states_relevance_score(df_train_tmp)
            relevance_hmm = evaluate_model_chains(data = df_train_tmp,
                                                n_clusters=train_params.get('n_clusters'),
                                                at_least_states=relevance_params.get('at_least_states'),
                                                threshold_chain=relevance_params.get('threshold_chain'),
                                                at_least_length=relevance_params.get('at_least_length'))
            if relevance_hmm:
                results.append(relev)
                kept_model = result_model
        except Exception:  # noqa: BLE001, S110
            pass
        del th
    if not kept_model:
        raise TypeError("no model was kept")
    return results, kept_model
 
 
def hmm_feature_selection(max_features:int, trials:int, train_params:dict, relevance_params:dict)->pl.DataFrame:
    """
    wrapper function that is going to use permutation importance to select features

    Parameters:
            ax_features (int): target to number of features
            trials (int): training iterations
            train_params (dict): dictionary containing training configurations
            relevance_params (dict): dictionary containing validation configurations

    Returns:
            results (pd.DataFrame): summary relevace score per excluded feature
    """
    results = {'index':list(),'feature_to_drop':list(), 'median relevance excluding feature':list()}  # noqa: C408
    i=0
    init_num_features = len(train_params.get('features_hmm'))
    while max_features <= init_num_features:
        print(init_num_features)
        if i==0:
            r,model= iterate_training(trials, train_params, relevance_params)
            for ri in r:
                results['index'].append(0)
                results['feature_to_drop'].append('full')
                results['median relevance excluding feature'].append(ri)
        data_train = train_params.get('data')
        chmm_pi = CustomHmmPermutationImportance(model, data_train,random_state=5, features = train_params.get('features_hmm'), lag = relevance_params.get('lag'))
        chmm_pi.fit()
        results_fp = pl.DataFrame(chmm_pi.results)
        feature_deltas = (
            results_fp.select(pl.all().median())
            .unpivot(variable_name="feature", value_name="median")
            .sort("median", descending=True, nulls_last=True)
        )
        feature_to_drop = feature_deltas["feature"][0]
        print(f'excluding {feature_to_drop}')

        train_params['features_hmm'].remove(feature_to_drop)
        print(train_params['features_hmm'])
        r,model = iterate_training(trials, train_params, relevance_params)
        for ri in r:
            results['index'].append(i+1)
            results['feature_to_drop'].append(feature_to_drop)
            results['median relevance excluding feature'].append(ri)
        init_num_features = model[:-2].transform(data_train).width
        i+=1
    return pl.DataFrame(results)


def seed_finder(train_params:dict, relevance_params:dict, n_seed:int = 100,max_results:int =5):
    """
    iterate valid training finding best starter seed

    Parameters:
            train_params (dict): dictionary containing training configurations
            relevance_params (dict): dictionary containing validation configurations
            n_seed (int): number of iterations
            max_results (int): number of max results to keep and stop the iteration

    Returns:
            df_results (pd.DataFrame): summary table of seed and relevance score
    """
    seeds = list()  # noqa: C408
    i_ = 0
    while len(seeds) < max_results and i_ < n_seed:
        # print(i_)
        if i_ >= (n_seed*0.5) and len(seeds) == 0:
            i_ += 10

        seed = random.randint(50, 10000)
        train_params['seed'] = seed
        try:
            th = TrainerHmm(**train_params)
            th.train()
            result_model = th.hmm_model
            df_train_tmp = train_params.get('data')
            predictions = result_model.predict(df_train_tmp)
            df_train_tmp = df_train_tmp.with_columns(pl.Series("hmm_feature", predictions))
            df_train_tmp = create_hmm_derived_features(df = df_train_tmp, lag_returns = relevance_params.get('lag'))
            relev, _, _ = states_relevance_score(df_train_tmp)
            relevance_hmm = evaluate_model_chains(data = df_train_tmp,
                                                n_clusters=train_params.get('n_clusters'),
                                                at_least_states=relevance_params.get('at_least_states'),
                                                threshold_chain=relevance_params.get('threshold_chain'),
                                                at_least_length=relevance_params.get('at_least_length'))
            if relevance_hmm:
                print('new model candidate was found, seed saved')
                seeds.append(seed)
            i_ += 1
        except Exception:  # noqa: BLE001
            i_ += 1
    print('best seeds', seeds)
    ## searching the best seed
    results = {'seed' : list(),'train_relevance': list()}  # noqa: C408

    for seed_x in seeds:
        train_params['seed'] = seed_x
        th = TrainerHmm(**train_params)
        th.train()
        result_model = th.hmm_model
        df_train_tmp = train_params.get('data')
        predictions = result_model.predict(df_train_tmp)
        df_train_tmp = df_train_tmp.with_columns(pl.Series("hmm_feature", predictions))
        df_train_tmp = create_hmm_derived_features(df = df_train_tmp, lag_returns = relevance_params.get('lag'))
        relev, _, _ = states_relevance_score(df_train_tmp)

        results['seed'].append(seed_x)
        results['train_relevance'].append(relev)

    df_results = pl.DataFrame(results).sort(['train_relevance'], ascending = [False])
    return df_results




# fix this thing
def cluster_hmm_analysis(self, n_clusters,features_hmm, test_data_size, seed, lag_returns_state=7, corr_threshold = 0.75, plot = False, save_features = False, model = False):
    """
    create or use a hmm model

    Parameters
    ----------
    n_clusters (int): number of clusters or states to calculate
    features_hmm (list): features to be considered in hmm model when training
    test_data_size (int): size of the test data. Note that the remaining is going to be used as training data
    seed (int): seed for the model inizialization
    lag_returns_state (int) : lags for returns of the state
    corr_threshold (float): correlation threshold for initial feature selection
    plot (boolean): True to display hmm states analysis
    save_features (boolean): True to save features and configurations
    model (obj): if provided, no model will be trainend and the provided model will be used to get hmm features

    Returns
    -------
    None
    """
    if not model:

        df_new = self.df
        data_train = df_new.iloc[:-test_data_size,:]
        data_test = df_new.iloc[-test_data_size:,:]

        th = TrainerHmm(data_train, features_hmm, n_clusters=n_clusters,corr_thrshold=corr_threshold, seed = seed)
        th.train()
        pipeline_hmm = th.hmm_model
        self.model_hmm = pipeline_hmm
        self.test_data_hmm = data_test

        ### first feature: the hidden state
        self.df['hmm_feature'] = self.model_hmm.predict(self.df)
        self.create_hmm_derived_features(lag_returns = lag_returns_state)

        ## completion

        hidden_states = pipeline_hmm.predict(data_train)
        map_ = {i:f'state_{i}' for i in range(n_clusters)}
        color_map = { i:DEFAULT_PLOTLY_COLORS[i] for i in range(n_clusters)}

        data_train['HMM'] = hidden_states
        data_train['HMM_state'] =  data_train['HMM'].map(map_)

        hidden_states = pipeline_hmm.predict(data_test)
        data_test['HMM'] = hidden_states
        data_test['HMM_state'] =  data_test['HMM'].map(map_)

    if model:
        self.df['hmm_feature'] = model.predict(self.df)
        self.create_hmm_derived_features(lag_returns = lag_returns_state)

    if save_features:
        self.features.append('hmm_feature')
        self.features.append('hmm_chain_order')
        self.settings_hmm = {'n_clusters':n_clusters,'features_hmm':features_hmm, 'test_data_size':test_data_size, 'seed':seed,'lag_returns_state':lag_returns_state, 'corr_threshold':corr_threshold }

    if plot:

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data_train['Date'], y=data_train['Close'], mode='lines',name = 'history', marker_color = 'grey'))
        for state in data_train['HMM_state'].unique():
            dfi = data_train[data_train['HMM_state'] == state]
            hmm_id = dfi['HMM'].unique()[0]
            fig.add_trace(go.Scatter(x=dfi['Date'], y=dfi['Close'], mode='markers',name = state, marker_color = color_map[hmm_id]))
        fig.update_layout(height=500, width=1200)
        fig.show()

        print('---------------------------------------------------------')

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data_test['Date'], y=data_test['Close'], mode='lines',name = 'history', marker_color = 'grey'))
        for state in data_test['HMM_state'].unique():
            dfi = data_test[data_test['HMM_state'] == state]
            hmm_id = dfi['HMM'].unique()[0]
            fig.add_trace(go.Scatter(x=dfi['Date'], y=dfi['Close'], mode='markers',name = state, marker_color = color_map[hmm_id]))
        fig.update_layout(height=500, width=1200)
        fig.show()

# fix this thing
def stategy_simulator(self, features, hmm_feature = True):
    """
    execute strategy and get some performance metrics like sharpe ratio, return. This method creates some new attributes

    Parameters
    ----------
    features (list): list of features to be tested as strategies
    hmm_feature (boolean): include hmm feature
    
    Returns
    -------
    None
    """
    columns_ = ['Date', 'Close','Open'] + features + ['HMM']
    states = list(self.df.hmm_feature.unique())
    states.sort()
    test_data = self.test_data_hmm[columns_]

    ## benchmark return
    test_data['lrets_bench'] = np.log(test_data['Close']/test_data['Close'].shift(1))
    test_data['bench_prod'] = test_data['lrets_bench'].cumsum()
    test_data['bench_prod_exp'] = np.exp(test_data['bench_prod']) - 1

    signal_feature_list = list()
    ## continous signals
    for feature in features:
        signal_name = f'signal_{feature}'
        test_data[signal_name] = np.where(test_data[feature]>0,1,0)
        signal_feature_list.append(signal_name)

    ## one hot encoding of states
    if hmm_feature:
        for state in states:
            state_name = f'hmm_state_{state}'
            test_data[state_name] = np.where(test_data['HMM'] == state,1,0)
            signal_feature_list.append(state_name)

    self.test_data_strategy = test_data

    ### combination of features

    signal_feature_list_combination = chain.from_iterable(combinations(signal_feature_list, r) for r in range(len(signal_feature_list)+1))
    signal_feature_list_combination = [list(x) for x in signal_feature_list_combination][1:]

    ### testing strategy

    ##### benchmark
    bench_sharpe = self.sharpe_ratio(test_data['bench_prod_exp'].values)
    bench_rets = round(test_data['bench_prod_exp'].values[-1]*100,1)

    benchmark = {
        'bench_rets':bench_rets,
        'bench_sharpe':bench_sharpe
    }

    returns_log = dict()

    for i,strategy in enumerate(signal_feature_list_combination):

        test_data = self.treat_signal_strategy(test_data, strategy)

        ## strategy return
        # test_data['lrets_strat'] = np.log(test_data['Open'].shift(-1)/test_data['Open']) * test_data['main_signal']
        test_data['lrets_strat'] = np.log(test_data['Close'].shift(-1)/test_data['Close']) * test_data['main_signal']
        test_data['lrets_prod'] = test_data['lrets_strat'].cumsum()
        test_data['strat_prod_exp'] = np.exp(test_data['lrets_prod']) - 1
        test_data = test_data.dropna(inplace = False)

        strat_rets = round(test_data['strat_prod_exp'].values[-1]*100,1)
        strat_sharpe = self.sharpe_ratio(test_data['strat_prod_exp'].values)

        returns_log[i] = {
            'strategy': strategy,
            'strat_rets':strat_rets,
            'strat_sharpe':strat_sharpe

        }
        df_returns_log = pl.DataFrame(returns_log).T.sort_values('strat_rets', ascending = False)

    self.strategy_log = df_returns_log
    self.best_strategy =  df_returns_log.iloc[0,:].strategy
    self.top_10_strategy = list(df_returns_log.iloc[0:10,:].strategy.values)