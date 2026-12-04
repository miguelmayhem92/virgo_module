from hmmlearn.hmm import GaussianHMM

from sklearn.pipeline import Pipeline
from feature_engine.imputation import MeanMedianImputer
from virgo_modules.src.transformer_utils import FeatureSelector
from feature_engine.selection import DropCorrelatedFeatures
from sklearn.preprocessing import RobustScaler

import polars as pl
import numpy as np
import random

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns; sns.set()

from hmm.trainer import TrainerHmm, CustomHmmPermutationImportance

def states_relevance_score(data, default_benchmark_sd = 0.00003, t_threshold = 2):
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
    cluster_lengths = data.groupby(['hmm_feature','chain_id'],as_index = False).agg(chain_lenght = ('hmm_chain_order','max'))
    cluster_lengths = cluster_lengths.groupby('hmm_feature').agg(cluster_length_median = ('chain_lenght','median'))
    ## means
    def quantile2(x):
        return x.quantile(0.25)
    def quantile3(x):
        return x.quantile(0.75)

    cluster_returns = data.groupby('hmm_feature').agg(
        n_uniques = ('chain_id','nunique'),
        n_obs = ('Date','count'),
        cluster_ret_q25 = ('chain_return',quantile2),
        cluster_ret_median = ('chain_return','median'),
        cluster_ret_q75 = ('chain_return',quantile3),
    )
    cluster_returns =  cluster_returns.join(cluster_lengths, how = 'left')
    cluster_returns['perc_dispute'] = np.where(
        np.sign(cluster_returns['cluster_ret_q25']) != np.sign(cluster_returns['cluster_ret_q75']),
        1,0
    )
    cluster_returns['iqr'] = cluster_returns.cluster_ret_q75 - cluster_returns.cluster_ret_q25
    cluster_returns['perc_25'] = abs(cluster_returns.cluster_ret_q25)/cluster_returns['iqr']
    cluster_returns['perc_75'] = abs(cluster_returns.cluster_ret_q75)/cluster_returns['iqr']
    cluster_returns['min_perc'] = cluster_returns[['perc_25','perc_75']].min(axis = 1)
    cluster_returns['min_overlap'] = np.where(cluster_returns['perc_dispute'] == 1,cluster_returns['min_perc'],0)
    cluster_returns['abs_median'] = abs(cluster_returns['cluster_ret_median'])
    cluster_returns = cluster_returns.drop(columns = ['perc_25','perc_75','min_perc'])

    ## relevance or importance
    # naive aproach
    cluster_returns['relevance'] =  cluster_returns['abs_median'] + ( 0.5 - cluster_returns['min_overlap'])
    cluster_returns['t_calc'] = (cluster_returns['cluster_ret_median'] - 0)/(cluster_returns['iqr']/cluster_returns['n_obs'] + default_benchmark_sd/cluster_returns['n_obs'])**(1/2)
    cluster_returns['abs_t_accpted'] = abs(cluster_returns['t_calc'])
    cluster_returns['t_accpted'] = abs(cluster_returns['abs_t_accpted']) > t_threshold

    mean_relevance = cluster_returns['abs_t_accpted'].mean()
    number_relevant_states = len(cluster_returns[cluster_returns.t_accpted == True])

    return mean_relevance, cluster_returns, number_relevant_states

def create_hmm_derived_features(df, lag_returns):
    """
    create features derived from hmm states features. Features are the index of the state, the duration of the state, chain raturn
    note: this is a copy of the method of the ticketer_object with the same name

    Parameters:
            df (pd.DataFrame): dataframe that must have hmm_feature columns
            lag_returns (int): lag paramter (not used)
    
    Returns:
            df (pd.DataFrame): dataframe with extra hmm features as columns
    """
    df = df.sort_values('Date')
    ## indexing chains
    df['lag_hmm_feature'] = df['hmm_feature'].shift(1)
    df['breack'] = np.where(df['lag_hmm_feature'] != df['hmm_feature'],1,0)
    df["chain_id"] = df.groupby("breack")["Date"].rank(method="first", ascending=True)
    df["chain_id"] = np.where(df['breack'] == 1,df["chain_id"],np.nan)
    df["chain_id"] = df["chain_id"].fillna(method='ffill')
    df["hmm_chain_order"] = df.groupby('chain_id')["Date"].rank(method="first", ascending=True)
     ### returns using the windowsseeds
    df['lag_chain_close'] = df.sort_values(by=["Date"]).groupby(['chain_id'])['Close'].shift(lag_returns)
    df['chain_return'] = (df['Close']/df['lag_chain_close'] -1) * 100
    df = df.drop(columns = ['breack'])
    return df

def evaluate_model_chains(data, n_clusters, at_least_states, threshold_chain, at_least_length):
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
    def q3(x):
        return x.quantile(0.75)
    tmp_df = data.groupby(['hmm_feature','chain_id'],as_index = False).agg(chain_lenght = ('hmm_chain_order','max'))
    tmp_df = tmp_df.groupby("hmm_feature", as_index = False).agg(count = ('chain_id','nunique'), median_length = ('chain_lenght','median'), q3_length = ('chain_lenght',q3))
    train_observedstates = len(tmp_df)
    
    states_under_threshold = list(tmp_df[tmp_df['count'] <= threshold_chain].hmm_feature)
    n_states_under_threshold = len(states_under_threshold)
    min_count = np.min(tmp_df[~tmp_df.hmm_feature.isin(states_under_threshold)]['count'].values) 
    med_length = np.min(tmp_df['q3_length'].values)
    
    condition_1 = threshold_chain <= min_count
    condition_2 = n_states_under_threshold <=  at_least_states
    condition_3 = at_least_length <= med_length
    condition_4 = (train_observedstates == n_clusters) 

    result = False

    if  condition_1 and condition_2 and condition_3 and condition_4:
        result = True
    else:
        result = False
    return result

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
    results = list()
    kept_model=None
    for _ in range(trials):
        try:
            th = TrainerHmm(**train_params)
            th.train()
            result_model = th.hmm_model
            df_train_tmp = train_params.get('data')
            df_train_tmp['hmm_feature'] = result_model.predict(df_train_tmp)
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
        except:
            pass
        del th
    if not kept_model:
        raise TypeError("no model was kept")
    return results, kept_model


def hmm_feature_selection(max_features, trials, train_params, relevance_params):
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
    results = {'index':list(),'feature_to_drop':list(), 'median relevance excluding feature':list()}
    i=0
    init_numfeatures = len(train_params.get('features_hmm'))
    while max_features <= init_numfeatures:
        print(init_numfeatures)
        if i==0:
            exclude = None
            r,model= iterate_training(trials, train_params, relevance_params)
            for ri in r:
                results['index'].append(0)
                results['feature_to_drop'].append('full')
                results['median relevance excluding feature'].append(ri)
        data_train = train_params.get('data')
        chmm_pi = CustomHmmPermutationImportance(model, data_train,random_state=5, features = train_params.get('features_hmm'), lag = relevance_params.get('lag'))
        chmm_pi.fit()
        results_fp = pd.DataFrame(chmm_pi.results)
        feature_deltas = results_fp.median(axis = 0)
        feature_deltas = feature_deltas.sort_values(ascending = False)
        feature_to_drop = feature_deltas.index[0]
        print(f'excluding {feature_to_drop}')
        
        train_params['features_hmm'].remove(feature_to_drop)
        print(train_params['features_hmm'])
        r,model = iterate_training(trials, train_params, relevance_params)
        for ri in r:
            results['index'].append(i+1)
            results['feature_to_drop'].append(feature_to_drop)
            results['median relevance excluding feature'].append(ri)
        init_numfeatures = len(model[:-2].transform(data_train).columns)
        i+=1
    return pd.DataFrame(results)


def seed_finder(train_params, relevance_params, n_seed = 100,max_results =5):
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
    seeds = list()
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
            df_train_tmp['hmm_feature'] = result_model.predict(df_train_tmp)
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
        except:
            i_ += 1
    print('best seeds', seeds)
    ## searching the best seed
    results = {'seed' : list(),'train_relevance': list()}
    
    for seed_x in seeds:
        train_params['seed'] = seed_x
        th = TrainerHmm(**train_params)
        th.train()
        result_model = th.hmm_model
        df_train_tmp = train_params.get('data')
        df_train_tmp['hmm_feature'] = result_model.predict(df_train_tmp)
        df_train_tmp = create_hmm_derived_features(df = df_train_tmp, lag_returns = relevance_params.get('lag'))
        relev, _, _ = states_relevance_score(df_train_tmp)
    
        results['seed'].append(seed_x)
        results['train_relevance'].append(relev)

    df_results = pd.DataFrame(results).sort_values(['train_relevance'], ascending = [False])
    return df_results