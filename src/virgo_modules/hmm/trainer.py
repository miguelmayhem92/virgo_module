from hmmlearn.hmm import GaussianHMM

from sklearn.pipeline import Pipeline
from feature_engine.imputation import MeanMedianImputer
from virgo_modules.src.transformer_utils import FeatureSelector
from feature_engine.selection import DropCorrelatedFeatures
from sklearn.preprocessing import RobustScaler

import pandas as pd
import numpy as np
import random

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns; sns.set()



class TrainerHmm():
    """
    wrapper that gaussian model
    this class follows scikit learn practices

    Attributes
    ----------
    hmm_model: obj
        pipeline and model
    features_hmm: list
        list of features used to train the gaussian model
        
    Methods
    -------
    train():
        train pipeline given the parameters in the class initiliazation
    plot_training_results(lag_diff_returns=int):
        plot features and closing prices displaying the states
        plot the returns distribution by state given lag to calculate the returns in the chains
    """
    def __init__(self, data, features_hmm, n_clusters= 3, corr_thrshold = 0.65, seed = None):
        """
        Initialize object

        Parameters
        ----------
        data (pd.DataFrame): training data
        features_hmm (list): features to pass for modeling
        n_clusters (int): number or states to train
        corr_thrshold (float): correlation threhsold for initial feature selection
        seed (int): random state for model reproducibility

        Returns
        -------
        None
        """
        self.__data_train = data
        self.__features_hmm = features_hmm
        self.__n_clusters = n_clusters
        self.__corr_thrshold = corr_thrshold
        self.__seed = seed
    def train(self):
        """
        train pipeline and model

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        transform_pipe = Pipeline([
            ('selector', FeatureSelector(columns=self.__features_hmm)),
            ('fillna', MeanMedianImputer(imputation_method='median',variables=self.__features_hmm)),
            ('drop_correlated', DropCorrelatedFeatures(method='spearman',threshold=self.__corr_thrshold)),
        ])

        features_hmm_ = list(transform_pipe.fit_transform(self.__data_train).columns)
        n_features = len(features_hmm_)
        start_prob = 0.60
        startprob_prior =  np.array([1/self.__n_clusters]*self.__n_clusters)
        transmat_prior = np.diag([start_prob]*self.__n_clusters)
        transmat_prior[transmat_prior==0] = (1-start_prob)/(1-self.__n_clusters)
        means_prior = np.array([1/n_features]*n_features)
        pipeline_hmm = Pipeline([
            ('transfrom_pipe', transform_pipe),
            ('scaler', RobustScaler()),
            ('hmm', GaussianHMM(
                n_components =  self.__n_clusters, covariance_type = 'spherical', 
                startprob_prior = startprob_prior, 
                transmat_prior = transmat_prior, 
                means_prior = means_prior,
                random_state = self.__seed,)
            )
        ])

        self.hmm_model = pipeline_hmm.fit(self.__data_train)
        self.features_hmm = [x for x in self.__features_hmm if x not in list(self.hmm_model[0][-1].features_to_drop_)]
        
    def plot_training_results(self, lag_diff_returns):
        """
        plot result as matplot figure

        Parameters
        ----------
        lag_diff_returns (int): lag or diff factor to calculate returns of chains

        Returns
        -------
        None
        """
        n_clusters = self.__n_clusters
        df_train = self.__data_train.copy()
        df_train['hmm_feature'] = self.hmm_model.predict(df_train)
        df_train = create_hmm_derived_features(df_train, lag_diff_returns,)
        n = len(self.features_hmm)+1
        fig, axs = plt.subplots(n, 1, figsize=(10, 3*n), sharex=True)
        for i,feature in enumerate(self.features_hmm):
            axs[i].plot(df_train.Date, df_train[feature])
            axs[i].set_title(feature)
            for s in range(n_clusters):
                df = df_train[df_train['hmm_feature'] == s]
                axs[i].scatter(df.Date, df[feature])
            
        axs[i+1].plot(df_train.Date, df_train.Close)
        axs[i+1].set_title('close price')
        for s in range(n_clusters):
            df = df_train[df_train['hmm_feature'] == s]
            axs[i+1].scatter(df.Date, df.Close)
        
        n = 1
        fig, axs = plt.subplots(n, 1, figsize=(10, 3*n), sharex=True)
        df_plot = df_train.dropna()
        sns.boxplot(data=df_plot, x="hmm_feature", y="chain_return", hue="hmm_feature", ax=axs)
        axs.axhline(0.5, linestyle='--')
        del df_train



class CustomHmmPermutationImportance():
    """
    class that is going to perform feature importance using feature permutation
    note: this method is inpired in the same method that is available in scikit-learn

    Attributes
    ----------
    n_repeats: int
        number of shufflings performed per feature 
    features: list
        list of features that is going to be tested, note that these features have to be the input of the model
    results: dict
        dictionary with the results containing feature and relevance scores per each iteration

    Methods
    -------
    fit():
        fit class
    """
    def __init__(self, model, X, n_repeats=5,random_state=False, features = list(), lag = 4):
        """
        Initialize object

        Parameters
        ----------
        model (obj): pipeline or model
        X (pd.DataFrame): input data to test feature permutation
        n_repeats (int): number or trials per feature
        random_state (bool): if true set a random state
        features (list): list of features to be tested. note that the features have to be input of the model
        lag (int): lag of diff factor to calculate chain returns

        Returns
        -------
        None
        """
        self.__model = model
        self.__X = X
        self.n_repeats = n_repeats
        self.__random_state = random_state
        self.features = features
        self.__lag = lag
    def __generate_seeds(self):
        """
        generate list of seeds

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        if self.__random_state:
            self.__seeds = list()
            for _ in range(self.n_repeats):
                seed = np.random.randint(1,500)
                self.__seeds.append(seed)
    def fit(self):
        """
        fit class

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.__X['hmm_feature'] = self.__model.predict(self.__X)
        self.__X = create_hmm_derived_features(df=self.__X, lag_returns=self.__lag)
        init_relevance, _, _  = states_relevance_score(self.__X)
        self.results = {feature: list() for feature in self.features}
        if self.__random_state:
            self.__generate_seeds()
        for feature in self.features:
            X_ = self.__X.dropna().reset_index(drop = True).copy()
            for j in range(self.n_repeats):
                if self.__random_state:
                    seed = self.__seeds[j]
                    np.random.seed(seed)
                else:
                    seed = None
                shuffled = X_[feature].sample(frac=1, random_state = seed, replace = True).reset_index(drop=True)
                X_[feature] = shuffled
                X_['hmm_feature'] = self.__model.predict(X_)
                X_ = create_hmm_derived_features(df=X_, lag_returns=self.__lag)
                
                tmp_df = X_.groupby(['hmm_feature','chain_id'],as_index = False).agg(chain_lenght = ('hmm_chain_order','max'))
                tmp_df = tmp_df.groupby("hmm_feature", as_index = False).agg(count = ('chain_id','nunique'), median_length = ('chain_lenght','median')).copy()
                mean_relevance, _, _ = states_relevance_score(X_)
                self.results[feature].append(mean_relevance - init_relevance)
            del X_
