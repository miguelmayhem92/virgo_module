import polars as pl


class produce_model_wrapper:
    """
    class that wraps a pipeline and a machine learning model. it also provides data spliting train/validation

    Attributes
    ----------
    data : pd.DataFrame
        list of features to apply the transformation
    X_train : pd.DataFrame
    y_train : pd.DataFrame
    X_val : pd.DataFrame
    y_val : pd.DataFrame
    self.pipeline: obj
        sklearn pipeline including model and pipleline

    Methods
    -------
    preprocess(validation_size=int, target=list):
        ingest data and split data between train and validation data and X and Y data
    train_model(pipe=obj, model=obj, cv_=boolean):
        merge and train pipeline and machine learning model
    """
    def __init__(self, data:pl.DataFrame):
        """
        Initialize object

        Parameters
        ----------
        data (pl.DataFrame): data

        Returns
        -------
        None
        """
        self.data = data
    
    def preprocess(self, validation_size:int, target:list[str], sample_weiths_col_name:None|list[str]=None):
        """
        ingest data and split data between train and validation data and X and Y data

        Parameters
        ----------
        validation_size (int): validation data size, the remaining is taken as training data
        target (list): target column list

        Returns
        -------
        None
        """
        val_date = self.data.select("Date").unique().sort("Date",descending=True).tail(validation_size).item(0,"Date")
        
        train_data = self.data.filter(pl.col("Date")<val_date).drop_nulls()
        val_data = self.data.filter(pl.col("Date")>=val_date).drop_nulls()

        columns = [ x for x in train_data.columns if x not in target ]
        X_train, y_train = train_data.select(*columns), train_data.select(target)
        X_val, y_val = val_data.select(*columns), val_data.select(target)
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.sample_weight = None
        if sample_weiths_col_name:
            collector_classes = list()  # noqa: C408
            for column in sample_weiths_col_name:
                collector_classes.append(train_data.select(column))
            self.sample_weight = collector_classes
