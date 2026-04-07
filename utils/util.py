
from dotenv import load_dotenv 
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import os 
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score
from sklearn.preprocessing import(
    OneHotEncoder, 
    LabelEncoder, 
    OrdinalEncoder, 
    StandardScaler, 
    MinMaxScaler, 
    RobustScaler,
    Binarizer,
    FunctionTransformer
)

from imblearn.over_sampling import(
    RandomOverSampler,
    # RandomUnderSampler,
    SMOTE,
    ADASYN
    )
from utils import logger_config, normalize

from sklearn.compose import ColumnTransformer
import category_encoders as ce

from utils import normalize
from models import models, models_registry, scores_registry, search_spaces

import re
import json 



logger = logger_config.setup_logger(name="mlagent")

load_dotenv()

def get_api_key(key="open_ai"):
    """
    Get the API key from environment variables.

    Args:
        key (str): API key identifier (default: "open_ai").

    Raises:
        ValueError: If key is unknown.
        EnvironmentError: If environment variable is missing.


    Returns:
        str: The API key.
    """
    map_key = {
        "open_ai" : "OPENAI_API_KEY"
    }
    
    if key not in map_key:
        raise ValueError(f"Unknown api key name '{key}'.")

    api_key = os.getenv(map_key[key])

    if not api_key:
        raise EnvironmentError(f"Environment variable '{map_key[key]}' not found or empty.")


    return api_key 




def get_openai_llm(model="gpt-4o-mini"):
    """
    Initialize and return an OpenAI LLM instance.
    
    Args:
        model (str): Model name to load (default: "gpt-4o-mini").
    Raises:
        ValueError: If initialization fails.
    Returns:
        ChatOpenAI: The LLM instance.
    """


    try:
        llm = ChatOpenAI(model=model, temperature=0.1, api_key=get_api_key())
        return llm
    except Exception as e:
        raise ValueError(f"Error while loading Open AI model, {str(e)}")
        



def load_credentials(api_key: str="OPENAI_API_KEY") -> str:
    """Load environment variables from a .env file."""
    load_dotenv()
    try:
        api_key = os.getenv(api_key)
        if not api_key:
            raise ValueError(f"{api_key} not found in environment variables.")
        return api_key
    except Exception as e:
        raise e

def initialize_llm(
        model_group: str="openai",
        temperature: float=0.1
            ):
    """Initialize the language model with specified parameters."""
    try:

        if model_group == "openai":
            # model = "gpt-4o-mini"
            api_key = load_credentials(api_key="OPENAI_API_KEY")
            llm = ChatOpenAI(
                name="gpt-4o-mini",
                temperature=temperature,
                api_key=api_key
            )
        elif model_group == "gemini":
            api_key=load_credentials(api_key="GEMINI_API_KEY")
            model="gemini-2.5-pro"
            llm = ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                api_key=api_key
            )

        else:
            raise ValueError(f"Unsupported model group: {model_group}")
        return llm
    except Exception as e:
        raise e



def columns_to_scale(df: pd.DataFrame) -> list:
    # columns that are numeric datatypes 

    continous_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20]
    
    std_dic = {}
    # calculate the std. dev for each column
    for col in continous_columns:
        std_dic[col] = df[col].std()
    
    max_std = max(std_dic.values())
    min_std = min(std_dic.values())

    threshold = (max_std / min_std) > 10 

    cols_to_scale = [] 
    for col, std in std_dic.items():
        if std > threshold:
            cols_to_scale.append(col)

    return cols_to_scale

def check_skewness(df: pd.DataFrame) -> dict:
    columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20]
    skewness_dict = {}
    for col in columns:
        skewness_dict[col] = df[col].skew()
    return skewness_dict


def upper_lower_bounds(df: pd.DataFrame, col: str) -> tuple:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return lower_bound, upper_bound

# Determine the list of columns that has significant outliers 

def columns_with_outliers(df: pd.DataFrame) -> list:
    # filter only the numeric columns with more that 20 unique values 
    continous_columns = [col for col in df.columns if 
                         pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20]

    columns_outliers = {}
    for col in continous_columns:
        lower_bound, upper_bound = upper_lower_bounds(df, col)
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

        if len(outliers) > 0:
            columns_outliers[f"number and proportions of outliers in {col}"] = (len(outliers), len(outliers) / len(df) * 100)

    return columns_outliers

 


def apply_outliers_handling(
        X_train: pd.DataFrame, 
        X_test: pd.DataFrame, 
    
        X_val: pd.DataFrame, strategy: dict) -> tuple:

    try: 
        for col, strategy in strategy.items():
            if col not in X_train.columns:
                logger.warning(f"Column {col} specified for outlier handling but not found in X_train. Skipping outlier handling for this column.")
                continue  
 
            lower_bound, upper_bound = upper_lower_bounds(X_train, col)

            if strategy in ("cap", "capping", "clip", "clipping"):
                X_train[col] = np.where(X_train[col] < lower_bound, lower_bound, X_train[col])
                X_train[col] = np.where(X_train[col] > upper_bound, upper_bound, X_train[col])
                X_test[col] = np.where(X_test[col] < lower_bound, lower_bound, X_test[col])
                X_test[col] = np.where(X_test[col] > upper_bound, upper_bound, X_test[col])
                if X_val is not None:
                    X_val[col] = np.where(X_val[col] < lower_bound, lower_bound, X_val[col])
                    X_val[col] = np.where(X_val[col] > upper_bound, upper_bound, X_val[col])
                logger.info(f"Applied capping for outliers in column {col}.")

            elif strategy in ("remove", "drop"):
                X_train = X_train[(X_train[col] >= lower_bound) & (X_train[col] <= upper_bound)]
                X_test = X_test[(X_test[col] >= lower_bound) & (X_test[col] <= upper_bound)]
                X_val = X_val[(X_val[col] >= lower_bound) & (X_val[col] <= upper_bound)]
                logger.info(f"Removed rows with outliers in column {col}.")

            elif strategy is None:
                logger.info(f"No outlier handling applied for column {col}.")

            elif strategy in ("zscore", "z-score", "z_score"):
                col_mean = X_train[col].mean()
                col_std = X_train[col].std()
                X_train[col] = (X_train[col] - col_mean) / col_std
                X_test[col] = (X_test[col] - col_mean) / col_std
                if X_val is not None:
                    X_val[col] = (X_val[col] - col_mean) / col_std
                logger.info(f"Applied z-score transformation for column {col}.")

            elif strategy in ("log", "log_transformation", "log_transform", "boxcox", "box_cox", "boxcox_transformation"):
                X_train[col] = np.log1p(X_train[col])
                X_test[col] = np.log1p(X_test[col])
                if X_val is not None:
                    X_val[col] = np.log1p(X_val[col])
                logger.info(f"Applied log transformation for column {col}.") 
            # elif strategy in ("boxcox", "box-cox", "boxcox_transformation"):
                # df[col] = df[col] - lower_bound + 1
                # df[col], _ = boxcox(df[col])
                # logger.info(f"Applied Box-Cox transformation for column {col}.")   
            elif strategy in ("wisorization", "winsorize"):
                # df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
                # df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
                logger.info(f"Applied winsorization for column {col}.")
            else:
                logger.warning(f"Unknown outlier handling strategy '{strategy}' for column '{col}'. No outlier handling applied.")

        return X_train, X_test, X_val

    except Exception as e:
        logger.error(f"Error applying outlier handling strategy for column {col}: {e}, applying no outlier handling for this column.")
    
        return X_train, X_test, X_val


def remove_multicollinearity(df: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    try:
        corr_matrix = df.corr().abs()
        upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > threshold)]

        logger.info(f"Columns to cause multicollinearity: {to_drop}")
        return to_drop
    except Exception as e:
        logger.error(f"Error removing multicollinearity: {e}")
        return []



def apply_imbalance_handling(X_train: pd.DataFrame, y_train: pd.Series | pd.DataFrame, strategy: str) -> tuple:
    if not strategy:
        logger.info("No class imbalance handling strategy specified. Returning original X_train and y_train.")
        return X_train, y_train
    try:
        if strategy in ("oversampling", "oversample", "over_sampling"):
         
            ros = RandomOverSampler(random_state=42)
            X_train_res, y_train_res = ros.fit_resample(X_train, y_train)
            logger.info(f"Applied random oversampling for class imbalance handling. New shape: {X_train_res.shape}, Class distribution: {y_train_res.value_counts().to_dict()}")   
        # elif strategy in ("undersampling", "undersample", "under_sampling"):
            # rus = RandomUnderSampler(random_state=42)
            # X_train_res, y_train_res = rus.fit_resample(X_train, y_train)
            # logger.info("Applied random undersampling for class imbalance handling.")
        elif strategy in ("smote", "synthetic_minority_over_sampling_technique", "SMOTE"):
            smote = SMOTE(random_state=42)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
            logger.info(f"Applied SMOTE for class imbalance handling. New shape: {X_train_res.shape}, Class distribution: {y_train_res.value_counts().to_dict()}    ")
        elif strategy in ("adasyn", "adaptive_synthetic_sampling", "ADASYN"):
            adasyn = ADASYN(random_state=42)
            X_train_res, y_train_res = adasyn.fit_resample(X_train, y_train)
            logger.info(f"Applied ADASYN for class imbalance handling. New shape: {X_train_res.shape}, Class distribution: {y_train_res.value_counts().to_dict()}")
        else:
            logger.warning(f"Unknown class imbalance handling strategy '{strategy}'. No imbalance handling applied.")
            return X_train, y_train
        return X_train_res, y_train_res
    except Exception as e:
        logger.error(f"Error applying class imbalance handling strategy '{strategy}': {e}. Returning original X_train and y_train.")
        return X_train, y_train















# 
# def execute_common_preprocesing_steps(state: dict, DATAFRAME_STORE: dict, logger: function):
    # filepath = state.get("filepath", None)
    # if not filepath:
        # raise ValueError("Filepath not found in state.")
    # 
    # df = DATAFRAME_STORE.get(filepath, None)
    # if df is None:
        # raise ValueError(f"Dataframe not found for filepath: {filepath}")
    # 
    # Get preprocessing plan from state
    # plan = state.get("data_preprocessing_plan_structured")
# 
    # get all the preprocessing data from the plan   
    # cols_to_drop = plan.get("columns_to_drop", [])
    # missing_value_strategy = plan.get("missing_value_strategy", {})
    # check_numerical_columns = plan.get("columns_to_check_numerical_data_type", [])
    # check_categorical_columns = plan.get("columns_to_check_categorical_data_type", [])
    # encoding_strategies = plan.get("encoding_strategies", {}) 
    # 
# 
    # Apply data preprocessing
    # try:
        # Drop columns
        # df = df.copy()
        # df = df.drop(columns=cols_to_drop, errors='ignore')
        # Check data types
        # for col in check_numerical_columns:
            # if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                # logger.warning(f"column {col} is expected to be numerical but is not. Attempting to convert.")
                # try:
                    # df[col] = pd.to_numeric(df[col], errors='coerce')
                    # logger.info(f"Column {col} successfully converted to numeric.")
                # except Exception as e:
                    # logger.error(f"Failed to convert column {col} to numeric: {e}")
        # for col in check_categorical_columns:
            # if col in df.columns and not pd.api.types.is_object_dtype(df[col]):
                # logger.warning(f"Column {col} is expected to be categorical but is not. Attempting to convert.")
                # try:
                    # df[col] = df[col].astype('category')
                    # logger.info(f"Column {col} successfully converted to categorical.")
                # except Exception as e:
                    # logger.error(f"Failed to convert column {col} to categorical: {e}")
        # 
        # Handle missing values
        # for col, strategy in missing_value_strategy.items():
            # try:
                # if strategy in ("mean_imputation", "mean_inpute", "mean", "mean_fill"):
                    # df[col] = df[col].fillna(df[col].mean())
                    # logger.info(f"Applied mean imputation for column {col}.")
                # elif strategy in ("median_imputation", "median_inpute", "median", "median_fill"):
                    # df[col] = df[col].fillna(df[col].median())
                    # logger.info(f"Applied median imputation for column {col}.")
                # elif strategy in ("mode_imputation", "mode_inpute", "mode", "mode_fill"):
                    # df[col] = df[col].fillna(df[col].mode()[0])
                    # logger.info(f"Applied mode imputation for column {col}.")
                # elif strategy in ("drop_rows", "dropna"):
                    # df = df.dropna(subset=[col])
                    # logger.info(f"Dropped rows with missing values in column {col}.")
                # elif strategy in ("drop_column", "dropcol", "drop-column"):
                    # df = df.drop(columns=[col], errors='ignore')
                    # logger.info(f"Dropped column {col} due to missing values.")
                # elif strategy in ("forward_fill", "ffill", "ff"):
                    # df[col] = df[col].fillna(method='ffill')
                    # logger.info(f"Applied forward fill for column {col}.")
                # elif strategy in ("backward_fill", "bfill", "bf"):
                    # df[col] = df[col].fillna(method='bfill')
                    # logger.info(f"Applied backward fill for column {col}.")
                # else:
                    # logger.warning(f"Unknown missing value strategy '{strategy}' for column '{col}'. No imputation applicable.")
            # except Exception as e:
                # logger.error(f"Error applying missing value strategy for column {col}: {e}")
# 
# 
        # Ecode the columns
        # for col, strategy in encoding_strategies.items():
            # if col not in df.columns:
                # logger.warning(f"Column {col} specified for encoding but not found in dataframe. Skipping encoding for this column.")
                # continue
            # try:
                # if strategy in ( "one_hot", "one_hot_encoding", "one_hot_encode"):
                    # dummies = pd.get_dummies(df[col], prefix=col)
                    # df = pd.concat([df, dummies], axis=1).drop(columns=[col])
                    # df.drop(columns=[col], errors='ignore', inplace=True)
                    # logger.info(f"Applied one-hot encoding for column {col} and dropped the original column.")
                # elif strategy in ("label_encoding", "label_encode"):
                    # df[col] = df[col].astype('category').cat.codes
                    # logger.info(f"Applied label encoding for column {col}.")
            # except Exception as e:
                # logger.error(f"Error applying encoding strategy for column {col}: {e}") 
                # raise e
        # logger.info("Data preprocessing, drop columns, missing value handling and encoding completed successfully.")
        # return df   
            #    
    # except Exception as e:
        # logger.error(f"Error in common data preprocessing: {e}")
        # return df
    # 
            # 
        # 
        # 
        # 
        
# Create a function to split the dataset into Train, Vallidation and Test sets
def split_dataset(
        df: pd.DataFrame, 
        target_column: str = None, 
        test_size: float = 0.15, 
        val_size: float = 0.15,
        stratify: bool = False,
    ):
    """Split the dataset into Train, Validation and Test sets."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe.")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]

    
    # Case when stratification is needed, typically for the classification problems
    if stratify:
        stratify_col = y 

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, 
            y, 
            test_size=test_size,
            random_state=42, 
            stratify=stratify_col)
    
        val_relative_size = val_size / (1 - test_size)
    
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, 
            y_train_val, 
            test_size=val_relative_size,
            stratify=y_train_val,
                random_state=42)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    # Case when stratification is not needed, typically for regression problems
    else:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, 
            y, 
            test_size=test_size,
            random_state=42)

        val_relative_size = val_size / (1 - test_size)
    
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, 
            y_train_val, 
            test_size=val_relative_size,
        random_state=42)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    
    
    
    

    
def apply_missing_values_strategy(df: pd.DataFrame, missing_value_strategy: dict, y: pd.Series = None) -> pd.DataFrame:
    """Apply missing value handling strategies to the dataframe."""

    df = df.copy()
    y_out = y.copy() if y is not None else None


    for col, strategy in missing_value_strategy.items():
        if col not in df.columns:
            logger.warning(f"Column {col} specified for missing value handling but not found in dataframe. Skipping missing value handling for this column.")
            continue
     
        if strategy in ("mean_imputation", "mean_inpute", "mean", "mean_fill"):
            df[col] = df[col].fillna(df[col].mean())
                
        elif strategy in ("median_imputation", "median_inpute", "median", "median_fill"):
            df[col] = df[col].fillna(df[col].median())
          
        elif strategy in ("mode_imputation", "mode_inpute", "mode", "mode_fill"):
            df[col] = df[col].fillna(df[col].mode()[0])
            
        elif strategy in ("drop_rows", "dropna", "drop-row", "droprows"):
            n_before = len(df)
            df = df.dropna(subset=[col])
            if y_out is not None:
                y_out = y_out.loc[df.index]
            n_after = len(df)
            
        elif strategy in ("drop_column", "dropcol", "drop-column"):
            df = df.drop(columns=[col], errors='ignore')
            
        elif strategy in ("forward_fill", "ffill", "ff"):
            df[col] = df[col].fillna(method='ffill')
            
        elif strategy in ("backward_fill", "bfill", "bf"):
            df[col] = df[col].fillna(method='bfill')  

    return df, y_out


def correct_data_types(
        df: pd.DataFrame,
        numerical_columns: list,
        categorical_columns: list,
        # logger: function
    ) -> pd.DataFrame:

    for col in numerical_columns:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors='coerce')
            logger.info(f"Converted column {col} to numeric type.")

    # for col in categorical_columns:
        # if col in df.columns and not pd.api.types.is_object_dtype(df[col]):
            # df[col] = df[col].astype('category')
            # logger.info(f"Converted column {col} to categorical type.")

    return df
    

 
# def apply_encoding_strategies(
        # X_train: pd.DataFrame,
        # X_test: pd.DataFrame, 
        # y_train: pd.Series,
        # y_test: pd.Series=None,
        # X_val: pd.DataFrame=None,
        # encoding_strategies: dict = {}, 
        # y_val: pd.Series=None,
        # encode_target: bool = False
# 
        # ) :
    # """ Apply encoding strategies using sklearn encoders.
    # 
    # Parameters:
    # -------------
    # X_train, X_val, X_test : pd.DataFrame
        # Feature datasets for training, validation and testing.
    # y_train, y_val, y_test : pd.Series
        # Target variable for training, validation and testing.  
    # encoding_strategies : dict
        # A dictionary specifying the encoding strategy for each categorical column. 
        # For example: {"col1": "one_hot", "col2": "ordinal", "col3": "target_encode"}
# 
    # encode_target: bool
        # Whether to apply encoding to the target variable. This is typically True for classification problems with categorical.
    # 
        # 
    # Returns:
    # -------------
    # X_train_enc, X_val_enc, X_test_enc : pd.DataFrame
        # Encoded feature datasets for training, validation and testing. 
    # y_train_enc, y_val_enc, y_test_enc : pd.Series
        # Encoded target variable for training, validation and testing. If encode_target is False, returns
    # """
    # Copy the dataframes to avoid modifying the originals
    # ---- Safe copies ----
    # X_train = X_train.copy()
    # X_val = X_val.copy() if X_val is not None else None
    # X_test = X_test.copy()
# 
    # y_train = y_train.copy() 
    # y_val = y_val.copy() if y_val is not None else None
    # y_test = y_test.copy() 
# 
# 
    # -------Encode target if requested ----
    # if encode_target and y_train is not None:
        # label_encoder = LabelEncoder()
        # y_train_enc = pd.Series(label_encoder.fit_transform(y_train), index=y_train.index)
        # y_val_enc = pd.Series(label_encoder.transform(y_val), index=y_val.index) if y_val is not None else None
        # y_test_enc = pd.Series(label_encoder.transform(y_test), index=y_test.index) if y_test is not None else None
        # logger.info(f"Applied label encoding for target variable.")
    # else:
        # y_train_enc = y_train
        # y_val_enc = y_val
        # y_test_enc = y_test
# 
    # ----------------Prepare the list of colums per encoding type---------------
    # onehot_cols = [
        # col for col, enc in encoding_strategies.items() 
            # if enc in ("one_hot", "one_hot_encoding", "one_hot_encode")
                # and col in X_train.columns
        # ]
    # 
    # ordinal_cols = [
        # col for col, enc in encoding_strategies.items() 
            # if enc in ("ordinal_encoding", "ordinal_encode") 
                # and col in X_train.columns
        # ]
    # 
    # target_cols = [
        # col for col, enc in encoding_strategies.items() 
            # if enc in ("target_encode", "target_encoding")
                # and col in X_train.columns
        # ]
# 
# 
# 
    # --------------Target encoding needs y, so we will apply it before column transformer----------------
    # if target_cols and y_train_enc is not None:
        # te = TargetEncoder()
        # X_train[target_cols] = pd.DataFrame(te.fit_transform(X_train[target_cols], y_train_enc), columns=target_cols, index=X_train.index)
        # if X_val is not None:
            # X_val[target_cols] = pd.DataFrame(te.transform(X_val[target_cols]), columns=target_cols, index=X_val.index)
        # X_test[target_cols] = pd.DataFrame(te.transform(X_test[target_cols]), columns=target_cols, index=X_test.index) 
        # logger.info(f"Applied target encoding for columns: {target_cols}")
    #   
# 
# 
    # ------ColumnTransformer for OneHot and Ordinal--------------------
#  
    # transformers = []
    # if onehot_cols:
        # transformers.append(
            # ("onehot", OneHotEncoder(handle_unknown='ignore', drop="if_binary"), 
            #  onehot_cols)
        # )
    # if ordinal_cols:
        # transformers.append(
            # ("ordinal", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), 
            #  ordinal_cols)
        # )
# 
    # if transformers:
        # ct = ColumnTransformer(transformers=transformers, remainder='passthrough')
        # X_train_ct_array  =  ct.fit_transform(X_train)
        # features_names = ct.get_feature_names_out(X_train.columns)
# 
        # X_train_ct = pd.DataFrame(
            # X_train_ct_array,
            # columns=features_names,
            # index=X_train.index
            # )
    # 
        # X_test_ct_array = ct.transform(X_test)
        # X_test_ct = pd.DataFrame(
            # X_test_ct_array,
            # columns=features_names,
            # index=X_test.index
        # )
# 
        # if X_val is not None:
            # X_val_ct_array = ct.transform(X_val)
            # X_val_ct = pd.DataFrame(
                # X_val_ct_array,
                # columns=features_names,
                # index=X_val.index
            # )
        # else:
            # X_val_ct = None
        # logger.info(f"Applied column transformer encoding for columns: {onehot_cols + ordinal_cols}")
    # else:
            # X_train_ct = X_train.copy()
            # X_val_ct = X_val.copy() if X_val is not None else None
            # X_test_ct = X_test.copy()
            # 
# 
    # return X_train_ct, X_val_ct, X_test_ct, y_train_enc, y_val_enc, y_test_enc
# 
# 
# 


def frequency_encoding(dataframe: pd.DataFrame, column: str, drop_original=False, suffix="_freq") -> tuple:
    """Apply frequency encoding to a specified column in the dataframe."""
    dataframe = dataframe.copy()
    freq = dataframe[column].value_counts(normalize=True)

    dataframe[column+suffix] = dataframe[column].map(freq)
    if drop_original:
        dataframe.drop(columns=[column], inplace=True, errors='ignore')
                    
    return dataframe, freq


def target_encoding(X_train: pd.DataFrame, y_train: pd.Series, columns: list ):
    """Apply target encoding to the specified columns in the dataframe."""
    te = ce.TargetEncoder(cols=columns)
    X_train_te = pd.DataFrame(te.fit_transform(X_train, y_train), columns=X_train.columns, index=X_train.index)
    return X_train_te



def apply_encoding_strategies(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame, 
    y_train: pd.Series,
    y_test: pd.Series=None,
    X_val: pd.DataFrame=None,
    y_val: pd.Series=None,
    encoding_strategies: dict = {}, 
    encode_target: bool = False,
):
    """
    Apply encoding strategies to train, validation, and test sets.

    Parameters:
    -----------
    X_train, X_val, X_test : pd.DataFrame
        Feature datasets
    y_train, y_val, y_test : pd.Series
        Target variables
    encoding_strategies : dict
        Dictionary specifying encoding per column.
        Example: {"col1": "one_hot", "col2": "ordinal", "col3": "target_encode"}
    encode_target : bool
        If True, applies LabelEncoder to the target variable
    logger : logging.Logger, optional
        Logger for messages

    Returns:
    --------
    X_train_enc, X_val_enc, X_test_enc : pd.DataFrame
    y_train_enc, y_val_enc, y_test_enc : pd.Series
    """
    # ----------------- Safe copies -----------------
    X_train = X_train.copy()
    X_val = X_val.copy() if X_val is not None else None
    X_test = X_test.copy()

    y_train = y_train.copy()
    y_val = y_val.copy() if y_val is not None else None
    y_test = y_test.copy()  if y_test is not None else None

    # ----------------- Encode target if requested -----------------
    # Normalize the encoding strategy for the target variable if specified
    encoding_strategies = {col: normalize.ENCODING_NORMALIZATION.get(enc, enc) 
                        for col, enc in encoding_strategies.items()}
    try:
        if encode_target and y_train is not None:
            le = LabelEncoder()
            y_train_enc = pd.Series(le.fit_transform(y_train), index=y_train.index)
            y_val_enc = pd.Series(le.transform(y_val), index=y_val.index) if y_val is not None else None
            y_test_enc = pd.Series(le.transform(y_test), index=y_test.index) if y_test is not None else None
            logger.info(f"Applied label encoding to target variable with classes: {le.classes_}\n")
        else:
            y_train_enc, y_val_enc, y_test_enc = y_train, y_val, y_test

    except Exception as e:
        logger.error(f"Error encoding target variable: {e}. No encoding applied to target variable.")
        y_train_enc, y_val_enc, y_test_enc = y_train, y_val, y_test


    # ----------------- Prepare column lists -----------------
    onehot_cols = [col for col, enc in encoding_strategies.items() 
                   if enc == "one_hot" and col in X_train.columns]
    ordinal_cols = [col for col, enc in encoding_strategies.items() 
                    if enc == "ordinal" and col in X_train.columns]
    target_cols = [col for col, enc in encoding_strategies.items() 
                   if enc == "target" and col in X_train.columns]
    frequency_cols = [ col for col, enc in encoding_strategies.items()
                        if enc == "frequency" and col in X_train.columns]
    binary_cols = [col for col, enc in encoding_strategies.items()
                    if enc == "binary" and col in X_train.columns]
    label_cols = [col for col, enc in encoding_strategies.items()
                    if enc == "label" and col in X_train.columns]
    drop_cols = [col for col, enc in encoding_strategies.items()
                    if enc == "drop_column" and col in X_train.columns]
    if label_cols:
        frequency_cols.extend(label_cols) # If incase label encoding is specified, we will apply frequency encoding.

    # ----------------- Apply Target Encoding -----------------
    if target_cols and y_train_enc is not None:
        te = ce.TargetEncoder(cols=target_cols)

        try: 
            # X_train = X_train.reset_index(drop=True)
            # y_train_enc = y_train_enc.reset_index(drop=True)
            print(len(X_train), len(y_train_enc))

            X_train = pd.DataFrame(te.fit_transform(X_train, y_train_enc), columns=X_train.columns, index=X_train.index)

            if X_val is not None:   
                X_val= pd.DataFrame(te.transform(X_val), columns=X_val.columns, index=X_val.index)
            X_test = pd.DataFrame(te.transform(X_test), columns=X_test.columns, index=X_test.index)
            logger.info(f"Applied Target Encoding for columns: {target_cols}")

        except Exception as e:
            logger.error(f"Error applying target encoding: {e}. These columns: {target_cols} have been added to frequency encoding instead")
            frequency_cols.extend(target_cols)
          

    # ----------------- Apply Frequency Encoding -----------------

    if frequency_cols:
        for col in frequency_cols:
            try:
                X_train, freq_mapping = frequency_encoding(X_train, col)

                if X_val is not None:
                    X_val[col+"_freq"] = X_val[col].map(freq_mapping).fillna(0)
                    
                X_test[col+"_freq"] = X_test[col].map(freq_mapping).fillna(0)

                # Drop the original column after encoding
                X_train.drop(columns=[col], inplace=True, errors='ignore')
                X_test.drop(columns=[col], inplace=True, errors='ignore')
                if X_val is not None:
                    X_val.drop(columns=[col], inplace=True, errors='ignore')
                logger.info(f"Applied frequency encoding for columns: {frequency_cols}\n")

            except Exception as e:
                logger.error(f"Error applying frequency encoding for column {col}: {e}.")
             

    # ----------------- ColumnTransformer for OneHot and Ordinal -----------------
    transformers = []
    if onehot_cols:
        transformers.append(("onehot", OneHotEncoder(handle_unknown='ignore', drop="if_binary", sparse_output=False, dtype=np.int32), onehot_cols))
    if ordinal_cols:
        transformers.append(("ordinal", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.int32), ordinal_cols))
    if binary_cols:
        transformers.append(("binary", Binarizer(), binary_cols))
    # if label_cols:
        # transformers.append(("label", LabelEncoder(), label_cols))

    if transformers:
        ct = ColumnTransformer(transformers=transformers, remainder='passthrough')
        ct.set_output(transform="pandas")  # Ensure output is a DataFrame with proper column names
        # X_train_enc_array = ct.fit_transform(X_train)

        #------ We can directly get the DataFrame output from ColumnTransformer without needing to manually create it from the array and feature names. 
        # This way we also avoid issues with column name handling and ordering that can arise when manually constructing the DataFrame from the array output. By setting ct.set_output(transform="pandas"), the output of fit_transform and transform will already be a DataFrame with appropriate column names, including handling for one-hot encoded columns.
        try:
            X_train_enc = ct.fit_transform(X_train)
            X_train_enc.columns = X_train_enc.columns.str.replace("remainder__", "", regex=False)
            X_test_enc = ct.transform(X_test)
            X_test_enc.columns = X_test_enc.columns.str.replace("remainder__", "", regex=False)
            if X_val is not None:
                X_val_enc = ct.transform(X_val)
                X_val_enc.columns = X_val_enc.columns.str.replace("remainder__", "", regex=False)
            else:
                X_val_enc = None
            logger.info(f"Applied ColumnTransformer encoding for columns: {onehot_cols + ordinal_cols}")
        except Exception as e:
            logger.error(f"Error applying ColumnTransformer encoding: {e}. Applying default ordinal encoding for the specified columns instead.")
            
            # Apply default ordinal encoding for the specified columns
            cols = onehot_cols + ordinal_cols + binary_cols
            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.int32)

            X_train_enc = X_train.copy()
            X_train_enc[cols] = encoder.fit_transform(X_train_enc[cols])
            X_test_enc = X_test.copy()
            X_test_enc[cols] = encoder.transform(X_test_enc[cols])
            if X_val is not None:
                X_val_enc = X_val.copy()
                X_val_enc[cols] = encoder.transform(X_val_enc[cols])
            
    else:
        X_train_enc = X_train
        X_val_enc = X_val.copy() if X_val is not None else None
        X_test_enc = X_test

    if drop_cols:
        X_train_enc.drop(columns=drop_cols, inplace=True, errors='ignore')
        X_test_enc.drop(columns=drop_cols, inplace=True, errors='ignore')
        if X_val_enc is not None:
            X_val_enc.drop(columns=drop_cols, inplace=True, errors='ignore')
        logger.info(f"Dropped columns as per encoding strategy: {drop_cols}")   


    return X_train_enc, X_val_enc, X_test_enc, y_train_enc, y_val_enc, y_test_enc



# Create a function to apply scaling

def apply_scaling(X_train, X_test, X_val, scaling_strategy: str, columns= list) -> pd.DataFrame:

    """Apply scaling to the specified columns in the dataframe based on the provided scaling strategy."""
    # X_train = X_train.copy()
    # X_test = X_test.copy() if X_test is not None else None
    # X_val = X_val.copy() if X_val is not None else None


    columns = [col for col in columns if col in X_train.columns] # filter the colums to only those that are present in the dataframe

    try:
        scaler_class = scores_registry.scalers.get(scaling_strategy, None)
        if scaler_class is None:
            logger.warning(f"Unsupported scaling strategy: {scaling_strategy}. Using default minmax scaler instead.")
            scaler_class = scores_registry.scalers.get("minmax")
            scaler = scaler_class()
            
        else:
            scaler_class = scores_registry.scalers.get(scaling_strategy)
            scaler = scaler_class()

        X_train[columns] = scaler.fit_transform(X_train[columns])

        # Apply scaling to validation and test sets  
        if X_val is not None:
            X_val[columns] = scaler.transform(X_val[columns])
        if X_test is not None:
            X_test[columns] = scaler.transform(X_test[columns])
            logger.info(f"Applied {scaling_strategy} scaling for columns: {columns}")

        return X_train, X_test, X_val
    
    except Exception as e:
        logger.error(f"Error applying scaling: {e}, using default minmax scaler instead.")
        scaler_class = scores_registry.scalers.get("minmax")
        scaler = scaler_class()
        X_train[columns] = scaler.fit_transform(X_train[columns])
        if X_val is not None:
            X_val[columns] = scaler.transform(X_val[columns])
        if X_test is not None:
            X_test[columns] = scaler.transform(X_test[columns])
        logger.info(f"Applied default minmax scaling for columns: {columns}")

        return X_train, X_test, X_val
            



# @tool
def check_data(df: pd.DataFrame) -> dict:
    """This function helps to identify the shape and structure of the DataFrame, 
    as well as the presence of missing values, and also the names of string columns. 
    It returns a dictionary containing number of rows, number of columns,
    list of string columns, and a dictionary of missing values count for each column that has missing values.
    This helps to undderstand the whether the data can be fd to the model directly or it needs preprocessing steps 
    like handling missing values, encoding categorical variables, etc.
    """
    try: 
        if df is None or df.empty:
            return {
                "error": f"Error: DataFrame is None."
            }
        return {
            "num_rows": df.shape[0],
            "num_columns": df.shape[1],
            "string_columns": df.select_dtypes(include="str").columns.tolist(),
            "missing_values_count": df.isnull().sum()[df.isnull().sum() > 0].to_dict()   
        }

    except Exception as e:
        return {
            "error": f"Error getting basic statistics: {str(e)}"
        }




def parse_json_string(content: str) -> dict:
    """Parse a JSON string and return a dictionary. If parsing fails, return an error message."""
    try:

        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            content = json_match.group(0)
        else:
            logger.warning("No JSON object found in the content. Attempting to parse the entire content as JSON.")

        # Attempt to parse the content as JSON
        parsed_content = json.loads(content)
        return parsed_content
    except json.JSONDecodeError as e:
        logger.error(f"JSON decoding error: {e}")
        return {"error": f"JSON decoding error: {str(e)}"}
    except Exception as e:
        logger.error(f"Unexpected error during JSON parsing: {e}")
        return {"error": f"Unexpected error during JSON parsing: {str(e)}"}



def build_model(model_name: str, hyperparameters: dict=None):
    """Build a machine learning model based on the provided model name and hyperparameters."""
    try:
        if model_name not in models_registry.models:
            logger.error(f"Model '{model_name}' not found in registries")
            raise ValueError(f"""Model '{model_name}' is not supported. Available models: 
                             {list(models_registry.models.keys())}""")
        model_class = models_registry.models.get(model_name)
        try:
            model_instance = model_class(**hyperparameters)
            return model_instance
        except Exception as e:
            logger.error(f"Error initializing model '{model_name}' with hyperparameters {hyperparameters}: {e}")
            # Using default hyperparameters if initialization with provided hyperparameters fails
            try:
                model_instance = model_class()
                logger.info(f"Initialized model '{model_name}' with default hyperparameters due to error with provided hyperparameters.")
                return model_instance
            except Exception as e:
                logger.error(f"Error initializing model '{model_name}' with default hyperparameters: {e}")
                raise e
    except Exception as e:
        logger.error(f"Error building model: {e}")
        raise e





def preprocess_data(structured_output: dict, X_train, y_train, X_test=None, X_val=None, y_test=None, y_val=None):
    
    # target_column = structured_output.get("target_column", None)
    # cols_to_drop = structured_output.get("columns_to_drop", [])
    # missing_value_strategy = structured_output.get("missing_value_strategy", {})
    # check_numerical_columns = structured_output.get("check_numerical_columns", [])
    # check_categorical_columns = structured_output.get("check_categorical_columns", [])
    # outlier_handling_strategy = structured_output.get("outlier_handling_strategy", None)
    # encoding_strategies = structured_output.get("encoding_strategies", {}) 
    # imbalance_strategy = structured_output.get("class_imbalance_strategy", None)
    # feature_engineering_strategy = structured_output.get("feature_engineering_steps", [])
    # feature_selection_strategy = structured_output.get("feature_selection_method", None)
    # 

    target_column = structured_output.get("target_column")
    cols_to_drop = structured_output.get("columns_to_drop") or []
    missing_value_strategy = structured_output.get("missing_value_strategy") or {}
    check_numerical_columns = structured_output.get("check_numerical_columns") or []
    check_categorical_columns = structured_output.get("check_categorical_columns") or []
    outlier_handling_strategy = structured_output.get("outlier_handling_strategy") or {}
    encoding_strategies = structured_output.get("encoding_strategies") or {}
    imbalance_strategy = structured_output.get("class_imbalance_strategy")
    feature_engineering_strategy = structured_output.get("feature_engineering_strategy") or {}
    feature_selection_strategy = structured_output.get("feature_selection_strategy")

    # -----------------Drop columns-----------------------------
    if cols_to_drop:
        try:
            X_train.drop(columns=cols_to_drop, inplace=True, errors='ignore')
            if X_val is not None:
                X_val.drop(columns=cols_to_drop, inplace=True, errors='ignore')
            if X_test is not None:
                X_test.drop(columns=cols_to_drop, inplace=True, errors='ignore')
            logger.info(f"Dropped columns: {cols_to_drop}")
        except Exception as e:
            logger.error(f"Error dropping columns: {e}")

    #-----------------Correct data types-----------------------------
    if check_numerical_columns or check_categorical_columns:   
        try: 
            X_train = correct_data_types(X_train, check_numerical_columns, check_categorical_columns)
            if X_val is not None:
                X_val = correct_data_types(X_val, check_numerical_columns, check_categorical_columns)
            X_test = correct_data_types(X_test, check_numerical_columns, check_categorical_columns)
            logger.info(f"""Data type correction applied to specified columns. 
                        Numerical columns: {check_numerical_columns}, 
                        Categorical columns: {check_categorical_columns}""")
            
        except Exception as e:
            logger.error(f"Error in correcting data types: {e}")
    else:
        logger.info("No columns specified for data type checking, skipping data type correction.")
        
    
    # ----------------Handle Missing Values-------------------------
    if missing_value_strategy:
        try:
            X_train, y_train =  apply_missing_values_strategy(X_train, missing_value_strategy, y_train)
            if X_val is not None and y_val is not None:
                X_val, y_val =  apply_missing_values_strategy(X_val, missing_value_strategy, y_val)
            X_test, y_test =  apply_missing_values_strategy(X_test, missing_value_strategy, y_test) 
            logger.info(f"Missing value strategy applied: {missing_value_strategy}")
        except Exception as e:
            logger.error(f"Error in applying missing value strategy: {e}")
    else:
        logger.info("No missing value strategy specified, skipping missing value handling.")

    # -----------------Apply encoding---------------------------------
    
    encode_target = True if target_column and encoding_strategies else False
        
    
    if encoding_strategies:
        try:
            X_train, X_val, X_test,  y_train, y_val, y_test = apply_encoding_strategies(
                    X_train=X_train, 
                    X_test=X_test, 
                    y_train=y_train, 
                    y_test=y_test,
                    X_val=X_val, 
                    encoding_strategies=encoding_strategies, 
                    y_val=y_val, 
                    encode_target=encode_target
                )
    
            logger.info(f"Encoding strategies applied successfully. Encoding strategies: {encoding_strategies}")
        except Exception as e:
            logger.error(f"Error in applying encoding strategies: {e}")
    # ----------------Apply outlier handling---------------------------------
    if outlier_handling_strategy:
        try:
            X_train, X_test, X_val = apply_outliers_handling(X_train, X_test, X_val, outlier_handling_strategy)
            logger.info(f"Outlier handling strategy applied: {outlier_handling_strategy}")
        except Exception as e:
            logger.error(f"Error in applying outlier handling strategy: {e}")
    # -----------------Apply remove multicollinearity--------------------------------
    columns_to_remove = remove_multicollinearity(X_train)
    try:
        X_train.drop(columns=columns_to_remove, inplace=True, errors='ignore')
        if X_val is not None:
            X_val.drop(columns=columns_to_remove, inplace=True, errors='ignore')
        if X_test is not None:
            X_test.drop(columns=columns_to_remove, inplace=True, errors='ignore')
        logger.info(f"Columns dropped to handle multicollinearity: {columns_to_remove}")
    except Exception as e:
        logger.error(f"Error in removing multicollinearity: {e}")

    return X_train, y_train, X_val, y_val, X_test, y_test
        




# def resolve_metric(metric, model_type):
    # Binary and regression → default works
    # if model_type == "classification_binary" or model_type == "regression":
        # return metric
# 
    # if model_type == "classification_multi":
# 
        # Multiclass → fix metrics
        # if metric in ["f1", "f1_score"]:
            # return make_scorer(f1_score, average="weighted")
# 
        # elif metric in ["precision", "precision_score"]:
            # return make_scorer(precision_score, average="weighted")
# 
        # elif metric in ["recall", "recall_score"]:
            # return make_scorer(recall_score, average="weighted")
# 
# 
        # elif metric == "roc_auc":
            # return "roc_auc_ovr"  # important!
# 
    # return metric
# 
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, roc_auc_score

def resolve_metric_original(metric, model_type, y_train=None):
    """
    Resolves metric for cross_val_score / hyperparameter tuning.
    For multiclass, returns make_scorer with proper averaging.
    """
    # Detect if multiclass automatically if y_train is given
    is_multiclass = y_train is not None and len(set(y_train)) > 2

    # F1
    if metric in ["f1", "f1_score"]:
        if model_type.startswith("classification") and is_multiclass:
            return make_scorer(f1_score, average="weighted")
        return "f1"

    # Precision
    elif metric in ["precision", "precision_score"]:
        if model_type.startswith("classification") and is_multiclass:
            return make_scorer(precision_score, average="weighted")
        return "precision"

    # Recall
    elif metric in ["recall", "recall_score"]:
        if model_type.startswith("classification") and is_multiclass:
            return make_scorer(recall_score, average="weighted")
        return "recall"

    # ROC AUC
    elif metric == "roc_auc":
        if model_type.startswith("classification") and is_multiclass:
            return make_scorer(roc_auc_score, multi_class="ovr", needs_proba=True)
        return "roc_auc"

    # Regression or default
    return metric


from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, make_scorer

def resolve_metric(metric, model_type, y_train=None, for_tuning=False):
    """
    Resolves a metric for either hyperparameter tuning (cross_val_score/GridSearchCV)
    or direct evaluation on arrays.

    Parameters:
        metric (str): Metric name, e.g., 'f1', 'precision', 'recall', 'roc_auc'.
        model_type (str): 'classification_binary', 'classification_multi', 'regression', etc.
        y_train (array-like): Optional, used to detect multiclass automatically.
        for_tuning (bool): If True, returns a scorer for GridSearchCV/cross_val_score.
                           If False, returns a callable function for direct evaluation.

    Returns:
        make_scorer or callable: Metric ready for use in tuning or evaluation.
    """
    is_multiclass = y_train is not None and len(set(y_train)) > 2
    is_classification = model_type.startswith("classification")

    # --- F1 ---
    if metric in ["f1", "f1_score"]:
        if is_classification and is_multiclass:
            if for_tuning:
                return make_scorer(f1_score, average="weighted")
            else:
                return lambda y_true, y_pred: f1_score(y_true, y_pred, average="weighted")
        return f1_score if not for_tuning else "f1"

    # --- Precision ---
    elif metric in ["precision", "precision_score"]:
        if is_classification and is_multiclass:
            if for_tuning:
                return make_scorer(precision_score, average="weighted")
            else:
                return lambda y_true, y_pred: precision_score(y_true, y_pred, average="weighted")
        return precision_score if not for_tuning else "precision"

    # --- Recall ---
    elif metric in ["recall", "recall_score"]:
        if is_classification and is_multiclass:
            if for_tuning:
                return make_scorer(recall_score, average="weighted")
            else:
                return lambda y_true, y_pred: recall_score(y_true, y_pred, average="weighted")
        return recall_score if not for_tuning else "recall"

    # --- ROC AUC ---
    elif metric == "roc_auc":
        if is_classification and is_multiclass:
            if for_tuning:
                return make_scorer(roc_auc_score, multi_class="ovr", needs_proba=True)
            else:
                return lambda y_true, y_pred_proba: roc_auc_score(y_true, y_pred_proba, multi_class="ovr")
        return roc_auc_score if not for_tuning else "roc_auc"

    # --- Default (regression or unknown) ---
    return metric



def compute_scale_pos_weight(y):


    if y is None:
        return 1.0


    counts = y.value_counts()


    if len(counts) != 2:
        return 1.0


    labels = set(counts.index)


    # standard binary case
    if labels == {0, 1}:
        neg = counts.get(0, 0)
        pos = counts.get(1, 0)


    else:
        # fallback: assume minority is positive
        pos = counts.min()
        neg = counts.max()


    return neg / pos if pos > 0 else 1.0







def build_search_space(model_name, y_train):

    space = search_spaces.SEARCH_SPACE[model_name].copy()

    # Skip imbalance logic for regression
    if y_train.nunique() > 20:
        return space

    counts = y_train.value_counts()
    pos = counts.min()
    neg = counts.max()
    ratio = neg / pos

    if ratio > 1.05 or ratio < 0.95:  # If the imbalance is significant, we can consider applying class weights or other imbalance handling strategies

        class_weight_models = [
            "RidgeClassifier",
            "SGDClassifier",
            "Perceptron",
            "RandomForestClassifier",
            "DecisionTreeClassifier",
            "LogisticRegression",
            "ExtraTreesClassifier",
            "PassiveAggressiveClassifier",
            "LinearSVC",
            "HistGradientBoostingClassifier",
        ]
        
        if model_name in class_weight_models:
            space["class_weight"] = [None, "balanced"]

        if model_name in ["XGBClassifier", "LGBMClassifier"]:
            
            scale_pos_weight = compute_scale_pos_weight(y_train)

            space["scale_pos_weight"] = (
                scale_pos_weight * 0.5,
                scale_pos_weight * 2
            )
        if model_name in ["CatBoostClassifier"]:
            space["class_weights"] = [[1, ratio]]

    return space

    
def tune_hyperparameters(model_name, X_train, y_train, metric, model_type):

    model_class = models_registry.models[model_name]
    search_space = build_search_space(model_name, y_train)

    metric = normalize.metric_map.get(metric, metric)
    resolved_metric = resolve_metric_original(metric, model_type, y_train)


    def objective(trial):
        int_params = [
            'n_estimators', 
            'max_depth', 
            'num_leaves', 
            'max_leaves', 
            'max_bins', 
            "n_neighbors",
            "min_samples_split",
            "min_samples_leaf",
            "max_iter"
            ]
            
        params = {}


        for param, space in search_space.items():
            if param in int_params and isinstance(space, tuple):
                params[param] = trial.suggest_int(param, space[0], space[1])

            elif param not in int_params and isinstance(space, tuple):
                params[param] = trial.suggest_float(param, space[0], space[1])

            elif param not in int_params and isinstance(space, list):
                params[param] = trial.suggest_categorical(param, space)

            # elif isinstance(space, str) and space == "balanced":
                # params[param] = "balanced"

        
        model = model_class(**params)

        score = cross_val_score(
            model, X_train, y_train, scoring=resolved_metric, cv=5).mean()
        return score
    
    # is_negative_metric = metric.startswith("neg_")
    # if metric in ['r2', 'accuracy', 'f1', "recall", "roc_auc", "precision"] or is_negative_metric:
        # objective_function = "maximize"
    # else:
        # objective_function = "minimize"
    
    objective_function ="maximize"
    study = optuna.create_study(direction=objective_function)

    study.optimize(objective, n_trials=50)
    best_trial = study.best_trial

    # Extract only serializable fields
    best_trial_summary = {
        "value": best_trial.value,
        "params": best_trial.params,
        "trial_number": best_trial.number,
    }
    
    return best_trial_summary

                


def compute_scale_pos_weight(y):

    if y is None:
        return 1.0

    counts = y.value_counts()

    if len(counts) != 2:
        return 1.0

    labels = set(counts.index)

    # standard binary case
    if labels == {0, 1}:
        neg = counts.get(0, 0)
        pos = counts.get(1, 0)

    else:
        # fallback: assume minority is positive
        pos = counts.min()
        neg = counts.max()

    return neg / pos if pos > 0 else 1.0






def fallback_model_training(X_train, y_train, X_val, y_val, model_type):
    
    """Train a models as fallback when the main model training fails."""

    try:
        result = {}
        if model_type in ["classification", "binary_classification", "multiclass_classification"]:
            fallback_models = models_registry.fallback_classification_algorithms
            fallback_metrics = models_registry.fallback_evaluation_metrics_classifications



            for model_name in fallback_models:
                model = build_model(model_name)
                fitted_model = model.fit(X_train, y_train)
                y_pred = fitted_model.predict(X_val)


                result[model_name] = {
                    "training_accuracy": model.score(X_train, y_train)
                }
                
    
                # Calculate the metrics
                for metric_name in fallback_metrics:
                    metric_func = scores_registry.metrics.get(metric_name, None)
                    score = metric_func(y_val, y_pred)
                    logger.info(f"Fallback model: {model_name}, Metric: {metric_name}, Score: {score}")
                    result[model_name][metric_name] = score
                

                # Calculate classification report
                classification_report = scores_registry.metrics.get("classification_report", None)
                confusion_matrix = scores_registry.metrics.get("confusion_matrix", None)
                report = classification_report(y_val, y_pred, output_dict=True)
                logger.info(f"Classification report for fallback model {model_name}:\n{report}")
                result[model_name]["classification_report"] = report

                cm = confusion_matrix(y_val, y_pred)
                logger.info(f"Confusion matrix for fallback model {model_name}:\n{cm}")
                result[model_name]["confusion_matrix"] = cm.tolist()  # Convert to list for JSON serialization



        elif model_type in ["regression"]:
            fallback_models = models_registry.fallback_regression_algorithms
            fallback_metrics = models_registry.fallback_evaluation_metrics_regression

            for model_name in fallback_models:
                model = build_model(model_name)
                fitted_model = model.fit(X_train, y_train)
                y_pred = fitted_model.predict(X_val)

                result[model_name] = {
                    "training_r2_score": model.score(X_train, y_train)
                }   
                
                # Calculate the metrics
                for metric_name in fallback_metrics:
                    metric_func = scores_registry.metrics.get(metric_name, None)
                    score = metric_func(y_val, y_pred)
                    logger.info(f"Fallback model: {model_name}, Metric: {metric_name}, Score: {score}")
                    result[model_name][metric_name] = score
  
                            
    except Exception as e:     
        logger.error(f"Error in fallback model training: {e}")  
    
    return result


                
                
                
                
                
                
def read_data(filepath: str) -> pd.DataFrame:

    try:
        if filepath.endswith(".csv"):
            df = pd.read_csv(filepath)
        elif filepath.endswith(".json"):
            df = pd.read_json(filepath)
        elif filepath.endswith(".xlsx"):
            df = pd.read_excel(filepath)
        elif filepath.endswith(".parquet"):
            df = pd.read_parquet(filepath)
        else:
            logger.error(f"Unsupported file format for filepath: {filepath}")
            raise ValueError(f"Unsupported file format for filepath: {filepath}")
        logger.info(f"Data read successfully from {filepath} with shape {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error reading data from {filepath}: {e}")
        raise e
                
                
                

          
def check_if_data_aggregation_needed():
    pass
    

# Evaluate metrics

def evaluate_metrics(metrics, y, X, predictions, model,  algo_name=None):
    evaluation_results = {}
    is_multiclass = y is not None and y.nunique()> 2
  
    for metric in metrics:
        metric_func = scores_registry.metrics.get(metric, None)
        if not metric_func:
            logger.warning(f"Metric {metric} not found. Skipping.")
            continue
        
        try:
            # 1. Precision, Recall, F1 (handles both 'precision' and 'precision_score' keys)
            if any(substring in metric for substring in ["precision", "recall", "f1"]):
                avg = "weighted" if is_multiclass else "binary"
                evaluation_results[metric] = metric_func(y, predictions, average=avg)
    
            # 2. ROC AUC (requires probabilities and multi_class strategy)
            elif "roc_auc" in metric or "auc" in metric:
                y_pred_proba = model.predict_proba(X)
                if is_multiclass:
                    # 'ovr' (One-vs-Rest) is the standard for multiclass AUC
                    evaluation_results[metric] = metric_func(y, y_pred_proba, multi_class="ovr", average="weighted")
                else:
                    # For binary, use probabilities for the positive class (usually column 1)
                    pos_proba = y_pred_proba[:, 1] if y_pred_proba.shape[1] > 1 else y_pred_proba
                    evaluation_results[metric] = metric_func(y, pos_proba)
    
            # 3. Accuracy, Confusion Matrix, and Reports
            else:
                # These don't require the 'average' parameter
                evaluation_results[metric] = metric_func(y, predictions)
    
        except Exception as e:
            logger.error(f"Error calculating metric {metric} for {algo_name}: {e}")
            evaluation_results[metric] = f"Error: {str(e)}"
        
    return evaluation_results
    
    
    
    
    
    














    
    
    

    


    
    
    


    

        

    
    
    
    


































































































































