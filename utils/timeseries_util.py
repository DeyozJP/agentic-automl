from datetime import datetime
from itertools import count

import pandas as pd 
import numpy as np
from dateutil import parser

from sklearn.preprocessing import LabelEncoder, OneHotEncoder,  OrdinalEncoder, Binarizer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


import sys

sys.path.append("..")

from utils import logger_config, util
from models import aggregation_map, models_registry


# def check_if_datetime_is_continuous(date_series: pd.Series, expected_freq: str="D") -> bool:
    # """Check if the datetime series is continuous based on the expected frequency.
    # It returns True if the datetime series is continuous, otherwise it returns False.
    # """
    # date_series = pd.to_datetime(date_series)
    # date_series = pd.to_datetime(date_series,  errors='coerce').dropna().sort_values()
# 
    # if len(date_series) == 0:
        # return False 
# 
    # 
    # Duplicates break continuity
    # if date_series.duplicated().any():
        # print("Duplicate dates found. Datetime series is not continuous.")
        # return False
# 
    # 
    # diffs = date_series.diff().dropna()
    # 
    # expected_delta = pd.Timedelta(1, unit=expected_freq.upper())
    
    
    # return (diffs == expected_delta).all()


# Function to normalize ME, MS

def normalize_freq(freq):
    if freq.upper() is None:
        return None
    
    if freq.upper() in ["MS", "ME"]:
        return "M"
    return freq.upper()




logger = logger_config.setup_logger(name="mlagent")

def check_if_datetime_is_continuous(date_series: pd.Series, expected_freq="D") -> bool:

    # freq = normalize_freq(expected_freq)

    s = pd.to_datetime(date_series, errors="coerce").dropna()

    if s.empty:
        return False

    if s.duplicated().any():
        print("duplicate dates found. Datetime series is not continuous.")
        return False
    
    # print("Inferred frequency:", pd.infer_freq(s))
    # print ("Expected frequency:", expected_freq)


    

    s = s.sort_values()


    expected = pd.date_range(start=s.iloc[0], end=s.iloc[-1], freq=expected_freq)

    return len(s) == len(expected) and (s.values == expected.values).all()

# 

def detect_single_or_multiple_timeseries_original(df: pd.DataFrame, datetime_column: str, series_frequency: str="D") -> dict:
    """Detect if the DataFrame contains single or multiple time series based on the date column.
    """
    
    if datetime_column not in df.columns:
        raise ValueError(f"DateTime column '{datetime_column}' not found in the DataFrame.")
    

    # First drop any na values in date columns to avoid any confusion in counting unique and duplicate dates 
    # and also drop the duplicate rows based on all columns to avoid any confusion in counting unique and duplicate dates. 
    
    df = df.copy()
    df = df.dropna(subset=[datetime_column])
    df = df.drop_duplicates(ignore_index=True)
    
    

    # Convert the datetime column to datetime if it is not
    # df[datetime_column] = pd.to_datetime(df[datetime_column], format="%m/%d/%Y %H:%M:%S", errors='coerce')

    # Case 1 perfect scenario: if only date and target column exist and all dates are unique then it is single time series.
    if len(df.columns) == 2 and not df[datetime_column].duplicated().any():
        # check if the datetime column is continous 
        if check_if_datetime_is_continuous(df[datetime_column], series_frequency):
            return {
                "series_type": "single", 
                "all_dates_unique": True,
                "datetime_continuous": True,
                "message": "Single time series detected (all dates are unique and datetime column is continuous based on the expected frequency).",
                "action": "proceed with time series specific preprocessing and modeling steps."
            }
        else:
            return {
                "series_type": "single", 
                "all_dates_unique": True,
                "datetime_continuous": False,
                "message": f"All dates are unique but the datetime column is not continuous based on the expected frequency {series_frequency}.",
                "action": "consider data agregation and then proceed further preprocessing and modeling steps."
            }
        
    # Case 2: If there no duplicated dates but there are more than 2 columns then it is likely to be single time series with multiple features. 
   
    elif not df[datetime_column].duplicated().any() and len(df.columns) > 2:
        # check if the datetime columns is continous
        if check_if_datetime_is_continuous(df[datetime_column], series_frequency):
            return {
                "series_type": "single", 
                "all_dates_unique": True,
                "datetime_continuous": True,
                "message": f"Single time series with multiple features detected (all dates are unique and datetime column is continuous based on the expected frequency).",
                "action": "proceed with time series specific preprocessing and modeling steps."
            }
        else:

            return {
                "series_type": "single", 
                "all_dates_unique": True,
                "datetime_continuous": False,
                "message": f"All dates are unique but the datetime column is not continuous based on the expected frequency {series_frequency}. Also multiple featrures detected",
                "action": "consider the data aggregation and then proceed further preprocessing and modeling steps."
                }
    
    # Case 3: If there are duplicate dates but only 2 columns then it is likely to be single time series with duplicate rows.
    elif df[datetime_column].duplicated().any() and len(df.columns) == 2:
        return {
            "series_type": "single", 
            "all_dates_unique": False,
            "datetime_continuous": False,
            "message": f"Duplicate dates found but only 2 columns exist. It is single series.",
            "action": "Aggregate duplicate rows and check datetime continuity."
        }

    # Case 4: If there are duplicate dates and also multiple columns then it is likely to be a multiple time series 
    elif df[datetime_column].duplicated().any() and len(df.columns) > 2:
        return{
            "series_type": "multiple", 
            "all_dates_unique": False,
            "datetime_continuous": "needs to check.",
            "message": f"Multiple time series detected (duplicate dates found and more than 2 columns exist).",
            "action": "check feasibility of potential categorical columns for determining multiple series"

        }
    


def detect_single_or_multiple_timeseries(
    df: pd.DataFrame,
    datetime_column: str,
    series_frequency: str
) -> dict:

    if datetime_column not in df.columns:
        raise ValueError(f"{datetime_column} not found in DataFrame.")

    df = df.copy()

    # df = df.dropna(subset=[datetime_column])
    # df = df.drop_duplicates(ignore_index=True)

    df[datetime_column] = pd.to_datetime(df[datetime_column], errors="coerce")
 

    duplicated_dates = df[datetime_column].duplicated().any()



    # Case 1: No duplicate timestamps → single series
    if not duplicated_dates:

        is_continuous = check_if_datetime_is_continuous(
            df[datetime_column],
            series_frequency
        )

        return {
            "series_type": "single",
            "all_dates_unique": True,
            "datetime_continuous": is_continuous,
            "message": "Single time series detected.",
            "action": (
                "Proceed with modeling."
                if is_continuous
                else "Datetime gaps detected. Consider resampling or aggregation."
            )
        }

    # Case 2: Duplicate timestamps exist
    else:

        non_datetime_cols = [c for c in df.columns if c != datetime_column]

        if len(non_datetime_cols) > 1:
            series_type = "multiple"
            message = "Duplicate timestamps detected with additional columns. Likely multiple time series."
            action = "Identify series ID columns and check continuity per group."

        else:
            series_type = "single"
            message = "Duplicate timestamps detected in a single series."
            action = "Aggregate duplicates before modeling."

        return {
            "series_type": series_type,
            "all_dates_unique": False,
            "datetime_continuous": "unknown",
            "message": message,
            "action": action
        }


# Define a function to check the candidate columns for 
# determining multiple series in case of multiple timeseries scenario.

def check_candidate_columns_for_multiple_series(df: pd.DataFrame, datetime_column: str, target_column: str) -> dict:
    """
    Evaluate all categorical columns in the dataframe as potential series ID candidates
    for multiple time series forecasting.
    Returns a dictionary of candidate stats including number of series, 
    observations per series, and a score.
    """
    # Get all categorical columns except date and target
    categorical_columns = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    potential_candidate_columns = [col for col in categorical_columns if col not in [datetime_column, target_column]]

    candidate_columns_stats = {}

    for col in potential_candidate_columns:

        series_counts = df.groupby(col)[datetime_column].count()
        number_of_series = series_counts.shape[0]

        # Skip candidates with too few or too many series
        if number_of_series < 3 or number_of_series > 100:
            continue

        # coverage_ratio = series_counts.mean() / len(df[date_column].unique())

        # Score formula
        score = (
            number_of_series * 2
            + (series_counts.min() / series_counts.max())
            + np.log(series_counts.mean()) 
            # + coverage_ratio
        )

        candidate_columns_stats[col] = {
            "number_of_series": number_of_series,
            "observations_per_series": series_counts.to_dict(),
            "score": score
        }

        # Sort the candidate columns by score in descending order
        # candidate_columns_stats = dict(sorted(candidate_columns_stats.items(), key=lambda item: item[1]['score'], reverse=True))

    # Select best column
    if candidate_columns_stats:
        selected_candidate_column = max(
            candidate_columns_stats,
            key=lambda x: candidate_columns_stats[x]["score"]
        )
    else:
        selected_candidate_column = None


    return candidate_columns_stats, selected_candidate_column






# def select_best_series_column(df, date_col):
# 
    # candidates = [
        # col for col in df.select_dtypes(include=["object", "string", "category"])
        # if col != date_col
    # ]
# 
    # len_of_date = df[date_col].nunique()
# 
    # stats = []
# 
    # for col in candidates:
# 
        # counts = df.groupby(col)[date_col].count()
# 
        # n_series = counts.shape[0]
        # min_obs = counts.min()
        # max_obs = counts.max()
        # mean_obs = counts.mean()
# 
        # balance = min_obs / max_obs
        # coverage_ratio = mean_obs / len_of_date
# 
        # if n_series < 3 or n_series > 100:
            # continue
# 
# 
        # stats.append({
            # "column": col,
            # "n_series": n_series,
            # "balance": balance,
            # "coverage": coverage_ratio
        # })
# 
    # if not stats:
        # return []
# 
    # max_series = max(s["n_series"] for s in stats)
# 
    # results = []
# 
    # for s in stats:
# 
        # series_score = s["n_series"] / max_series
# 
        # score = (
            # 2 * series_score +
            # np.log(s["mean_obs"]) +
            # s["balance"] +
            # s["coverage"]
        # )
# 
        # results.append((s["column"], score))
# 
    # results.sort(key=lambda x: x[1], reverse=True)
# 
    # return results
# 






# def parse_mixed_date(x):
    # if pd.isna(x):
        # return pd.NaT
    # try:
        # return parser.parse(str(x), dayfirst=False, yearfirst=False)
    # except:
        # return pd.NaT

import pandas as pd

def get_inferred_frequency(df, datetime_column):
    """
    Infers frequency by finding the most common time delta.
    Falls back to pd.infer_freq if the data is perfect.
    """
    # 1. Ensure sorted datetime
    temp_series = pd.to_datetime(df[datetime_column], dayfirst=True, errors='coerce').sort_values()
    temp_series = temp_series.dropna()

    if len(temp_series) < 2:
        return None

    # 2. Try standard pandas inference first
    inferred = pd.infer_freq(temp_series)
    if inferred:
        return inferred

    # 3. Fallback: Calculate the most frequent time delta (Mode)
    deltas = temp_series.diff().dropna()
    most_common_delta = deltas.mode()[0]
    
    # 4. Convert delta to Pandas Offset Alias
    # This converts things like '0 days 01:00:00' to 'h'
    try:
        # to_offset handles the conversion to standard strings like 'H', 'D', 'min'
        freq_alias = pd.tseries.frequencies.to_offset(most_common_delta).get_abbreviation()
        return freq_alias
    except:
        # Manual mapping for common frequencies if to_offset fails
        seconds = most_common_delta.total_seconds()
        if seconds == 3600: return 'H'
        if seconds == 86400: return 'D'
        if seconds == 60: return 'T'
        if seconds == 900: return '15T'
        
    return None


# freq = get_robust_frequency(df, 'StartDate')
# print(f"Inferred Frequency: {freq}")

def preprocess_single_exogenous_timeseries(
        df: pd.DataFrame, 
        datetime_column: str, 
        target_column: str,  
        series_frequency: str):
    """

    Preprocess a single time series dataset with exogenous variables.

    Steps:
    1. Convert datetime column
    2. Handle missing values
    3. Encode categorical variables
    4. Resample and aggregate
    5. Remove incomplete periods
    """
    logger.info("Starting preprocessing of single time series with exogenous variables.")

    df = df.copy()
    print("first 24 row of data before preprocessing (date parsing):")
    print(df.head(25))
    df[datetime_column]  = pd.to_datetime(df[datetime_column], errors="coerce")



    # Convert datetime column--------------------------------------
    # df[datetime_column] = pd.to_datetime(df[datetime_column], errors="coerce")
    df = df.dropna(subset=[datetime_column])
    # 
    df = df.sort_values(by=datetime_column)
    print(f"fist 25 rows after date parsing but before aggregation:")
    print(df.head(25))

    data_freq = pd.infer_freq(df[datetime_column])
    print(f"Inferred frequency using pandas infer_freq: {data_freq}")
    if data_freq is None:
        data_freq = get_inferred_frequency(df, datetime_column)
        logger.warning(f"Could not infer frequency using standard methods. Inferred frequency based on most common time delta: {data_freq}")
   

    # Handle missig values in target----------------------
    if df[target_column].isnull().any():
        df[target_column] = df[target_column].ffill()
        logger.info(f"Missing values in the target variable '{target_column}' have been filled using forward fill method.")
    
    # Detect feature types----------------------------------
    numerical_cols = [col for col in df.select_dtypes(include=["number"]).columns if col not in [target_column, datetime_column]]
    categorical_cols = [col for col in df.select_dtypes(include=["object", "category", "string"]).columns if col not in [target_column, datetime_column]]
    
    # Check and impute missing values 
    if df[numerical_cols].isnull().any().any(): 
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())

        logger.info(f"Missing values in numerical columns {numerical_cols} have been filled using median.") 

    if df[categorical_cols].isnull().any().any():
        for col in categorical_cols:
            mode_value = df[col].mode().iloc[0]
            df[col] = df[col].fillna(mode_value.iloc[0] if not mode_value.empty else "unknown")

        logger.info(f"Missing values in categorical columns {categorical_cols} have been filled using mode.") 

    # Because we need to aggregate the data we also need to aggregate the exogenous variables. 
    # Use mean for numerical features
    # Use label encoding for the binary categorical variables and then use mean for the aggregation. 
    # Use mode for categotical variables > 3 unique values

            
    le = LabelEncoder()
    binary_cols = [col for col in categorical_cols if df[col].nunique()==2]
    for col in binary_cols:
        df[col] = le.fit_transform(df[col])
        logger.info(f"Binary categorical column '{col}' has been label encoded.")

    # Categorical columns 
    categorical_cols = [col for col in categorical_cols if col not in binary_cols]

    # df = df.set_index(datetime_column)

    # Now resample the data to the frequency specified and by aggregating using specified aggregation functionn
    # forecast_vaiable - use aggregation map 
    # for numerical features use mean
    agg_dict = {}
    
    for num_col in numerical_cols + binary_cols:
        agg_dict[num_col] = "mean"
    
    for cat_col in categorical_cols:
        agg_dict[cat_col] = lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"

    # Target aggregation 
    agg_dict[target_column] = aggregation_map.AGGREGATION_MAP.get(target_column.lower(), "sum")


    # Resample 
    if data_freq is not None and data_freq.upper() != series_frequency.upper():
        logger.warning(f"Inferred data frequency ({data_freq}) does not match the specified series frequency ({series_frequency}). Resampling will be performed which may lead to data loss or duplication.")
    # 
    # Ensure datetime continuity before resampling
    # df = df.set_index(datetime_column).asfreq(series_frequency)

        # Resample and aggregate
        df_resampled = df.resample(series_frequency, on=datetime_column).agg(
            {**agg_dict, 
            datetime_column: "count"}
            )
        print("Shape of df after resampling and aggregation:", df_resampled.shape)
        print("resampled_df head after resampling and aggregation:")
        print(df_resampled.head(20))
        print("Num of na values in remsampled df:", df_resampled.isna().sum())

        # Remove incomplete periods 
        expected = aggregation_map.EXPECTED_COUNTS.get(series_frequency.upper())
        print(f"Expected count for frequency {series_frequency}: {expected}")

        if expected:
            df_resampled = df_resampled[df_resampled[datetime_column] >= expected] 
            print(f"Shape of df after removing incomplete periods (count < {expected}):", df_resampled.shape)

        # Remove the helper column 
        df_resampled = df_resampled.drop(columns=[datetime_column])

        # Remove any remaining missing values after resampling
        # df_resampled = df_resampled.dropna()

        df_resampled = df_resampled.reset_index()
    else:
        df_resampled = df




    # print("first 25 rows after resampling and aggregation:")
    # print(df_resampled.head(25))

  
    return df_resampled
   
   
   
   
   
   
   



def find_cutoff_date(df: pd.DataFrame, datetime_column: str, horizon=7, series_frequency="D") -> tuple:
    """
    Find the cutoff date for splitting the dataset into training and testing sets.
    The cutoff date is the last date in the dataset minus the horizon.
    """
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_column]):
        df[datetime_column] = pd.to_datetime(df[datetime_column])

    last_date = df[datetime_column].max()
    min_date = df[datetime_column].min()

    # Calculate the time delta based on the horizon and series frequency
    time_delta = aggregation_map.FREQ_MAP.get(series_frequency.upper(), lambda h: pd.Timedelta(days=h))(horizon)
  
    cutoff_date = last_date - time_delta

    return cutoff_date, time_delta, min_date





# def calculate_rolling_dates(
    # test_cutoff_date: str | datetime,
    # horizon: int=7, 
    # n_folds: int=5, 
    # series_frequency: str= "D"
    # ) -> list:
    # """ 
    # Generates the rolling dates for walk forward validation
# 
    # Arguments:
    # - test_cutoff_date: str: The date used to determine the cutoff for the test set.
    # - horizon: The number of days in the future to predict.
    # - n_folds: The number of folds for cross-validation.
    # - series_frequency: The frequency of the time series data (e.g., "D" for daily, "W" for weekly).
# 
    # Returns:
    # - rolling_dates: pd.DatetimeIndex: The rolling dates for walk forward validation.
    # """
    # Calculate the rolling dates for walk forward validation
    # try:
        # if isinstance(test_cutoff_date, str):
            # test_cutoff_date = pd.to_datetime(test_cutoff_date)
    # except Exception as e:
        # logger.error(f"Error converting test_cutoff_date to datetime while calulating rolling dates: {e}")
        # raise ValueError(f"Invalid test_cutoff_date: {test_cutoff_date}. Please provide a valid date string or datetime object.")
    # 
    # Calculate the time delta based on the horizon and series frequency
    # time_delta = aggregation_map.FREQ_MAP.get(series_frequency.upper(), lambda h: pd.Timedelta(days=h))(horizon)
# 
    # last_train_date = test_cutoff_date - time_delta
# 
    # Generate rolling folds 
    # rolling_dates = [
        # last_train_date - i * time_delta for i in reversed(range(n_folds))]
# 
# 
    # return rolling_dates


    # 

def calculate_rolling_dates(
    test_cutoff_date: str | datetime,
    min_data_date: datetime, # Add this argument
    horizon: int=7, 
    n_folds: int=5, 
    series_frequency: str= "D"
    ) -> list:
    
    if isinstance(test_cutoff_date, str):
        test_cutoff_date = pd.to_datetime(test_cutoff_date)



    time_delta = aggregation_map.FREQ_MAP.get(series_frequency.upper(), lambda h: pd.Timedelta(days=h))(horizon)
    last_train_date = test_cutoff_date - time_delta

    # Generate potential dates
    potential_dates = [last_train_date - i * time_delta for i in reversed(range(n_folds))]

    # FILTER: Only keep dates where we have at least SOME training data
    # Ideally, keep dates where (date - min_data_date) >= some_min_training_buffer
    rolling_dates = [d for d in potential_dates if d >= min_data_date]

    if not rolling_dates:
        logger.warning("No valid rolling folds found within data range. Reducing n_folds.")
        # Optional: return at least the last_train_date if it's valid
        if last_train_date >= min_data_date:
            return [last_train_date]

    return rolling_dates


def split_timeseries_data(
        df: pd.DataFrame, 
        datetime_column: str, 
        horizon=7,
        series_frequency="D"):
    """
    Split the time series dataset into training and testing sets based on the cutoff date.
    The last 'horizon' number of observations will be used as the test set.
    """
    # Calculate the cutoff date 
    cutoff_date, time_delta, min_date = find_cutoff_date(
        df, 
        datetime_column, 
        horizon,
        series_frequency)  

    
    # Calculate the rolling dates 
    rolling_dates = calculate_rolling_dates(
        cutoff_date, 
        min_date,
        horizon, 
        n_folds=5, 
        series_frequency=series_frequency)
    
    
    # Test set
    test_df = df[df[datetime_column] > cutoff_date]

    # Train and Validation sets for each fold
    train_val_df = df[df[datetime_column] <= cutoff_date]

    return train_val_df, test_df, cutoff_date, time_delta, rolling_dates

def create_lag_features(
    df: pd.DataFrame, 
    datetime_column: str,
    lags: list | int,
    target_column: str,
    group_column_id: list=None) -> pd.DataFrame:

    df = df.copy()

    if isinstance(lags, int): 
        lags = [lag]

    for lag in lags:
        if group_column_id:
            df[f'{target_column}_lag_{lag}'] = df.groupby(group_column_id)[target_column].shift(lag)
            df = df.sort_values(by=group_column_id + [datetime_column])
        else:
            df[f"{target_column}_lag_{lag}"] = df[target_column].shift(lag)

    return df


def create_temporal_features(
        df: pd.DataFrame,
        datetime_column: str,
        series_frequency="D" 
        ) -> pd.DataFrame: 
    
    df = df.copy()

    # Extract temporal featurs from the date col
    df[datetime_column] = pd.to_datetime(df[datetime_column])

    if series_frequency.upper() == "H":
        df['hour_sin'] = np.sin(2 * np.pi * df[datetime_column].dt.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df[datetime_column].dt.hour / 24)

    if series_frequency in ["D", "H"]:
        df['day_of_week'] = df[datetime_column].dt.dayofweek
        df['day_of_month'] = df[datetime_column].dt.day
    df['week_of_year'] = df[datetime_column].dt.isocalendar().week
    df['month'] = df[datetime_column].dt.month
    df['quarter'] = df[datetime_column].dt.quarter
    df['year'] = df[datetime_column].dt.year

    return df

def create_rolling_window_features(
        df: pd.DataFrame, 
        datetime_column: str, 
        target_column: str,
        group_column_id: str = None,
        series_frequency: str="D") -> pd.DataFrame:
    
    df = df.copy()

    df[datetime_column] = pd.to_datetime(df[datetime_column])

    window_sizes = aggregation_map.ROLLING_MAP.get(series_frequency.upper(), [3, 7, 14])
    # filter the windowsize based on the length of the data 
    window_sizes = [window for window in window_sizes if window < len(df)]
    # Fallback: If data is tiny (e.g., 4 rows), use a window of 2
    if len(df) < 5:
        window_sizes = [2]
    print(f"Using rolling window sizes: {window_sizes} for series frequency {series_frequency} and data length {len(df)}.")

    # If the series is at daily or hourly frequency then we can create rolling window features based on day of week or hour of day.
    # if series_frequency == "H":
        # window_sizes = [24, 168]  # 1 day and 1 week
    # elif series_frequency == "D":
        # window_sizes = [3, 7, 14, 30]  # 3, days, 1 week, 2 weeks, and 1 month
    # elif series_frequency == "W":
        #  window_sizes = [3, 7, 14]  # 3 weeks, 1 week, and 2 weeks
    # elif series_frequency == "M":
            # window_sizes = [3, 6, 12]  # 3 months, 6 months, and 1 year
    #    
    for window in window_sizes:
        if group_column_id:
            df[f'rolling_mean_{window}'] = df.groupby(group_column_id)[target_column].transform(lambda x: x.shift(1).rolling(window=window).mean())
            df[f'rolling_std_{window}'] = df.groupby(group_column_id)[target_column].transform(lambda x: x.shift(1).rolling(window=window).std())
        else:
            df[f'rolling_mean_{window}'] = df[target_column].shift(1).rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df[target_column].shift(1).rolling(window=window).std()
    df = df.fillna(0)

    return df











def create_lag_and_rolling_features_from_history(
        history_df: pd.DataFrame,
        datetime_column,
        target_column: str,
        series_frequency: str,
        lags:list,
        window_sizes:list
        ):
    
    history_df = history_df.sort_values(by=datetime_column)

    # get lags value from map.
    # lags = aggregation_map.LAG_MAP.get(series_frequency.upper(), [1,2,3])

    # Get the rolling window sizes from the map 
    # window_sizes = aggregation_map.ROLLING_MAP.get(series_frequency.upper(), [3, 7, 14])
# 
    row = {}

    # Create a lag features 
    for lag in lags:
        if len(history_df) >= lag:
            row[f"{target_column}_lag_{lag}"] = history_df[target_column].iloc[-lag]
        else:
            row[f"{target_column}_lag_{lag}"] = np.nan
    
    # Create rolling window features 
    for window in window_sizes:
        if len(history_df) >= window:
            row[f'rolling_mean_{window}'] = history_df[target_column].tail(window).mean()
            row[f'rolling_std_{window}'] = history_df[target_column].tail(window).std()
        else:
            row[f'rolling_mean_{window}'] = np.nan
            row[f'rolling_std_{window}'] = np.nan
        
    
    return row



def encoding_transformer(onehot_cols, ordinal_cols, binary_cols, X_train):
    transformers = []
    if onehot_cols:
        transformers.append(("onehot", OneHotEncoder(handle_unknown='ignore', drop="if_binary", sparse_output=False, dtype=np.int32), onehot_cols))
    if ordinal_cols:
        transformers.append(("ordinal", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.int32), ordinal_cols))
    if binary_cols:
        transformers.append(("binary", OrdinalEncoder(dtype=np.int32), binary_cols))
    # if label_cols:
        # transformers.append(("label", LabelEncoder(), label_cols))
    if transformers:
        ct = ColumnTransformer(transformers=transformers, remainder='passthrough')
        ct.set_output(transform="pandas")  # Ensure output is a DataFrame with proper column names
        # X_train_enc_array = ct.fit_transform(X_train)
        #------ We can directly get the DataFrame output from ColumnTransformer without needing to manually create it from the array and feature names. 
        # This way we also avoid issues with column name handling and ordering that can arise when manually constructing the DataFrame from the array output. By setting ct.set_output(transform="pandas"), the output of fit_transform and transf
        try:
            X_train_enc = ct.fit_transform(X_train)
            X_train_enc.columns = X_train_enc.columns.str.replace("remainder__", "", regex=False)

            return X_train_enc, ct
        
        except Exception as e:
            logger.error(f"Error applying ColumnTransformer encoding: {e}.")
            raise ValueError(f"Error applying ColumnTransformer encoding: {e}. Please check the input data and transformer configuration.")
        
    else:
        return X_train.copy(), None
            
            
            
            
            
            
            
            
       
       
       
       
            
            
    
    

def simple_recursive_forecasting_pipeline(
        train_val_df: pd.DataFrame,
        rolling_dates: list,
        datetime_column: str,
        series_frequency: str,
        target_column: str,
        horizon: int = 7
        ):

        delta = aggregation_map.FREQ_MAP.get(series_frequency.upper())


        train_val_df = train_val_df.copy()

        # One hot encoding of the categorical features by unique values less or equal than 20
        cols_to_ohe = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                       if train_val_df[col].nunique() <= 20 and col != datetime_column]
        
        binary_cols = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                       if train_val_df[col].nunique() == 2 and col != datetime_column]  
        
        high_cardinality_cols = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                                if train_val_df[col].nunique() > 20 and col != datetime_column]
        
        all_dates = {}
        for origin_date in rolling_dates:
            logger.info(f"Preparing data and configuring setup for origin date: {origin_date} and validation on next {delta(horizon)} period")

            training_set  = train_val_df[train_val_df[datetime_column] <= origin_date]

            validation_set = train_val_df[
                (train_val_df[datetime_column] > origin_date) & 
                (train_val_df[datetime_column] <= origin_date + delta(horizon))]
            
            

            #================Create features for the training set===============================

    
            # --------------------Create a lag features--------------------------------------
            num_rows = len(training_set)
            default_lags = aggregation_map.LAG_MAP.get(series_frequency.upper(), [1,2,3])
            default_windows = aggregation_map.ROLLING_MAP.get(series_frequency.upper(), [3, 7, 14])

            lags = [lag for lag in default_lags if lag < (num_rows - 1)]
            logger.info(f"Using lags: {lags} for training set with {num_rows} rows.")

            window_sizes = [window for window in default_windows if window < num_rows]
            logger.info(f"Using rolling window sizes: {window_sizes} for training set with {num_rows} rows.")
            if not window_sizes:
                window_sizes = [2] # Fallback to a minimum window if possible


            training_set_lags = create_lag_features(
                training_set, 
                datetime_column=datetime_column, 
                lags=lags, 
                target_column=target_column,
            
            )

            # ---------------------Create temporal features------------------------
            training_set_tf = create_temporal_features(
                training_set_lags, 
                datetime_column=datetime_column, 
                series_frequency=series_frequency)

            #---------------------Create a moving averages features---------------------
            training_set_fe = create_rolling_window_features(
                training_set_tf, 
                datetime_column=datetime_column, 
                target_column=target_column,
                series_frequency=series_frequency,
             
            )

            # One hot and binary encoding 
            if cols_to_ohe or binary_cols:
                training_set_enc, CT = encoding_transformer(onehot_cols=cols_to_ohe, 
                                            ordinal_cols=None, 
                                            binary_cols=binary_cols, 
                                            X_train=training_set_fe)
            else:
                training_set_enc = training_set_fe.copy()
                
            # Frequency encoding for high cardinality categorical features
            if high_cardinality_cols:
                freq_maps = {} # reference to store the frequency maps 
                for col in high_cardinality_cols:
                    training_set_enc, fmap = util.frequency_encoding(training_set_enc, col)
                    freq_maps[col] = fmap
            
            
                

            training_set_enc.dropna(inplace=True)
            
            # Drop the datetime column from the training set features as it is not needed for modeling and also to avoid any potential data leakage issues.
    
            X_train = training_set_enc.drop(columns=[target_column, datetime_column])
            print(f"X_train data: {X_train.head()}")
            y_train = training_set_enc[target_column]


            #===========================Recursive Forecasting on validation set===========================================

            #===============Train the model once and Prepare the validation date, Predict and Evaluate the molde recursively====================

            #-----------Initialize the model----------------

            models = models_registry.forecasting_models

            #--------------------------------train the models and store in the mopdels dictionary---------------------

            # keep the actual target value for the evaluation later
            actual = validation_set[target_column].values 

            all_models = {}
            for model_name, ModelClass in models.items():
                model_performance = {}
                model = ModelClass()
                fitted_model = model.fit(X_train, y_train)

                print(model_name, "model trained successfully.")

                score = r2_score(y_train, fitted_model.predict(X_train))
                print(f"R2score: {score}")

                history = training_set_enc.copy()

                predictions = []
                for step in range(1, horizon + 1):
                
                    prediction_date = origin_date + delta(step) 

                    #-----------Create lags and rolling windows feature from history----------------------
                    history_features = create_lag_and_rolling_features_from_history(
                        history_df=history,
                        datetime_column=datetime_column,
                        target_column=target_column,
                        series_frequency=series_frequency,
                        lags=lags,
                        window_sizes=window_sizes
                    )

                    # Filter the validation set for the current prediction date
                    base_features = validation_set[validation_set[datetime_column] == prediction_date]
                
                    # Concatenate the base features with the history features to create the  final feature set for prediction
                    validation_row = pd.concat(
                        [
                            base_features.reset_index(drop=True), 
                            pd.DataFrame([history_features]).reset_index(drop=True)
                            ], axis=1
                            )
            
                    #-------Create temporal features for the validation row---------------------
                    validation_row = create_temporal_features(
                        validation_row, 
                        datetime_column=datetime_column, 
                        series_frequency=series_frequency)
                    

                    logger.info(f"Validation row for prediction date {prediction_date} after creating temporal features:\n {validation_row}")
                                        # 
                
                    #------------One hot encoding, frequency encoding and create temporal features-------------------------
                    if cols_to_ohe or binary_cols:
                        validation_row_enc = CT.transform(validation_row)
                        validation_row_enc.columns = validation_row_enc.columns.str.replace("remainder__", "", regex=False)
                    else:
                        validation_row_enc = validation_row.copy()

                    if high_cardinality_cols:
                        for col in high_cardinality_cols:
                            validation_row_enc[col] = validation_row_enc[col].map(freq_maps[col]).fillna(-1)
                            # drop the original categorical column after encoding to avoid any potential data leakage issues and also to avoid any issues with the model training and prediction.
                            validation_row_enc = validation_row_enc.drop(columns=[col])
                    
                  
                    # Create X_val for the current_step validation set 
                    X_val_current = validation_row_enc.drop(columns=[target_column, datetime_column])
                    X_val_current = X_val_current.reindex(columns=X_train.columns, fill_value=0) # Column order must match


                    #==================Predict using each trained model and evaluate the prediction===================
                    print(f"validation data: {X_val_current.isna().sum()}")
                    y_pred_current = fitted_model.predict(X_val_current)

                    X_val_current[target_column] = y_pred_current

                    # logger.info(f"Prediction for {model_name} on date {prediction_date} is:\n {X_val_current}") # complete one step
                    
                    predictions.append(X_val_current)

                    # Update the history
                    history = pd.concat([history, X_val_current], axis=0)

               
                all_predictions = pd.concat(predictions, axis=0) # all steps 

                predicted = all_predictions[target_column].values
              

                mae = mean_absolute_error(actual, predicted)
                rmse = mean_squared_error(actual, predicted)

                model_performance[model_name] = {
                    "training_r2": score,
                    "validation_mae": mae,
                    "validation_rmse": rmse,
                    "validation_r2": r2_score(actual, predicted)    
                }
                all_models[model_name] = model_performance
            
            all_dates[str(origin_date)] = all_models
            



                    
        return all_dates





def simple_recursive_forecasting_final(
        train_val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        datetime_column: str,
        series_frequency: str,
        target_column: str,
        model: str,
        horizon: int = 7):

        delta = aggregation_map.FREQ_MAP.get(series_frequency.upper())
        origin_date= train_val_df[datetime_column].max()


        train_df = train_val_df.copy()


        # One hot encoding of the categorical features by unique values less or equal than 20
        cols_to_ohe = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                       if train_val_df[col].nunique() <= 20 and col != datetime_column]
        
        binary_cols = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                       if train_val_df[col].nunique() == 2 and col != datetime_column]  
        
        high_cardinality_cols = [col for col in train_val_df.select_dtypes(include=["object", "category", "string"]).columns 
                                if train_val_df[col].nunique() > 20 and col != datetime_column]
        
       
        #================Create features for the training set===============================
    
        # --------------------Create a lag features--------------------------------------
        num_rows = len(train_df)
        default_lags = aggregation_map.LAG_MAP.get(series_frequency.upper(), [1,2,3])
        default_windows = aggregation_map.ROLLING_MAP.get(series_frequency.upper(), [3, 7, 14]) 


        lags = [lag for lag in default_lags if lag < (num_rows - 1)]
        logger.info(f"Using lags: {lags} for training set with {num_rows} rows.")

        window_sizes = [window for window in default_windows if window < num_rows]
        logger.info(f"Using rolling window sizes: {window_sizes} for training set with {num_rows} rows.")

        if not window_sizes:
            window_sizes = [2] # Fallback to a minimum window if possible
        

        training_set_lags = create_lag_features(
            train_df, 
            datetime_column=datetime_column, 
            lags=lags, 
            target_column=target_column,
        
        )

        # ---------------------Create temporal features------------------------
        training_set_tf = create_temporal_features(
            training_set_lags, 
            datetime_column=datetime_column, 
            series_frequency=series_frequency)


        #---------------------Create a moving averages features---------------------
        training_set_fe = create_rolling_window_features(
            training_set_tf, 
            datetime_column=datetime_column, 
            target_column=target_column,
            series_frequency=series_frequency,
            
        )

        # One hot and binary encoding 
        if cols_to_ohe or binary_cols:
            training_set_enc, CT = encoding_transformer(onehot_cols=cols_to_ohe, 
                                        ordinal_cols=None, 
                                        binary_cols=binary_cols, 
                                        X_train=training_set_fe)
        else:
            training_set_enc = training_set_fe.copy()
            
        # Frequency encoding for high cardinality categorical features
        if high_cardinality_cols:
            freq_maps = {} # reference to store the frequency maps 
            for col in high_cardinality_cols:
                training_set_enc, fmap = util.frequency_encoding(training_set_enc, col)
                freq_maps[col] = fmap
        
    
        training_set_enc.dropna(inplace=True)
        
        # Drop the datetime column from the training set features as it is not needed for modeling and also to avoid any potential dat
        X_train = training_set_enc.drop(columns=[target_column, datetime_column])
        y_train = training_set_enc[target_column]


        #===========================Recursive Forecasting on validation set===========================================

        #===============Train the model once and Prepare the validation date, Predict and Evaluate the molde recursively==============


        #-----------Initialize the model----------------


        model_class = models_registry.models.get(model, "RandomForestRegressor")  # Default to RandomForestRegressor if model not found

        # Initilize the model 
        model = model_class()
        
        
        #--------------------------------train the models and store in the mopdels dictionary---------------------


        # keep the actual target value for the evaluation later
        actual = test_df[target_column].values 

        fitted_model = model.fit(X_train, y_train)
        print(f"{model}: model trained successfully.")


        score = r2_score(y_train, fitted_model.predict(X_train))
        print(f"R2score: {score}")


        history = training_set_enc.copy()

        predictions = []
        for step in range(1, horizon + 1):
            prediction_date =  origin_date + delta(step) 


            #-----------Create lags and rolling windows feature from history----------------------
            history_features = create_lag_and_rolling_features_from_history(
                history_df=history,
                datetime_column=datetime_column,
                target_column=target_column,
                series_frequency=series_frequency,
                lags=lags,
                window_sizes=window_sizes
            )

            # Filter the validation set for the current prediction date
            base_features = test_df[test_df[datetime_column] == prediction_date]
                
            # Concatenate the base features with the history features to create the  final feature set for prediction
            validation_row = pd.concat(
                [
                    base_features.reset_index(drop=True), 
                    pd.DataFrame([history_features]).reset_index(drop=True)
                    ], axis=1
                                )
            
            #-------Create temporal features for the validation row---------------------
            validation_row = create_temporal_features(
                validation_row, 
                datetime_column=datetime_column, 
                series_frequency=series_frequency)

            logger.info(f"Validation row for prediction date {prediction_date} after creating temporal features:\n {validation_row}")
                            
                
            #------------One hot encoding, frequency encoding and create temporal features-------------------------
            if cols_to_ohe or binary_cols:
                validation_row_enc = CT.transform(validation_row)
                validation_row_enc.columns = validation_row_enc.columns.str.replace("remainder__", "", regex=False)
            else:
                validation_row_enc = validation_row.copy()


            if high_cardinality_cols:
                for col in high_cardinality_cols:
                    validation_row_enc[col] = validation_row_enc[col].map(freq_maps[col]).fillna(-1)
                    # drop the original categorical column after encoding to avoid any potential data leakage issues and also to a
                    validation_row_enc = validation_row_enc.drop(columns=[col])
            
                    
            # Create X_val for the current_step validation set 
            X_val_current = validation_row_enc.drop(columns=[target_column, datetime_column])
            X_val_current = X_val_current.reindex(columns=X_train.columns, fill_value=0) # Column order must match



            #==================Predict using each trained model and evaluate the prediction===================
            
            y_pred_current = fitted_model.predict(X_val_current)


            X_val_current[target_column] = y_pred_current


            # logger.info(f"Prediction for {model_name} on date {prediction_date} is:\n {X_val_current}") # complete one step
            
            predictions.append(X_val_current)


            # Update the history
            history = pd.concat([history, X_val_current], axis=0)


        
        all_predictions = pd.concat(predictions, axis=0) # all steps 


        predicted = all_predictions[target_column].values
        


        mae = mean_absolute_error(actual, predicted)
        rmse = mean_squared_error(actual, predicted)

        final_model_forecast_metrics= {
            "training_r2": score,
            "validation_mae": mae,
            "validation_rmse": rmse,
            "validation_r2": r2_score(actual, predicted)    
        }
         
         
         
        return final_model_forecast_metrics

















 
 

 
 
 
 
 
 
 

 

 
 
 
 
 
 
 
 

 
 
 

 

    
 

    

   
 

        

 
 
 


 

 
















































































































# 
        # 

            
            
            
            













    
if __name__ == "__main__":
    # Example usage
    # FILEPATH = r"D:\AzureML\AzureML2026\Sales Forecasting\data\sales_dataset.csv"
    # FILEPATH = r"D:\AzureML\AzureML2026\006_automl_forecasting\mltable_data_asset-06\retail_store_inventory.csv"
    # FILEPATH = r"D:\Synergistic IT\DS with Sourab\Data\shampoo_sales.csv"
    FILEPATH = r"D:\Synergistic IT\DS with Sourab\Data\shampoo_sales - Copy.csv"
    # FILEPATH = r"D:\Projects\ML Agents\data\Electric_Production.csv"
    # FILEPATH = r"D:\Projects\ML Agents\data\shampoo_sales - Copy.csv"

    # FILEPATH = r"D:\Projects\ML Agents\data\reversed_micro_emini_nasdaq_historical.csv"
    # FILEPATH = r"D:\Projects\ML Agents\data\daily-total-female-births-CA.csv"
    # FILEPATH = r"D:\Projects\ML Agents\data\power_usage_2016_to_2020.csv\power_usage_2016_to_2020.csv"
#    
    df = pd.read_csv(FILEPATH)
    print(df.head())
    series_frequency = "MS"

    datetime_column = "Month"
    target_column = "Sales"

    # infer_freq = pd.infer_freq(pd.to_datetime(df[datetime_column]))
    # print("Inferred frequency:", infer_freq)

    is_date_continous = check_if_datetime_is_continuous(df[datetime_column], expected_freq=series_frequency)

    print("Is datetime continuous?", is_date_continous)

    # df[datetime_column] = pd.to_datetime(df[datetime_column])
    # print(pd.infer_freq(df[datetime_column]))

#   
    result = detect_single_or_multiple_timeseries(
        df, 
        datetime_column=datetime_column, 
        series_frequency=series_frequency)


    print(result)
    print ("--"*40)

    #---Resample---

    df = preprocess_single_exogenous_timeseries(
        df,
        datetime_column=datetime_column,
        target_column=target_column,
        series_frequency=series_frequency
    )
    print(f"data after preprocessing: {df.head(20)}")

    # candidate_columns, column = check_candidate_columns_for_multiple_series(df, datetime_column=datetime_column, target_column="Units Sold")
    # 
    # for col, stats in candidate_columns.items():
        # print(f"Candidate Column: {col}\n")
        # print(f"Number of Series: {stats['number_of_series']}\n")
        # print(f"Observations per Series: {stats['observations_per_series']}\n\n")
        # print(f"Score: {stats['score']}\n")
# 
    # candidate_col, col = select_best_series_column(df, date_col="date")
    # print("selected column:", column)


    
    # df = preprocess_single_exogenous_timeseries(
        # df,
        # datetime_column=datetime_column,
        # target_column=target_column,
        # series_frequency=series_frequency
    # )
    # print(df.head())

 

    # cutoff_date, time_delta =  find_cutoff_date(df, datetime_column=datetime_column, horizon=7, series_frequency=series_frequency)
    # print("Cutoff date for train-test split:", cutoff_date)


    # rolling_dates= calculate_rolling_dates(
        # test_cutoff_date=cutoff_date, 
        # horizon=7, 
        # n_folds=5,
        # series_frequency=series_frequency)
    # 
    # print("Rolling Dates for Walk Forward Validation:\n",rolling_dates) 
    # 
    # 
    train_val_df, test_df, cutoff_date, time_delta, rolling_dates = split_timeseries_data(
        df, datetime_column, horizon=7, series_frequency=series_frequency)
    
    print(f'Shape of train_val_df: {train_val_df.shape}')
    print(f'Shape of test_df: {test_df.shape}')
    print(f'Cutoff date: {cutoff_date}')
    print(f"Time delta for horizon: {time_delta}")
    print(f'Rolling dates: {rolling_dates}')


    # df = create_lag_features(df, datetime_column=datetime_column, lags=[1,2], target_column="Sales")
    # df = create_temporal_features(df, datetime_column=datetime_column, series_frequency=sales_frequency)   

    # df = create_rolling_window_features(df, datetime_column=datetime_column, target_column="Sales", series_frequency=sales_frequency)
    # print(df.columns)
    # print(df.head(40))

    predictions = simple_recursive_forecasting_pipeline(
        train_val_df=train_val_df,
        rolling_dates=rolling_dates,
        datetime_column=datetime_column,
        series_frequency=series_frequency,
        target_column=target_column,
        horizon=7
    )

    for timestamp, model_results in predictions.items():
        print(f"Origin Date: {timestamp}")
        for model_name, performance in model_results.items():
            print(f"Model: {model_name}")
            for metric, value in performance.items():
                print(f"{metric}: {value}")
            print("\n")



    # 
# features_history = create_lag_and_rolling_features_from_history(
    # fe_df,
    # datetime_column=datetime_column,
    # target_column="Sales",
    # series_frequency=series_frequency
# )
# 
# print(f"features_history: {features_history}")
# 
# 
# 

# temp_fe = create_temporal_features(test_df, datetime_column=datetime_column, series_frequency=series_frequency)
# print(temp_fe.head())

# print(df.columns.tolist())
# df, _ = encoding_transformer(onehot_cols=["Weather"], ordinal_cols=None,  binary_cols=['Promotion'], X_train=df)
# print(df.head())

#
# result = get_inferred_frequency(df, "Month")
# print (f"Inferred frequency of the datetime column: {result}")    
# 
# 







    
    
    
    

    
    






