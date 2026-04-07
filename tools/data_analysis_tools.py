import sys

import pandas as pd
import numpy as np
from langchain.tools import tool
sys.path.append("..")  # Add the parent directory to the system path
from utils import util 

def get_basic_data_stats(df: pd.DataFrame) -> dict:
    """Get basic information of the DataFrame.
    It returns a dictionary containing number of rows, number of columns, column names, dataframe head and
    data types. 
    """
    return {
        "num_rows": df.shape[0],
        "num_columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "head": df.head().to_dict(),
        "data_types": df.dtypes.apply(lambda x: x.name).to_dict(),  
    }

def get_uniqueness_stats(df: pd.DataFrame) -> dict:
    """Get uniqueness statistics of the DataFrame.
    It returns a dictionary containing number of unique values in each column and percentage of unique values in each column.
    """
    return {
        "Number of unique values in each column": df.nunique().to_dict(), 
        "Percentage of unique values in each column": (df.nunique() / len(df) * 100).apply(lambda x: str(round(x, 3)) + "%").to_dict()
    }

def get_missing_values_stats(df: pd.DataFrame) -> dict:
    """Get missing value statistics of the DataFrame.
    It returns a dictionary containing columns with percentage of missing missing values.
    """
    return {
        "missing_values_count": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
        "missing_values_percentage": (
            (df.isnull().mean() *100)[df.isnull().mean() > 0].apply(lambda x: str(round(x, 3)) + "%").to_dict()
        )
    }


def get_columns_encoding_stats(df: pd.DataFrame) -> list:
    """Get the list of columns that needs encoding.
    It returns a list of columns that are of object or string data type and also the unique values count for each column.
    """
    columns_for_encoding = df.select_dtypes(include=["object", "string"]).columns.tolist()
    return {
    
        "unique_values_of_categorical_columns": df[columns_for_encoding].nunique().to_dict()
    }



def get_outliers_stats(df: pd.DataFrame) -> list:
    # filter only the numeric columns with more that 20 unique values 
    continous_columns = [col for col in df.columns if 
                         pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20]


    columns_outliers = {}
    for col in continous_columns:
        lower_bound, upper_bound = util.upper_lower_bounds(df, col)
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]


        if len(outliers) > 0:
            columns_outliers[f"number of outliers in {col}"] = len(outliers)
            columns_outliers[f"proportion of outliers in {col}"] = f"{round(len(outliers) / len(df) * 100, 3)}%"

    return columns_outliers


def check_skewness(df: pd.DataFrame) -> dict:
    columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 20]
    skewness_dict = {}
    for col in columns:
        skewness_dict[col] = df[col].skew()
    return skewness_dict




@tool
def check_data_imbalance(filepath:str, target_column: str) -> str:
    """Check for data imbalance in the target column.
    It returns the value counts and their proportions for the target column.
    """
    try:
        df = pd.read_csv(filepath)
        if target_column not in df.columns:
            return f"Target column '{target_column}' not found in DataFrame."
        
        value_counts = df[target_column].value_counts()
        proportions = df[target_column].value_counts(normalize=True)
        
        imbalance_report = {
            "value_counts": value_counts.to_dict(),
            "proportions": proportions.to_dict()
        }
        
        return imbalance_report


    except Exception as e:
        return f"Error checking data imbalance: {str(e)}"
    


@tool
def check_data_skewness(filepath: str, target_column: str) -> dict:
    """Check skewness of the target column."""

    try:
        df = pd.read_csv(filepath)
        if target_column not in df.columns:
            return f"Target column '{target_column}' not found in DataFrame."


        if not pd.api.types.is_numeric_dtype(df[target_column]):
            return {
                target_column: {
                    "skewness": None,
                    "interpretation": "non-numeric target (skewness not applicable)"
                }
            }


        skew = df[target_column].skew()


        if abs(skew) > 2:
            interpretation = "extremely skewed"
        elif abs(skew) > 1:
            interpretation = "highly skewed"
        elif abs(skew) > 0.5:
            interpretation = "moderately skewed"
        else:
            interpretation = "approximately symmetric"


        return {
            target_column: {
                "skewness": skew,
                "interpretation": interpretation
            }
        }
    except Exception as e:
        return f"Error checking data skewness: {str(e)}"






if __name__ == "__main__":
    df = pd.read_csv(r"D:\MSBA\Second Sem\CIS 9660_Datamining\Data\Churn_Modelling.csv")

    print(f"get_encoding_stats: {get_columns_encoding_stats(df)}")
   
   
   
   




























































   
   
    