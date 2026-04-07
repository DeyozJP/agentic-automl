import pandas as pd
import numpy as np


from langchain.tools import tool
import sys

# from data.data_store import DATAFRAME_STORE
sys.path.append("..")  # Add the parent directory to the system path



# Create a tool to summarize basic statistics of a Dataframe



# 
def create_check_data_tool(datastore: dict):

    @tool
    def check_data(key: str) -> dict:
        """
        Analyze a stored dataset using its key and return basic structural
        and statistical information.

        Args:
            key (str): Identifier of the dataset (e.g., "X_train").

        Returns:
            dict: Contains number of rows, number of columns, list of
            object/string columns, missing value counts (for columns with
            missing values), and a full statistical summary. Returns an
            error message if the dataset is missing or empty.
    
        """
        try:
            df = datastore.get(key)

            if df is None or df.empty:
                return {"error": "DataFrame is None or empty."}

            return {
                "datastet_key": key,
                "data_types": df.dtypes.to_dict(),
                "string_columns": df.select_dtypes(include="object").columns.tolist(),
                "missing_values_count": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
                "low_variance_columns": [c for c in df.columns if df[c].nunique() <=1],
                "summary": df.describe(include='all').to_dict()
            }

        except Exception as e:
            return {"error": f"Error getting basic statistics: {str(e)}"}

    return check_data






def check_data(datastore, key: str) -> dict:
    """
    Analyze a stored dataset using its key and return basic structural
    and statistical information.
    Args:
        key (str): Identifier of the dataset (e.g., "X_train").
    Returns:
        dict: Contains number of rows, number of columns, list of
        object/string columns, missing value counts (for columns with
        missing values), and a full statistical summary. Returns an
        error message if the dataset is missing or empty.
    

    """
    try:
        df = datastore.get(key)
        if df is None or df.empty:
            return {"error": "DataFrame is None or empty."}
        return {
            "dataset_key": key,
            "data_types": df.dtypes.to_dict(),
            "string_columns": df.select_dtypes(include=["object", "string"]).columns.tolist(),
            "missing_values_count": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
            "low_variance_columns": [c for c in df.columns if df[c].nunique() <=1],
            # "summary": df.describe(include='all').to_dict(),
            "id_columns": [col for col in df.columns if "id" in col.lower() and df[col].nunique() >= (0.99 * len(df))]
        }
    except Exception as e:
        return {"error": f"Error getting basic statistics: {str(e)}"}



def validate_dataset(datastore, key: str) -> dict:
    statistics = check_data(datastore, key)
    result = {} 

    missing_values = statistics.get("missing_values_count", {})
    if missing_values:
        result["missing_values_check"] = {
            "result": "failed",
            "reason": f"These are the columns with their missing value counts: {missing_values}"
        }
    else:
        result["missing_values_check"] = {
            "result": "passed", 
            "reason": f"No missing values found in the dataset: {missing_values}"
        }

    needs_encoding = statistics.get("string_columns", [])
    if needs_encoding:
        result["encoding_check"] = {
            "result": "failed",
            "reason": f"Columns with string/object data types that require encoding detected: {needs_encoding}"
        }
    else:
        result["encoding_check"] = {
            "result": "passed",
            "reason": f"No string/object columns found that may require encoding. String columns: {needs_encoding}"
        }

    low_variance_columns = statistics.get("low_variance_columns", [])
    if low_variance_columns:
        result["low_variance_check"] = {
            "result": "warning",
            "reason": f"Columns with low variance (1 or fewer unique values) detected: {low_variance_columns}"
        }
    else:
        result["low_variance_check"] = {
            "result": "passed", 
            "reason": f"No low variance columns found (all columns have more than 1 unique value). Low variance columns: {low_variance_columns}"
        }

    id_columns = statistics.get("id_columns", [])
    if id_columns:
        result["id_column_check"] = {
            "result": "warning",
            "reason": f"Columns that appear to be ID columns (contain 'id' in the name and have high cardinality) detected: {id_columns}. Consider dropping these columns before training."
        }
    else:
        result["id_column_check"] = {
            "result": "passed",
            "reason": f"No ID-like columns found (columns containing 'id' with high cardinality). ID-like columns: {id_columns}"
        }

    # Overall evaluation
    any_failed = any(value.get("result") == "failed" for value in result.values())
    any_warning  = any(value.get("result") == "warning" for value in result.values())

    if any_failed:
        overall = "not_ready_for_training"
    # elif any_warning:
        # overall = "ready_with_caution"
    else:
        overall = "ready_for_training"

    result['overall_evaluation'] = overall

    return result 

















































# @tool
# def check_data_wrapper(key: str) -> dict:
    # """Wrapper tool that passes the datastore automatically."""
    # return check_data(DATAFRAME_STORE, key)
# 

# @tool
# def summarize_dataframe_wrapper(key: str) -> dict:
    # """Wrapper tool that passes the datastore automatically."""
# 
    # return summarize_dataframe(DATAFRAME_STORE, key)
# 

# 



# 
# 
if __name__ == "__main__":
    pass
    # res = check_data(DATAFRAME_STORE, "X_train")
    # dataframe = DATAFRAME_STORE.get("X_train", None)
    # print(dataframe.head())