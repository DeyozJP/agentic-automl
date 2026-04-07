from pydantic import BaseModel, Field
from typing import TypedDict, List, Optional, Literal, Dict



class PlannerModel(BaseModel):
    clarifications_questions: Optional[list[str]] = None
    user_goal: str
    domain: str
    objectives: List[str]
    constraints: List[str]
    risks: list[str]
    primary_evaluation_metrics: Literal[
        "accuracy", 
        "precision", 
        "recall", 
        "f1_score",
        "roc_auc", 
        "mse", 
        "mae", 
        "rmse", 
        "r2_score"
        ] = Field(
        description="Primary evaluation metric to evaluate model performance and optimize based on the problem type and objectives defined by the user."
                                              )
    secondary_evaluation_metrics: List[str]
    plan: List[str]
    model_type: Literal[
        "classification_binary", 
        "classification_multi", 
        "regression", 
        "forecasting",
        "clustering", 
        "recommendation", 
        "anomaly_detection", 
        "nlp", 
        "computer_vision",
        "timeseries_forecasting",
        
        ]
    forecast_horizon: Optional[int] = Field(
        default=7,
        description="Number of time steps to forecast into the future")
    



class ModelTypeModel(BaseModel):
    model_type: Literal[
        "classification_binary",
        "classification_multi",
        "regression",
        "nlp", 
        "forecasting",
        "computer_vision",
        "clustering"
    ] = Field(
        default="classification_binary",
        description="Type of machine learning model to train in the data, objectives defined by the user."
    )


class DropColumnsModel(BaseModel):
    columns_to_drop: List[str] = Field(
        default_factory=list,
        description="Columns to remove from the dataset. Include all the columns that are mentioned in the plan to be dropped."
    )

class MissingValueStrategyModel(BaseModel):
    missing_value_strategy: Dict[str, Literal[
        "mean",
        "median",
        "mode",
        "drop_rows", 
        "dropna",   
        "drop_column",
        "forward_fill",
        "backward_fill",
        ]] = Field(
            default_factory=dict,
            description="""Missing value handling per column. 
            for example: {'column_1': 'mean', 'column_2': 'drop_rows'} 
            if no missing value handling is mentioned in the plan, return an empty dictionary {}""",
        ) 

class ColumnsTypeCheckModel(BaseModel):
    check_numerical_columns: List[str] = Field(
        default_factory=list,
        description="List of column names that are expected to be numerical"
    )

    check_categorical_columns: List[str] = Field(
        default_factory=list,  
        description="List of column names that are expected to be categorical"
    )


class OutlierHandlingModel(BaseModel):
    outlier_handling_strategy: Dict[str, Literal[
        "zscore", 
        "clip", 
        "none", 
        "winsorization", 
        "log_transformation", 
        "boxcox"
    ]] = Field(
        default_factory=dict,
        description="""Outlier handling strategy per column. 
        for example: {'column_1': 'iqr', 'column_2': 'zscore'} 
        if no outlier handling is mentioned in the plan, return an empty dictionary {}""",
    )

class EncodingStrategiesModel(BaseModel):
    encoding_strategies: Dict[str, Literal[
        "one_hot",
        "label",
        "binary",
        "ordinal",    
        "target",
        "frequency",
        "hashing"
    ]] = Field(
        default_factory=dict,
        description=("""
            "Encoding strategy per categorical column."
            "Rules: \n"
            "- Use 'one_hot' ONLY for low-cardinality columns (≤20 unique values)\n"
            "- Use 'frequency' or 'target' for high-cardinality columns (e.g., city, zipcode)\n"
            "- Use 'ordinal' only if category order is meaningful\n"
            "- Use 'target' for very high-cardinality or unknown categories\n"
            "Example: {'gender': 'one_hot', 'city': 'frequency'}"
            "- for example: {'column_1': 'one_hot', 'column_2': 'target'}"
            """
        )
    )


class ScalingModel(BaseModel):  
    scaling_strategy:Dict[str, Literal[
        "standard", 
        "minmax", 
        "robust", 
        "none"
    ]] = Field(
        default_factory=dict,
        description="Scaling strategy per column. Example: {'column_1': 'standard', 'column_2': 'minmax'}"
    )
    
    

class FeatureEngineeringModel(BaseModel):
    feature_engineering_strategy: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "If ANY new features are mentioned or implied in the plan, "
            "you MUST define them here. "
            "Keys are new feature names; values are expressions using existing columns. for example: {'new_feature_1': 'column_1 + column_2', 'new_feature_2': 'column_3 * column_4'}"
            "Do no return an empty dictionary if any feature engineeiring is mentioned in the plan"
        )
    )

class FeatureSelectionModel(BaseModel):
    feature_selection_strategy: Literal[
        "variance_threshold", 
        "lasso", 
        "tree_based", 
        "none", 
        "recursive_feature_elimination", 
        "mutual_info",    
        "pca", 
        "select_k_best",   
        "select_percentile", 
        "correlation_threshold", 
        "correlation_matrix", 
        "correlation_analysis"     
    ] = Field(
        default_factory=str,
        description="Feature selection strategy. Only include if feature selection is mentioned in the plan."
    )



class DataSplittingModel(BaseModel):
  

    train_size: float = Field(
        description="Ratio of dataset used for training"
    )

    validation_size: float = Field(
        description="Ratio used for validation"
    )

    test_size: float = Field(
        description="Ratio used for testing"
    )

    stratify_by: Optional[str] = Field(
        default=None,
        description="Column used for stratification for the classification task if applicable"
    )
    
    
    
    
class ClassImbalanceModel(BaseModel):
    class_imbalance_strategy: Optional[Literal[
        "oversampling", 
        "undersampling", 
        "smote", 
        "adasyn",
        "log",
        "sqrt"


    ]] = Field(
        default=None,   
        description="Strategy to handle class imbalance in classification tasks and data transformation in regression tasks. Only include if class imbalance is mentioned in the plan."
    )



class DataPreprocessingModel(BaseModel):
    model_type: Literal[
        "classification_binary",
        "classification_multi",
        "regression",
        "nlp", 
        "forecasting",
        "computer_vision",
        "clustering"
    ] = Field(
        default ="classification",
        description="Type of machine learning model to train in the data, objectives defined by the user."
    )


    target_column: str = Field(default=None, description="Target variable column name. For supervised learning tasks, target column must be specified.")


    columns_to_drop: List[str] = Field(
        default_factory=list,
        description="Columns to remove from the dataset. Include all the columns that are mentioned in the plan to be dropped."
    )


    missing_value_strategy: Dict[str, Literal[
        "mean",
        "median",
        "mode",
        "drop_rows", 
        "dropna",   
        "drop_column",
        "forward_fill", 
        "backward_fill"
    ]] = Field(
        default_factory=dict,
        description="Missing value handling per column. for example: {'column_1': 'mean', 'column_2': 'drop_rows'} if no missing value handling is mentioned in the plan, return an empty dictionary {}",
    )


    check_numerical_columns: List[str] = Field(
        default_factory=list,
        description="List of column names that are expected to be numerical"
    )


    check_categorical_columns: List[str] = Field(
        default_factory=list,  
        description="List of column names that are expected to be categorical"
    )


    outlier_handling_strategy: Dict[str, Literal[
        "zscore", "clip", "none", "winsorization", "log_transformation", "boxcox"
    ]] = Field(
        default_factory=dict,
        description="Outlier handling strategy per column. for example: {'column_1': 'iqr', 'column_2': 'zscore'} if no outlier handling is mentioned in the plan, return an empty dictionary {}",
    )


    encoding_strategies: Dict[str, Literal[
        "one_hot",
        "label",
        "binary",
        "ordinal",    
        "target",
        "frequency",
        "hashing"
             
    ]] = Field(
        default_factory=dict,
        description=("""
            "Encoding strategy per categorical column."
            "Rules: \n"
            "- Use 'one_hot' ONLY for low-cardinality columns (≤20 unique values)\n"
            "- Use 'frequency' or 'target' for high-cardinality columns (e.g., city, zipcode)\n"
            "- Use 'ordinal' only if category order is meaningful\n"
            "- Use 'target' for very high-cardinality or unknown categories\n"
            "Example: {'gender': 'one_hot', 'city': 'frequency'}"
            "- for example: {'column_1': 'one_hot', 'column_2': 'target'}"
            """
        )
    )


    scaling_strategy: Dict[str, Literal[
        "standard", "minmax", "robust", "none"
    ]] = Field(
        default_factory=dict,
        description="Scaling strategy per column. for example: {'column_1': 'standard', 'column_2': 'minmax'} if no scaling is mentioned in the plan, return an empty dictionary {}"
    )

    data_splitting_strategy: Dict[str, str|float] = Field(
        default_factory=dict,
    description=(
        "You MUST specify the data splitting strategy. "
        "Return a dictionary with numeric ratios that sum to 1.0. "
        "Required keys: 'train_size', 'validation_size', 'test_size'. "
        "Include 'stratify_by' if stratification is mentioned in the plan, otherwise exclude it. "
        "Do NOT return an empty dictionary.\n\n"
        "Example:\n"
        "{'train_size': 0.7, 'validation_size': 0.15, "
        "'test_size': 0.15, 'stratify_by': 'target_column'}"
        "the keys should be align with the plan. If there is no key mentioned like 'stratify_by', then dont include it."
        )
    )
        
    
    class_imbalance_strategy: Optional[Literal[
        "oversampling", 
        "undersampling", 
        "smote", 
        "adasyn",
        "log",
        "sqrt"

    ]] = Field(
        default=None,   
        description="Strategy to handle class imbalance in classification tasks and data transformation in regression tasks. Only include if class imbalance is mentioned in the plan."
    )

    timeseries: Optional[Dict[str, str | int]] = Field(
        default=None, 
        description=("If plan mentions timeseries forecasting, include date column, forecast frequency like daily or weekly, monthly, forecast horizon, and forecast variable. Example: {'date_column': 'date', 'series_frequency': 'd', 'forecast_horizon': 7, 'forecast_variable': 'sales'}, "    
        "another example if the frequency is in weeks and date_column name is Date: {'date_column': 'Date', 'series_frequency': 'w', 'forecast_horizon': 7, 'forecast_variable': 'mean'}"
        "another example if the frequency is in months and date_column name is Date: {'date_column': 'Date', 'series_frequency': 'MS', 'forecast_horizon': 7, 'forecast_variable': 'mean'}"
        )
    ) # later use allowed values for frequency using Literal


class ForecastingModelBasic(BaseModel):
    series_type: Literal[
        "single_series",
        "multiple_series"
    ] = Field(description="Type of time series data, whether it is a single series or multiple series dataset.")

    date_column: str  = Field(description="Name of the date column in the dataset which is essential for time series forecasting tasks.")
    target_column: str = Field(description="Name of the target variable column to forecast. If not specified in the plan, use 'mean' or the most likely target variable for forecasting based on the data stats")

    series_frequency: Literal[
        "D", "W", "MS", "H"
    ] = Field(default="D",description="Frequency of the time series data.")

    forecast_horizon: int = Field(default=7, description="Number of time steps to forecast into the future.")

    series_identifier_column: Optional[str] = Field(
        default=None, 
        description="For multiple series datasets, specify the column name that identifies different series. For single series datasets, this should be None."
    )











    

    
    
    
    
    
    
    
    
    
    































class DataPreprocessingModelOriginal(BaseModel):
    model_type: Literal[
        "classification_binary",
        "classification_multi",
        "regression",
        "nlp", 
        "forecasting",
        "computer_vision",
        "clustering"
    ] = Field(
        default ="classification",
        description="Type of machine learning model to train in the data, objectives defined by the user."
    )

    target_column: str = Field(default=None, description="Target variable column name. For supervised learning tasks, target column must be specified.")

    columns_to_drop: List[str] = Field(
        default_factory=list,
        description="Columns to remove from the dataset. Include all the columns that are mentioned in the plan to be dropped."
    )

    missing_value_strategy: Dict[str, Literal[
        "mean_imputation", "mean_impute", "mean_fill", "mean",
        "median_imputation", "median_impute", "median_fill", "median",
        "mode_imputation",  "mode_impute", "mode_fill", "mode",
        "drop_rows", "dropna",   
        "drop_column",
        "forward_fill", "ff", "bf",
        "backward_fill"
    ]] = Field(
        default_factory=dict,
        description="Missing value handling per column. for example: {'column_1': 'mean_imputation', 'column_2': 'drop_rows'} if no missing value handling is mentioned in the plan, return an empty dictionary {}",
    )

    check_numerical_columns: List[str] = Field(
        default_factory=list,
        description="List of column names that are expected to be numerical"
    )

    check_categorical_columns: List[str] = Field(
        default_factory=list,  
        description="List of column names that are expected to be categorical"
    )

    outlier_handling_strategy: Dict[str, Literal[
        "zscore", "clip", "none", "winsorization", "log_transformation", "boxcox"
    ]] = Field(
        default_factory=dict,
        description="Outlier handling strategy per column. for example: {'column_1': 'iqr', 'column_2': 'zscore'} if no outlier handling is mentioned in the plan, return an empty dictionary {}",
    )

    encoding_strategies: Dict[str, Literal[
        "one_hot",
        "label",
        "binary",
        "ordinal",    
        "target",
        "frequency",
        "hashing"
             

    ]] = Field(
        default_factory=dict,
        description=("""
            "Encoding strategy per categorical column."
            "Rules: \n"
            "- Use 'one_hot' ONLY for low-cardinality columns (≤20 unique values)\n"
            "- Use 'frequency' or 'target' for high-cardinality columns (e.g., city, zipcode)\n"
            "- Use 'ordinal' only if category order is meaningful\n"
            "- Use 'target' for very high-cardinality or unknown categories\n"
            "Example: {'gender': 'one_hot', 'city': 'frequency'}"
            "- for example: {'column_1': 'one_hot', 'column_2': 'target'}"
            """
        )
    )

    scaling_strategy: Literal[
        "standard", "minmax", "robust", "none"
    ]

    columns_to_scale: List[str] = Field(description="list of Columns to scale", default_factory=list)

    feature_engineering_strategy: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "If ANY new features are mentioned or implied in the plan, "
            "you MUST define them here. "
            "Keys are new feature names; values are expressions using existing columns. for example: {'new_feature_1': 'column_1 + column_2', 'new_feature_2': 'column_3 * column_4'}"
            "Do no return an empty dictionary if any feature engineeiring is mentioned in the plan"
        )
    )

    feature_selection_strategy: Literal[
        "variance_threshold", "lasso", "tree_based", "none", "recursive_feature_elimination", "mutual_info",    "pca", "select_k_best",   "select_percentile", "correlation_threshold", "correlation_matrix", "correlation_analysis"     
    ]

    data_splitting_strategy: Dict[str, str|float] = Field(
        default_factory=dict,
    description=(
        "You MUST specify the data splitting strategy. "
        "Return a dictionary with numeric ratios that sum to 1.0. "
        "Required keys: 'train_size', 'validation_size', 'test_size'. "
        "Include 'stratify_by' if stratification is mentioned in the plan, otherwise exclude it. "
        "Do NOT return an empty dictionary.\n\n"
        "Example:\n"
        "{'train_size': 0.7, 'validation_size': 0.15, "
        "'test_size': 0.15, 'stratify_by': 'target_column'}"
        "the keys should be align with the plan. If there is no key mentioned like 'stratify_by', then dont include it."
    )
)
    
    class_imbalance_strategy: Optional[Literal[
        "oversampling", "undersampling", "smote", "adasyn"
    ]] = Field(
        default=None,
        description="Strategy to handle class imbalance in classification tasks. Only include if class imbalance is mentioned in the plan."
    )


    
    
    
    
    







class DataPreprocessingModelForCorrection(BaseModel):
    model_type: Optional[Literal[
        "classification_binary",
        "classification_multi",
        "regression",
        "nlp", 
        "forecasting",
        "computer_vision",
        "clustering"
    ]] = Field(
        default=None,
        description="Type of machine learning model to train in the data, objectives defined by the user."
    )


    target_column: Optional[str] = Field(default= None, description="Target variable column name. For supervised learning tasks, target column must be specified.")


    columns_to_drop: Optional[List[str]] = Field(
        default=None,
        description="Columns to remove from the dataset"
    )


    missing_value_strategy: Optional[Dict[str, Literal[
        "mean",
        "median",
        "mode",
        "drop_rows", "dropna",   
        "drop_column",
        "forward_fill", 
        "backward_fill"
    ]]] = Field(
        default=None,
        description="Missing value handling per column. for example: {'column_1': 'mean_imputation', 'column_2': 'drop_rows'} if no missing value handling is mentioned in the plan, return an empty dictionary {}",
    )


    check_numerical_columns: Optional[List[str]] = Field(
        default=None,
        description="List of column names that are expected to be numerical"
    )


    check_categorical_columns: Optional[List[str]] = Field(
        default=None,  
        description="List of column names that are expected to be categorical"
    )


    outlier_handling_strategy: Optional[Dict[str, Literal[
        "zscore", "clip", "none", "winsorization", "log_transformation", "boxcox"
    ]]] = Field(
        default=None,
        description="Outlier handling strategy per column. for example: {'column_1': 'iqr', 'column_2': 'zscore'} if no outlier handling is mentioned in the plan, return an empty dictionary {}",
    )


    encoding_strategies: Optional[Dict[str, Literal[
        "one_hot",
        "label",
        "binary",
        "ordinal",    
        "target",
        "frequency",
        "hashing",
        "drop_column" # Added drop_column as an option for encoding strategy to allow dropping of columns as part of data correction if specified in the plan.
             
    ]]] = Field(
        default=None,
        description=("""
            "Encoding strategy per categorical column."
            "Rules: \n"
            "- Use 'one_hot' ONLY for low-cardinality columns (≤20 unique values)\n"
            "- Use 'frequency' or 'target' for high-cardinality columns (e.g., city, zipcode)\n"
            "- Use 'ordinal' only if category order is meaningful\n"
            "- Use 'target' for very high-cardinality or unknown categories\n"
            "Example: {'gender': 'one_hot', 'city': 'frequency'}"
            "- for example: {'column_1': 'one_hot', 'column_2': 'target'}"
            """
        )
    )

    scaling_strategy: Optional[Dict[str, Literal[
    "standard", "minmax", "robust", "none"
    ]]] = Field(
        default_factory=dict,
        description="Scaling strategy per column. for example: {'column_1': 'standard', 'column_2': 'minmax'} if no scaling is mentioned in the plan, return an empty dictionary {}"
    )


    data_splitting_strategy: Optional[Dict[str, str|float]] = Field(
        default_factory=dict,
    description=(
        "You MUST specify the data splitting strategy. "
        "Return a dictionary with numeric ratios that sum to 1.0. "
        "Required keys: 'train_size', 'validation_size', 'test_size'. "
        "Include 'stratify_by' if stratification is mentioned in the plan, otherwise exclude it. "
        "Do NOT return an empty dictionary.\n\n"
        "Example:\n"
        "{'train_size': 0.7, 'validation_size': 0.15, "
        "'test_size': 0.15, 'stratify_by': 'target_column'}"
        "the keys should be align with the plan. If there is no key mentioned like 'stratify_by', then dont include it."
        )
    )
        
        
    class_imbalance_strategy: Optional[Literal[
        "oversampling", 
        "undersampling", 
        "smote", 
        "adasyn",
        "log",
        "sqrt"
    ]] = Field(
        default=None,   
        description="Strategy to handle class imbalance in classification tasks and data transformation in regression tasks. Only include if class imbalance is mentioned in the plan."
    )
    
    
        
    
    
    
    
    
    
    
    


    
      
    
    
    
    


    
    
    
    






    
    
    
    
    








































# class DataPreprocessingModel(BaseModel):
    # columns_to_drop: List[str]
    # missing_value_strategy: str
    # outlier_handling_strategy: str 
    # encoding_strategies: Dict[str, str]  
    # scaling_strategy: str
    # columns_to_scale: List[str]    
    # feature_engineering_strategy: Dict[str, str]
    # feature_selection_strategy: str
    # data_splitting_strategy: Dict[str, str]
    # 
    # class Config:
        # extra = "forbid"