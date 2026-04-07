
#================================Imports====================================
import sys
sys.path.append('..')

from prompts import prompts, preprocessing_prompts, forecasting_prompts
from models import models, models_registry, scores_registry, aggregation_map
from tools import data_analysis_tools
from tools.data_validation_tools import (
    # create_check_data_tool, 
    # check_data, 
    validate_dataset
)


from langgraph.graph.message import add_messages
from langgraph.graph import END 
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import (
    HumanMessage, 
    BaseMessage, 
    AIMessage, 

)

from typing import TypedDict, List, Optional, Annotated
# from functools import partial

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd

from utils import logger_config, util, timeseries_util  



#===========================Setup LLM and Logger========================================
llm = util.get_openai_llm()
llm_planner = llm.with_structured_output(models.PlannerModel)


logger = logger_config.setup_logger(name="mlagents")


#==============================Define StateGraph=================================

class MLAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

    # -----Planning related fields-----
    plan: dict
    goal:str
    model_type: str 
    primary_metric: str

    # dataframe filepath
    dataframe_filepath: str #
    
    # -----Data Preprocessing related fields-----
    data_preprocessing_plan: str
    data_preprocessing_plan_structured: dict
    corrected_data_preprocessing_plan_structured: Optional[dict]
    preprocessing_error: Optional[bool]
    error: Optional[list]
    preprocessing_attempts: int
    validation_attempts: Optional[int]
    data_evaluation_check: Optional[str]
    plan_after_validation: Optional[dict]
    scale_pos_weight: Optional[float]

    timeseries_info: Optional[dict]

    # -------Model Training related fields-----
    algorithm_recommendation: dict
    evaluation_metrics_recommendation: dict
    model_training_results: dict
   
    # ------Model Evaluation related fields-----
    evaluation_report : str
    evaluation_decision: dict
    best_trial: dict
    final_evaluation_metrics: dict



#==============================Planner Node================================

DATAFRAME_STORE = {}
def plan (state: MLAgentState, filepath: str) -> MLAgentState:
    """
    This node is responnsible to analyze the user query, dataset columns 
    and generates the high level plan in a predefined format.

    It extracts the important information from the user query and store in the state for the downstream nodes.
    """

    if not filepath:
        logger.warning("No filepath provided to load the data or dataframe.")
        return {
            **state,
            "messages": [AIMessage(content="No file found. Please upload a dataset")]
        } 
    df = pd.read_csv(filepath)
    DATAFRAME_STORE[filepath] = df
    DATAFRAME_STORE['columns'] = df.columns.tolist()

    logger.info(f"Dataframe loaded successfully from {filepath} and stored in DATAFRAME_STORE\n.Beginning to create a plan.")

    # get user input from the state
    user_input = state['messages'][-1].content
    
    # Get the planner prompt 
    planner_prompt = prompts.planner_prompt(user_input, models.PlannerModel)

    # Create the plan using the llm_planner 
    try:
        plan = llm_planner.invoke(planner_prompt).model_dump()
        logger.info(f"Planning Agent has successfully created a plan: {plan}")
    except Exception as e:
        logger.error(f"Error in planning: {e}")
        raise e

    return{
        **state,
        "plan":  plan,
        "goal": plan["user_goal"],
        "primary_metric": plan["primary_evaluation_metrics"],
        "model_type": plan["model_type"],
        "messages": state['messages'] + [AIMessage(content=f"loaded dataset from filepath {filepath} created high level plan based on user input")],
        "dataframe_filepath": filepath  
    }


    
#=======================================Data Analysis Node========================================

# Create Data Analysis Node  
from prompts import preprocessing_prompts
from tools import data_analysis_tools

from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

check_data_imbalance_tool = data_analysis_tools.check_data_imbalance
check_data_skewness_tool = data_analysis_tools.check_data_skewness

tools = [check_data_imbalance_tool, check_data_skewness_tool]

def data_analysis_plan(state: MLAgentState) -> MLAgentState:
    filepath = state['dataframe_filepath']
    plan = state.get('plan', {})

    #-----------------Get the dataframe and data stats for context to the LLM----------------------------------------
    df = pd.read_csv(filepath)
    basic_data_stats = data_analysis_tools.get_basic_data_stats(df)
    uniqueness_stats = data_analysis_tools.get_uniqueness_stats(df)
    missing_values_stats = data_analysis_tools.get_missing_values_stats(df)
    unique_values_of_categorical_columns = data_analysis_tools.get_columns_encoding_stats(df)
    outliers_stats = data_analysis_tools.get_outliers_stats(df)
    skewness_stats = data_analysis_tools.check_skewness(df)

    parser = StrOutputParser()

    #-------------------------Data Understanding by LLM----------------------------------------
    data_understaning_prompt = preprocessing_prompts.data_understanding_prompt(
        plan = plan,
        basic_data_stats=basic_data_stats
    )
    data_understanding_raw = llm.invoke(data_understaning_prompt)
    data_understanding_report = data_understanding_raw.content 
    logger.info(f"Data Analysis Agent has analyzed the dataset: {data_understanding_report}\n")

    #---------------------------Columns to drop----------------------------
    cols_to_drop_prompt = preprocessing_prompts.drop_columns_prompt(
        data_understanding_plan = data_understanding_report,
        missing_values_stats = missing_values_stats,
        uniqueness_stats = uniqueness_stats
    )
    logger.info(f"Data Analysis Agent has decided which columns to drop based on the data understanding report and missing value stats and uniqueness stats.\n")

    #----------------Missing value imputation strategy----------------------
    missing_value_strategy_prompt = preprocessing_prompts.missing_value_strategy_prompt(
        data_understanding_plan=data_understanding_report,
        missing_values_stats = missing_values_stats,
       
    )
    logger.info(f"Data Analysis Agent has decided the missing value handling strategy based on the data understanding report and missing value stats.\n")

    #-------------------------Encoding strategy for categorical columns-------------------------
    encoding_strategy_prompt = preprocessing_prompts.encoding_strategy_prompt(
        data_understanding_plan=data_understanding_report,
        unique_values_of_categorical_columns=unique_values_of_categorical_columns
    )
    logger.info(f"Data Analysis Agent has decided the encoding strategy for categorical columns based on the data understanding report and unique values stats.\n")

    #--------------------------Outlier handling strategy-------------------------
    outlier_handling_strategy_prompt = preprocessing_prompts.outliers_handling_strategy_prompt(
        data_understanding_plan=data_understanding_report,
        outliers_stats=outliers_stats,
    )
    logger.info(f"Data Analysis Agent has decided the outlier handling strategy based on the data understanding report and outliers stats.\n")

    #----------------scaling strategy for numerical columns-------------------------
    scaling_strategy_prompt = preprocessing_prompts.feature_scaling_strategy_prompt(
        data_understanding_plan=data_understanding_report,
        skewness_stats = skewness_stats
    )
    logger.info(f"Data Analysis Agent has decided the feature scaling strategy for numerical columns based on the data understanding report and skewness stats.\n")

    #-------------------------Parallel chain -------------------------------
    parallel_chain = RunnableParallel(
        {
            "cols_to_drop": RunnableLambda(lambda x: cols_to_drop_prompt),
            "missing_value_strategy_report": RunnableLambda(lambda x: missing_value_strategy_prompt) | llm | parser,
            "encoding_strategy_report": RunnableLambda(lambda x: encoding_strategy_prompt) | llm | parser,
            "outliers_handling_strategy_report": RunnableLambda(lambda x: outlier_handling_strategy_prompt) | llm | parser,
            "feature_scaling_strategy_report": RunnableLambda(lambda x: scaling_strategy_prompt) | llm | parser,
          
        }
    )

    parallel_result = parallel_chain.invoke({})

    logger.info(f"Data Analysis Agent has completed the parallel processing steps.\n")
 

    #-------------------------Data imbalance handling strategy-----------------------

    imbalance_handling_strategy_prompt = preprocessing_prompts.imbalance_handling_strategy_prompt(
        data_understanding_plan=data_understanding_report,
        filepath=filepath)
    llm_with_tools = llm.bind_tools(tools)
    raw_response = llm_with_tools.invoke(imbalance_handling_strategy_prompt)

    if isinstance(raw_response, AIMessage) and raw_response.tool_calls:
        logger.info(f"Data Analyst Agent invoked the tools: {raw_response.tool_calls}")

    if raw_response.content is not None:
        logger.info(f"Data Analyst Agent has successfully created a data imbalance handling strategy: {raw_response.content}")

    target_variable_handling_strategy_report = raw_response.content


    #-------------------------Data Splitting strategy--------------------------
    data_splitting_prompt = preprocessing_prompts.data_splittig_prompt(
        data_understanding_plan=data_understanding_report,
        handle_imbalance_strategy=target_variable_handling_strategy_report
    )
    data_splitting_raw = llm.invoke(data_splitting_prompt)
    data_splitting_report = data_splitting_raw.content
    logger.info(f"Data Analyst Agent has successfully created a data splitting strategy: {data_splitting_report}\n")


    #-------------------------Data Analysis Prompt-------------------------
    prompt = preprocessing_prompts.consolidated_data_processing_prompt(
        data_understanding_plan = data_understanding_report,
        drop_columns_decision = parallel_result["cols_to_drop"],
        missing_value_strategy = parallel_result["missing_value_strategy_report"],
        encoding_strategy = parallel_result["encoding_strategy_report"],
        outliers_handling_strategy = parallel_result["outliers_handling_strategy_report"],
        feature_scaling_strategy = parallel_result["feature_scaling_strategy_report"],
        imbalance_handling_strategy = target_variable_handling_strategy_report,
        data_splitting_strategy = data_splitting_report
    )

   

    try:
        response = llm.invoke(
            state['messages'] + [HumanMessage(content=prompt)])
        
        if response.content is not None:
            logger.info(f"Data Analyst Agent has successfully created a data preprocessing plan: {response.content}")
            return {
                **state,
                "messages": state["messages"] + [response],
                "data_preprocessing_plan": response.content
            }
        else:
            logger.warning("Data Analyst Agent did not return any content in the response.")
            return state   
        
    except Exception as e:
        logger.error(f"Error in data analysis: {e}")
        raise e



#================================================Data Preprocessing Node===============================
def data_preprocessing(state: MLAgentState) -> MLAgentState:
    # Get the data preprocessing plan from the state
    data_preprocessing_plan = state.get("data_preprocessing_plan", "")
    attempt = state.get("preprocessing_attempts", 0) 
    corrected_plan = state.get("corrected_data_preprocessing_plan_structured", None)

    columns = DATAFRAME_STORE.get('columns', []) 

    # Case 1: If no correction has been made yet. 
    if corrected_plan is None:
       
        # Get the data preprocessing plan prompt 
        data_preprocessing_plan_prompt = preprocessing_prompts.data_preprocessing_prompt(data_preprocessing_plan, columns)

        logger.info(f"Data Preprocessing Agent is executing the data preprocessing plan. Attempt: {attempt + 1}")

        try:
            llm_with_structured_output = llm.with_structured_output(
                models.DataPreprocessingModel, 
                method="function_calling")
            response = llm_with_structured_output.invoke(
                [HumanMessage(content=data_preprocessing_plan_prompt)]
                )
            
            if response is None:
                logger.warning("Data Preprocessing Agent did not return any response.")
                raise ValueError("Data Preprocessing Agent did not return any response.")
            
        
            logger.info(f"Data Analyst Agent has successfully executed the data preprocessing plan: {response}")
            response_dict = response.model_dump()
            
            return {
                **state,
                "data_preprocessing_plan_structured": response_dict,
                "preprocessing_attempts": attempt + 1,
                "error": [] # Reset the error if the preprocessing is successful
            }
   
        except Exception as e:
            logger.error(f"Error in executing data preprocessing plan: {e}")
            return {
                **state,
                "preprocessing_error": True,
                "error": state.get("error", []) + [str(e)],
                "preprocessing_attempts": attempt + 1
            }
     
    # Case 2: If a correction has been made, we need to update the structured plan with the corrected fields.
    else:
        return {
            **state,
            "data_preprocessing_plan_structured": corrected_plan,
            "error": [] # Reset the error if the preprocessing is successful
        }
    

#==================================Preprocessing Error Correction  or Model Router Node========================================
def preprocessing_and_model_router(state: MLAgentState) -> str:
    """Create a conditional route based on the model type and data preprocessing plan"""
    # First handle the error case, if there is an error in data preprocessing, 
    # route back to data analyst agent to re-create the data preprocessing plan, 
    # but only allow certain number of attempts to avoid infinite loop. 
    # After certain number of attempts, route to an end node and ask for human intervention.
    preprocessing_error = state.get("preprocessing_error", False)
    attempts = state.get("preprocessing_attempts", 0) 


    if preprocessing_error and attempts <=3:
        logger.info(f"""Preprocessing error detected in the last message.
                    Passing the error to the error correction agent.
                    This is the attempt: {attempts} / 3 . """)
        return "Correct Preprocessing Error"  
        
    
    elif attempts > 3:
        logger.error("Maximum preprocessing attempts reached. Routing to END for human intervention.")
        return END # later add code to route to human agent or send notification to human for intervention.
    
    
    # If generation of structured output is successful,
    # route to different model nodes depending on the model type and encoding strategies 
    # specified in the data preprocessing plan.
    preprocessing_plan = state.get("data_preprocessing_plan_structured", {})
    model_type = preprocessing_plan.get("model_type")
    
    if model_type == "forecasting":
        return "forecasting" 
    if model_type in ("classification_binary", "classification_multi", "classification", "regression"):
        return "supervised"
    elif model_type in ("clustering", "anomaly_detection"):
        return "unsupervised"
    elif model_type == "nlp":
        return "nlp"
    # else:
        # return END # Later add code to route to human agent or send notification to human for intervention.


#==============================Error Correction Node=====================================================
def correct_preprocessing_error(state: MLAgentState) -> MLAgentState:
    error = state.get("error", [])
    plan = state.get("data_preprocessing_plan", None)


    if not error:
        logger.warning("No preprocessing  error found in the state to correct.")
        return state
    
    error_message = "\n".join(error) if error else "No preprocessing error message available."
    # data_preprocessing_plan_structured = state.get("data_preprocessing_plan_structured", None)


    # Case 1. If the error is in the structured output generation, we can directly update the structured output based on the error message without re-generating the entire plan.
    # Case 2. If the error is during the data validation we only need to correct the specific step in the data preprocessing plan that caused the error without re-generating the entire plan.

    # Case 1.
    # if data_preprocessing_plan_structured is None:
    logger.info(f"Trying to correct the error in the structured output generation based on the error message: {error_message}")

    prompt = prompts.correct_preprocessing_error_prompt(
        error_message = error_message, 
        data_preprocessing_prompt=preprocessing_prompts.data_preprocessing_prompt(
            data_preprocessing_plan = plan,
            columns = DATAFRAME_STORE.get("columns", [])
        )
    )

    try:
        strucured_llm = llm.with_structured_output(models.DataPreprocessingModel, method="function_calling")
        response = strucured_llm.invoke([HumanMessage(content=prompt)])

        if response is None:
            logger.warning("Error Correction Agent did not return any response for structured output correction.")
            raise ValueError("Error Correction Agent did not return any response for structured output correction.")
        
        corrected_structured_preprocessing_plan = response.model_dump()
        logger.info(f"Error Correction Agent has successfully corrected the structured output: {corrected_structured_preprocessing_plan}")

        return {
            **state,
            "corrected_data_preprocessing_plan_structured": corrected_structured_preprocessing_plan,
            "error": [], # Reset the error after correction
            "preprocessing_error": False # Reset the preprocessing error flag after correction
        }
    except Exception as e:
        logger.error(f"Error in correcting the structured output: {e}")
        return {
            **state,
            "error": error + [str(e)] if error else [str(e)],
            "messages": state['messages'] + [AIMessage(content=f"Error in correcting the structured output: {str(e)}")]
        }
        
    

#========================================Data Prepatation for supervised learning==========================================
def supervised(state: MLAgentState) -> MLAgentState:
    model_type = state.get("model_type")  
    filepath = state['dataframe_filepath']
    df = DATAFRAME_STORE.get(filepath, None)
    if df is None:
        logger.error(f"No dataframe found for filepath: {filepath}\n")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="No dataframe found to preprocess.")]
        }
    

    structured_pp_plan = state.get("data_preprocessing_plan_structured", None)
  
    target_column = structured_pp_plan.get("target_column", None)   
    cols_to_drop = structured_pp_plan.get("columns_to_drop", [])
    missing_value_strategy = structured_pp_plan.get("missing_value_strategy", {})
    check_numerical_columns = structured_pp_plan.get("check_numerical_columns", [])
    check_categorical_columns = structured_pp_plan.get("check_categorical_columns", [])
    outlier_handling_strategy = structured_pp_plan.get("outlier_handling_strategy", None)
    encoding_strategies = structured_pp_plan.get("encoding_strategies", {}) 
    data_split_strategy = structured_pp_plan.get("data_splitting_strategy", {})
    imbalance_strategy = structured_pp_plan.get("class_imbalance_strategy", None)
    # scaling_strategy = structured_pp_plan.get("scaling_strategy", None)
    # cols_to_scale = structured_pp_plan.get("columns_to_scale", [])
    feature_engineering_strategy = structured_pp_plan.get("feature_engineering_steps", [])
    feature_selection_strategy = structured_pp_plan.get("feature_selection_method", None)


    # ================= Apply data preprocessing=========================================

    logger.info(f"Starting data preprocessing for supervised learning with model type: {model_type}\n")


    #---------------Drop columns------------------------
    df = df.copy()
    df = df.drop(columns=cols_to_drop, errors='ignore')
    logger.info(f"Dropped columns: {cols_to_drop}\n")


    #------------ Split the datset----------------
    val_size = data_split_strategy.get("val_size", 0.15)
    test_size = data_split_strategy.get("test_size", 0.15)
    stratify_by = data_split_strategy.get("stratify_by", None)


    # Stratify only if the model type is classification
    logger.info(f"model_type: {model_type}, stratify_by: {stratify_by}\n")
    
    is_classification  = model_type in ("classification_binary", "classification_multi", "classification")
    stratify_flag = True if (stratify_by is not None and is_classification) else False
    # stratify_flag  = stratify_by and model_type in ("classification_binary", "classification_multi", "classification") # this returns True / False
    # 
    if stratify_flag:
        logger.info(f"Stratified splitting will be applied based on column: {stratify_by} for classification model.\n")
 
 

    try:
        X_train, X_val, X_test, y_train, y_val, y_test = util.split_dataset(
            df,
            target_column=target_column,
            test_size=test_size,
            val_size=val_size,
            stratify=stratify_flag
        )
        logger.info(f"Dataset splited into \n train size {X_train.shape[0]},\n validation size {X_val.shape[0]},\n test size {X_test.shape[0]}\n\n")
    except Exception as e:
        logger.error(f"Failed to split the dataset: {e}. Applying default logic to split the dataset.\n")
        # fallback logic to split the dataset
        
        

    #-----------------Correct data types-----------------------------

    if check_numerical_columns or check_categorical_columns:   
        try: 
            X_train = util.correct_data_types(X_train, check_numerical_columns, check_categorical_columns)

            if X_val is not None:
                X_val = util.correct_data_types(X_val, check_numerical_columns, check_categorical_columns)

            X_test = util.correct_data_types(X_test, check_numerical_columns, check_categorical_columns)

            logger.info(f"""Data type correction applied to specified columns.\n 
                        Numerical columns: {check_numerical_columns},\n 
                        Categorical columns: {check_categorical_columns}\n\n""")
            
        except Exception as e:
            logger.error(f"Error in correcting data types: {e}\n")
              
    else:
        logger.info("No columns specified for data type checking, skipping data type correction.\nn")
    

    # ----------------Handle Missing Values-------------------------
    if missing_value_strategy:
        try:
            X_train, y_train =  util.apply_missing_values_strategy(X_train, missing_value_strategy, y_train)

            if X_val is not None and y_val is not None:
                X_val, y_val =  util.apply_missing_values_strategy(X_val, missing_value_strategy, y_val)

            X_test, y_test =  util.apply_missing_values_strategy(X_test, missing_value_strategy, y_test) 

            logger.info(f"Missing value strategy applied:\n{missing_value_strategy}\n\n")

        except Exception as e:
            logger.error(f"Error in applying missing value strategy: {e},\n Applying default missing values handlig strategy (drop rows). ")
            X_train.dropna(inplace=True)
            X_test.dropna(inplace=True)
            X_val.dropna(inplace=True) if X_val is not None else None


    else:
        logger.info("No missing value strategy specified, skipping missing value handling.\n\n")

    # -----------------Apply encoding---------------------------------
    encode_target = True if target_column and target_column in encoding_strategies else False
    
    if encoding_strategies:
        X_train, X_val, X_test,  y_train, y_val, y_test = util.apply_encoding_strategies(
                X_train=X_train, 
                X_test=X_test, 
                y_train=y_train, 
                y_test=y_test,
                X_val=X_val, 
                encoding_strategies=encoding_strategies, 
                y_val=y_val, 
                encode_target=encode_target
            )
     
    
    # ----------------Apply outlier handling---------------------------------
    if outlier_handling_strategy:
        X_train, X_test, X_val = util.apply_outliers_handling(X_train, X_test, X_val, outlier_handling_strategy)
     

    # -----------------Apply remove multicollinearity--------------------------------

    columns_to_remove = util.remove_multicollinearity(X_train)

    try:
        X_train.drop(columns=columns_to_remove, inplace=True, errors='ignore')

        if X_val is not None:
            X_val.drop(columns=columns_to_remove, inplace=True, errors='ignore')

        if X_test is not None:
            X_test.drop(columns=columns_to_remove, inplace=True, errors='ignore')

    except Exception as e:
        logger.error(f"Error in removing multicollinearity: {e}")
    
    
    # Store the preprocessed data in the DATAFRAME_STORE to be used in the model training node.
    DATAFRAME_STORE.update({
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test
    })
        
    return {
        **state,
        "messages": state['messages'] + [AIMessage(content=f"All data preprocessing steps completed successfully")]

    }


   

#============================================Final Data validation Node==========================
# Create a data_evaluater agent


def evaluate_preprocessed_data(state: MLAgentState) -> MLAgentState:
    attempts = state.get("validation_attempts", 0)
    
    # Get the preprocessed features dataset from the DATAFRAME_STORE and 
    train_validation_result = validate_dataset(DATAFRAME_STORE, "X_train")
    test_validation_result = validate_dataset(DATAFRAME_STORE, "X_test")
    val_validation_result = validate_dataset(DATAFRAME_STORE, "X_val") 

    #-------get target variables-----------------
    y_train = DATAFRAME_STORE.get("y_train", None)
    y_test = DATAFRAME_STORE.get("y_test", None)
    y_val = DATAFRAME_STORE.get("y_val", None)

    
    overall_result = {}

    
    all_results = {
        "train": train_validation_result,
        # "test": test_validation_result,
        # "validation": val_validation_result
    }

    overall_train_result = train_validation_result.get("overall_evaluation", "No result")
    overall_test_result = test_validation_result.get("overall_evaluation", "No result")
    overall_val_result = val_validation_result.get("overall_evaluation", "No result")

    overall_result["train"] = overall_train_result
    overall_result["test"] = overall_test_result
    overall_result["validation"] = overall_val_result
    overall_result["target_variable_check"] = "all_numeric" if all(isinstance(y, (pd.Series, pd.DataFrame)) and pd.api.types.is_numeric_dtype(y) for y in [y_train, y_test, y_val] if y is not None) else "non_numeric_target"



    any_failed = any(value == "not_ready_for_training" or value == "non_numeric_target" for value in overall_result.values())
  
    # Case 1: Validation failed and attempts less than 4``
    logger.info(f"Model training data validation attempts: {attempts + 1} \n")
    if any_failed and attempts <= 3:
        logger.warning(f"Some datasets are not ready for training.\n Overall results: {overall_result}\n")
        logger.info(f"Passing the validation results to the correct_error_agent to revise the data preprocessing plan and re-process the data accordingly.\n This is the attempt: {attempts + 1} / 3 .")

        return {
            **state,
            "messages": state['messages'] + [AIMessage(content=f"Data evaluation completed. Some datasets are not ready for training. Overall results: {overall_result}")],
            "data_evaluation_check": all_results,
            "error" : state.get("error", []) + [f"Data evaluation failed. Some datasets are not ready for training. {all_results}"], 
            "validation_attempts": attempts + 1
        }
    
    # Case 2: Validation failed and attempts exceed 3, route to END for human intervention
    elif attempts > 3:
        logger.error("Maximum preprocessing attempts reached. Routing to END for human intervention.")
        return END
    

    # Case 3: Validation successful
    else:
        logger.info("Data evaluation completed. All datasets are ready for training.")      
        return {
            **state,
            "messages": state['messages'] + [AIMessage(content=f"Data evaluation completed. All datasets are ready for training. Overall results: {overall_result}")],
            "data_evaluation_check": all_results,
            "error" : [] # Reset the error list if validation is successful
        }


#==========================================Correct Data Validation Error Node=====================================
def correct_data_validation_error(state: MLAgentState) -> MLAgentState:
    error = state.get("error", [])
    plan = state.get("data_preprocessing_plan", "")
    error_message = "\n".join(error) if error else "No error message available."
    data_preprocessing_output = state.get("data_preprocessing_plan_structured", None) 
    
    X_train = DATAFRAME_STORE.get("X_train", None)
    y_train = DATAFRAME_STORE.get("y_train", None)
    X_val = DATAFRAME_STORE.get("X_val", None)
    y_val = DATAFRAME_STORE.get("y_val", None)
    X_test = DATAFRAME_STORE.get("X_test", None)
    y_test = DATAFRAME_STORE.get("y_test", None)
    
    if not error_message:
        logger.warning("No error found in the state to correct.")
        return state
    
    # last_error = error[-1]
    # data_preprocessing_output = state.get("data_preprocessing_plan_structured", None) 
    prompt = prompts.correct_validation_error_prompt(error_message, data_preprocessing_output, plan)
    
    try:
        llm_with_structured_output = llm.with_structured_output(models.DataPreprocessingModelForCorrection, method="function_calling")
        response = llm_with_structured_output.invoke([HumanMessage(content=prompt)])

        if response is None:
            raise ValueError("Error Correction Agent did not return any response.")


        response_dict = response.model_dump()
        logger.info(f"Error Correction Agent response content: {response_dict}")

        # Exccute error correction plan
        X_train, y_train, X_val, y_val, X_test, y_test = util.preprocess_data(response_dict, X_train, y_train, X_test=X_test, X_val=X_val, y_test=y_test, y_val=y_val)
        DATAFRAME_STORE.update({
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test
        })
        logger.info("Error correction plan executed successfully and the data has been preprocessed accordingly and updated in the data store.")
        return {
            **state,
            "messages": state['messages'] +  [AIMessage(content=f"Response from Error Correction Agent: {response_dict}")],
            "plan_after_validation": response_dict,
             "error": [] # Reset the error after correction

        }
    
    except Exception as e:
        logger.error(f"Error in correcting the plan: {e}")
        return {
            **state,
            "error": error + [str(e)] if error else [str(e)], 
            "messages": state['messages'] + [AIMessage(content=f"Error in correcting the plan: {str(e)}")],
        }

           
   

#=====================================Train Model Node===========================================
def train_models(state: MLAgentState) -> MLAgentState:
    X_train = DATAFRAME_STORE.get("X_train", None)
    y_train = DATAFRAME_STORE.get("y_train", None)
    X_val = DATAFRAME_STORE.get("X_val", None)
    y_val = DATAFRAME_STORE.get("y_val", None)
    X_test = DATAFRAME_STORE.get("X_test", None)
    y_test = DATAFRAME_STORE.get("y_test", None)


    # stuructured_plan = state.get("data_preprocessing_plan_structured", {})  
    data_analysis_plan = state.get("data_analysis_plan", "") 
    final_data_evaluation_result=state.get("data_evaluation_check", {})

    model_type = state.get("model_type", None)

    #---------Get the model training prompt--------------------------------
    scale_pos_weight = util.compute_scale_pos_weight(y_train) if model_type == "classification_binary" else None

    if model_type in ["classification_binary", "classification_multi", "classification"]:
        prompt = prompts.binary_class_model_training_prompt(
            data_analysis_plan=data_analysis_plan,
            final_data_evaluation_result=final_data_evaluation_result,
            model_registry=models_registry.models,
            score_metrics_registry=scores_registry.classification_metrics, 
            scale_pos_weight=scale_pos_weight
        )
        
        logger.info("Configuring model training for binary classification.")

    elif model_type == "regression" or model_type == "forecasting":
        prompt = prompts.regression_model_training_prompt(
            data_analysis_plan=data_analysis_plan,
            final_data_evaluation_result=final_data_evaluation_result,
            model_registry=models_registry.models,
            score_metrics_registry=scores_registry.regression_metrics

        )

    #----------------Invoke the LLM to get the recommended algorithms, Hyperparameters and evaluation metrics----------------
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
       
    
        # parse the response and extract the recommended algorithms, hyperparameters, and evaluation metrics
    
        response_dict = util.parse_json_string(response.content)

        if response_dict is not None:
            # logger.info(f"Parsed LLM response content into JSON successfully: {response_dict}")
            algos = response_dict.get("selected_algorithms", [])
            logger.info(f"Recommended algorithms and hyperparameters extracted from LLM response: {algos}")

            evaluation_metrics = response_dict.get("evaluation_metrics", {})
            logger.info(f"Recommended evaluation metrics extracted from LLM response: {evaluation_metrics}")
          
            if not algos or not evaluation_metrics:
                raise ValueError("Parsed LLM response content does not contain 'selected_algorithms' or 'evaluation_metrics' keys or they are empty.")
            
            #--------------Train the recommended models and evaluate using the recommended evaluation metrics-----------------------
            metrics = evaluation_metrics.get("metrics", [])
            logger.info(f"Required evaluation metrics: {metrics}\n")

            primary_metrics = [metric.get("metric", None) for metric in evaluation_metrics.get("primary_metric", {})]
            logger.info(f"Primary evaluation metrics: {primary_metrics}\n")

            optimization_metric =  evaluation_metrics.get("optimization_metric", {})['metric'] if evaluation_metrics.get("optimization_metric", {}) else None
            logger.info(f"Optimization evaluation metrics: {optimization_metric}\n\n") 

            other_reports = evaluation_metrics.get("reports", [])
            logger.info(f"Other evaluation reports: {other_reports}\n")

            result = {}
            MODEL_STORE = {}

            for algo in algos:
                algo_name = algo.get("name", "")
                hyperparameters = algo.get("hyperparameters", {})
                # hyperparameters = {}

                # Create a model instance using the algo name and hyperparameters 
                model = util.build_model(algo_name, hyperparameters)

                # Check if the model is tree based and skip scaling if it is, because tree based models do not require feature scaling.

                if algo_name not in models_registry.tree_based_models:
                     logger.info(f"Model {algo_name} is not a tree-based model, applying feature scaling.")
                     columns_to_scale = util.columns_to_scale(X_train)
                     X_train, X_test, X_val = X_train.copy(), X_test.copy() if X_test is not None else None, X_val.copy() if X_val is not None else None
                     X_train_scaled, X_test_scaled, X_val_scaled = util.apply_scaling(X_train, X_test, X_val, scaling_strategy="standard", columns=columns_to_scale)
                else:
                    logger.info(f"Model {algo_name} is a tree-based model, skipping feature scaling.")
                    X_train_scaled, X_test_scaled, X_val_scaled = X_train, X_test, X_val
            

                # Fit the model 
                model = model.fit(X_train_scaled, y_train)
                
                # Store the trained model in the MODEL_STORE for later use 
                MODEL_STORE[algo_name] = model

                # Get the prediction and model score
                predictions = model.predict(X_val_scaled)
                model_score = model.score(X_train_scaled, y_train) # training accuracy for classification, training r2 score for regression

                score_name = "training_accuracy" if model_type in ("classification_multi", "classification_binary") else "training_r2_score"

                result[algo_name] = {
                    "hyperparameters": hyperparameters,
                    # "model": model,
                    "predictions": predictions,
                    f"{score_name}": model_score,
                }
                logger.info(f"Successfully trained the model {algo_name} with hyperparameters: {hyperparameters}. Model score: {model_score}")

                # ----------------------------Evaluate the model using the recommended evaluation metrics---------------------------
                evaluation_results = {}

                is_multiclass = y_train.nunique() > 2

                for metric in metrics:
                    metric_func = scores_registry.metrics.get(metric, None)
                    if not metric_func:
                        logger.warning(f"Metric function for {metric} not found in the registry. Skipping this metric.")
                        continue
                    try:
                        # Classification metrics
                        if any (m in metric for m in ['f1_score', 'precision', 'recall']):
                            avg = "weighted" if is_multiclass else "binary"
                            evaluation_results[f"{metric}"] = metric_func(y_val, predictions, average=avg)
                        
                        # ROC AUC
                        elif 'roc_auc' in metric or "auc" in metric:
                            # if model_type.startswith("classification"):
                            y_pred_proba = model.predict_proba(X_val_scaled)
                            if is_multiclass:
                                evaluation_results[f"{metric}"] = metric_func(y_val, y_pred_proba, multi_class='ovr', average='weighted')
                            else:
                                pos_proba = y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba
                                evaluation_results[f"{metric}"] = metric_func(y_val, pos_proba)

                       
                        
                        # Regression metrics
                        else:
                            evaluation_results[f"{metric}"] = metric_func(y_val, predictions)

    

                    except Exception as e:
                        logger.error(f"Error in calculating metric {metric} for model {algo_name}: {e}")
                        evaluation_results[f"{metric}"] = f"Error in calculating metric: {str(e)}"
                   
                if other_reports:
                    for report in other_reports:
                        report_name = scores_registry.metrics.get(report, None)
                        if report_name:
                            evaluation_results[f"{report}"] = report_name(y_val, predictions)


                logger.info(f"Evaluation results for model {algo_name}: {evaluation_results}")
      
                result[algo_name]["evaluation_results"] = evaluation_results
            
            
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=f"Model training and evaluation completed successfully")],
            "model_training_results": result,
            "algorithm_recommendation": algos,
            "evaluation_metrics_recommendation": evaluation_metrics
            }

    except Exception as e:
        logger.error(f"Error in model training and evaluation: {e}, using fallback logic instead")
        fallback_result = util.fallback_model_training(X_train, y_train, X_val, y_val, model_type)
    
        return {
        **state,
        "messages": state["messages"] + [AIMessage(content=f"Error: Failed to train and evaluate models due to error: {e}")],
        "model_training_results": fallback_result,
        "error": f"Failed to train and evaluate models due to error: {e}",
     

    }
   
#=============================Router Node after data validation to route to model training or error correction========================
def model_train_router(state: MLAgentState) -> str:
    error = state.get("error", None)

    if error:
        logger.info(f"Error detected in data validation: {error}. Routing back to error handler Agent for correction.")
        return "correct_error"
        # return "Data Analyst Agent"
    else:
        logger.info("No error detected in data validation. Routing to model training node.")
        return "train_models"
    


#=============================Model Evaluation Report Generation Node========================================
def generate_evaluation_report(state: MLAgentState) -> MLAgentState:
    model_training_results = state.get("model_training_results", None)
    data_analysis_plan = state.get("data_analysis_plan", "")
    plan = state.get("plan", {})

    prompt = prompts.model_evaluator_prompt(model_training_results, plan, data_analysis_plan)

    response = llm.invoke([HumanMessage(content=prompt)])
    report = response.content if response else None

    if not report:
        logger.warning("Evaluation Report Agent did not return any content in the response.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="Evaluation Report Agent did not return any content in the response.")],
            "evaluation_report": None
        }
    logger.info(f"Models Evaluation Report : {report}")

    post_evaluation_prompt = prompts.post_evaluation_prompt(report)
    content = llm.invoke([HumanMessage(content=post_evaluation_prompt)])

    decision = content.content if content else None

    # parse the decision 
    decision = util.parse_json_string(decision) if decision else None
    logger.info(f"Post Evaluation Decision: {decision}")

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=report)],
        "evaluation_report": report,
        "evaluation_decision": decision
    }

# =============================Router Node after model evaluation to route to hyperparameter tuning, feature engineering or other strategy based on the evaluation report========================================
def post_training_router(state: MLAgentState) -> str:
    decision = state.get("evaluation_decision", {})
    if not decision:
        logger.warning("No evaluation decision found in the state after model evaluation report generation.")
        return END # Later add code to route to human agent or send notification to human for intervention.
    
    next_action = decision.get("next_action", "")
    if next_action == "PROCEED_TO_HYPERPARAMETER_TUNING":
        logger.info("Evaluation decision is to proceed to hyperparameter tuning. Routing to hyperparameter tuning node.")
        return "hyperparameter_tuning"
    
    elif next_action == "FEATURE_ENGINEERING" or next_action == "REDUCE_FEATURES":
        logger.info(f"Evaluation decision is to do {next_action} and model retraining. Routing to feature engineering node.")
        return "feature_engineering"

    elif next_action == "OTHER_STRATEGY":
        logger.info("Evaluation decision is to apply other strategy and retrain the model. Routing to other strategy node.")
        return "other_strategy"
    
    else:
        logger.warning(f"Unknown next_action in evaluation decision: {decision.get('next_action', 'None')}")
        logger.info("Unknown evaluation decision. Routing to END for human intervention.")
        return END
    


#=============================Hyperparameter Tuning Node========================================
def tune_hyperparameters(state: MLAgentState) -> MLAgentState:
    X_train = DATAFRAME_STORE.get("X_train", None)
    y_train = DATAFRAME_STORE.get("y_train", None)
    model_type = state.get("model_type", None)
    

    # Get the recommended algorithms and optimization metrics
    metrics = state.get("evaluation_metrics_recommendation", {})
    optimization_metric = metrics['optimization_metric']["metric"] if metrics else None

    # Get the best performing model 
    evaluation_decision = state.get("evaluation_decision", None)
    model = evaluation_decision.get("model", None) if evaluation_decision else None

    # Tune the hyperparameters 
    logger.info(f"Starting hyperparameter tuning for model: {model} using optimization metric: {optimization_metric}")  

    tuned_model = util.tune_hyperparameters(model, X_train, y_train, optimization_metric, model_type)

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=f"Hyperparameter tuning completed successfully")],
        "best_trial": tuned_model
    }   
    



def feature_engineering(state: MLAgentState) -> MLAgentState:
    pass

def feature_reduction(state: MLAgentState) -> MLAgentState:
    pass

def other_strategy(state: MLAgentState) -> MLAgentState:
    pass

def final_train_evaluation(state: MLAgentState) -> MLAgentState:
    pass


#=============================Final Model Training and Evaluation Node========================================
def final_train_evaluation(state: MLAgentState) -> MLAgentState:
    model_type = state.get("model_type", None)


    # Create a final dataset

    X_train_i = DATAFRAME_STORE.get("X_train", None)
    y_train_i = DATAFRAME_STORE.get("y_train", None)
    X_val_i = DATAFRAME_STORE.get("X_val", None)
    y_val_i = DATAFRAME_STORE.get("y_val", None)
    X_test = DATAFRAME_STORE.get("X_test", None)
    y_test = DATAFRAME_STORE.get("y_test", None)

    # Concatenate the training and validation sets to create a final training set
    X_train_final = pd.concat([X_train_i, X_val_i], axis=0) if X_val_i is not None else X_train_i
    y_train_final = pd.concat([y_train_i, y_val_i], axis=0) if y_val_i is not None else y_train_i

    # Get the best model from the initial training results
    # Get the best performing model 
    evaluation_decision = state.get("evaluation_decision", None)
    model_name = evaluation_decision.get("model", None) if evaluation_decision else None
    metrics = state.get("evaluation_metrics_recommendation", {})

   
   

    # get the tunned hyperparameters from the hyperparameter tuning step
    best_trail = state.get("best_trial", None)  

    if best_trail:
        hyperparameters = best_trail.get("params", {})
        model = util.build_model(model_name, hyperparameters)
        logger.info(f"Best hyperparameters from tuning: {hyperparameters}. Building the final model with these hyperparameters for final training and evaluation.")

    
    else:
        hyperparameters = {}
        logger.warning("No tuned hyperparameters found from the hyperparameter tuning step, proceeding with the model with default hyperparameters or previously set hyperparameters.")
        model = util.build_model(model_name, hyperparameters)


    # retrain the model with the final training set and evaluate on the test set and generate the final evaluation report and insights.


    fitted_model = model.fit(X_train_final, y_train_final) 

    final_evaluation_metrics = {}

    final_evaluation_metrics['model'] = model_name
    final_evaluation_metrics["hyperparameters"] = hyperparameters

   
    final_evaluation_metrics['training_score'] = fitted_model.score(X_train_final, y_train_final)
    predictions = fitted_model.predict(X_test) if X_test is not None else None
    evaluation_metrics = util.evaluate_metrics(
        metrics.get("metrics", []),
        y_test, 
        X_test,
        predictions,
        fitted_model
     
    )
    final_evaluation_metrics.update(evaluation_metrics)
    # for metric in metrics.get("metrics", []):
        # metric_func = scores_registry.metrics.get(metric, None)
        # if not metric_func:
            # logger.warning(f"Metric ")
        # if metric_func:
            # final_evaluation_metrics[f'training_{metric}'] = metric_func(y_train_final, fitted_model.predict(X_train_final))
            # final_evaluation_metrics[f'test_{metric}'] = metric_func(y_test, fitted_model.predict(X_test)) if X_test is not None and y_test is not None else None


    # Add other reports if any
    other_reports = metrics.get("reports", [])

    for report in other_reports:
        report_func = scores_registry.metrics.get(report, None)
        if report_func:
            final_evaluation_metrics[report] = report_func(y_test, fitted_model.predict(X_test)) if X_test is not None and y_test is not None else None

    logger.info(f"Final evaluation metrics on the final training set and test set: {final_evaluation_metrics}")
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=f"Final training and evaluation completed successfully")],
        "final_evaluation_metrics": final_evaluation_metrics
    }





#===============================Forecasting specific nodes
def forecasting(state:MLAgentState) -> MLAgentState:
    pass 


def data_analysis_router(state:MLAgentState) -> MLAgentState:
    # This node will route to different data analysis tools based on the plan created by the planner agent. 
    # It will check the plan and decide which tool to use for data analysis. 
    # For example, if the plan indicates that the data is time series, it will route to time series analysis tool. 
    # If the plan indicates that the data is tabular, it will route to tabular data analysis tool. 
    # The output of this node will be the results from the respective data analysis tool which will be used for further steps in the pipeline. 

    model_type = state.get("model_type", None)
    if not model_type:
        logger.warning("No model type found in the state for data analysis routing.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="No model type found in the state for data analysis routing.")],
        } 

    if model_type in ["forecasting", "time_series", "timeseries_forecasting", "time-series"]:
            return "forecasting_data_analysis"
    
    if model_type in ['classification', 'regression', "classification_binary", "classification_multi"]:
            return "data_analysis"
    else:
        logger.warning(f"Unknown model type '{model_type}' found in the state for data analysis routing.")
        return None
    
            
       
       
       
def forecasting_data_analysis(state: MLAgentState) -> MLAgentState:
    # Get the plan
    attempt = state.get("preprocessing_attempts", 0)
    plan = state.get("plan", {})
    # Get the dataframe filepath from the state
    filepath = state.get("dataframe_filepath", None)
    df = pd.read_csv(filepath)

    basic_data_stats = data_analysis_tools.get_basic_data_stats(df)

    # get the forecasting prompt 
    forecasting_prompt = forecasting_prompts.data_understanding_prompt(plan, basic_data_stats, schema=models.ForecastingModelBasic)

    # Make structure llm
    llm_forecasting = llm.with_structured_output(models.ForecastingModelBasic)

    # Get the structured output from the llm
    try:
        timeseries_info = llm_forecasting.invoke(forecasting_prompt).model_dump()
        logger.info(f"Forecasting Agent has successfully extracted timeseries information: {timeseries_info}")
        return {
            **state,
            "timeseries_info": timeseries_info,
            "messages": state['messages'] + [AIMessage(content=f"Forecasting Agent has successfully extracted timeseries information: {timeseries_info}")]
        }
    except Exception as e:
        logger.error(f"Error in extracting timeseries information: {e}")
        return {
            **state,
            "preprocessing_error": True,
             "preprocessing_attempts": attempt + 1,
             "messages": state['messages'] + [AIMessage(content=f"Error in extracting timeseries information: {str(e)}")]
        }
    
    
    


def forecasting(state: MLAgentState) -> MLAgentState:
    # Get the structured data preprocessing plan from the state 
    data_preprocessing_plan_structured = state.get("data_preprocessing_plan_structured", {})


    #======================= Prepare the data for forecasting model============================================.

    # get the timeseries information from the structured data preprocessing plan
    timeseries_info= data_preprocessing_plan_structured.get("timeseries", {})

    datetime_column = timeseries_info.get("date_column")
    logger.info(f"Datetime column extracted from the data preprocessing plan: {datetime_column}")
    
    series_frequency = timeseries_info.get("series_frequency").upper()
    if series_frequency == "M":
        series_frequency = "MS" # for monthly frequency, we will use the start of the month for resampling to ensure the datetime column is continuous.
    logger.info(f"Series frequency extracted from the data preprocessing plan: {series_frequency}")

    horizon = timeseries_info.get("forecast_horizon")
    logger.info(f"Forecasting horizon extracted from the data preprocessing plan: {horizon}")

    forecast_variable = data_preprocessing_plan_structured.get("target_column", None) # later we can also allow the forecast variable to be specified in the timeseries section of the plan.
    logger.info(f"Forecast variable extracted from the data preprocessing plan: {forecast_variable}")

    # Load the dataframe from the DATAFRAME_STORE using the filepath stored in the state
    filepath = state.get("dataframe_filepath", None)
    df = util.read_data(filepath)
    logger.info(f"Dataframe loaded successfully from {filepath} for forecasting model preparation.")

    # Remove the duplicate rows if any
    df = df.drop_duplicates()
    logger.info("Duplicate rows removed from the dataframe for forecasting model preparation.")

    # remove the rows with missing values in the datetime column
    df = df.dropna(subset=[datetime_column])
    logger.info("Rows with missing values in the datetime column removed.")


    # Determine single or multiple series 
    result = timeseries_util.detect_single_or_multiple_timeseries(
        df, 
        datetime_column=datetime_column, 
        series_frequency=series_frequency
        )
    logger.info(f"Timeseries detection result: {result}")

    series_type = result.get("series_type")
    is_all_dates_unique = result.get("all_dates_unique", False)
    is_datetime_continous = result.get("datetime_continuous", False)
    
    # Convert the datetime column to datetime
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_column]):
        df[datetime_column] = pd.to_datetime(df[datetime_column], errors='coerce') # Convert to datetime, coerce errors to NaT


    # ---------------------------------------------Case 1. Single Series ------------------------------------------------------------
    
    # Single series and continous datetime column.
    if series_type =="single" and is_datetime_continous:
        logger.info("Detected single series with continous datetime column.")


        # Split the data 
        train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                            df, 
                                                                            datetime_column, 
                                                                            horizon=horizon, 
                                                                            series_frequency=series_frequency)

        # Start Simple modeling. 
        try:
            forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                train_val_df=train_val_df,
                rolling_dates=rolling_dates,
                datetime_column=datetime_column,
                series_frequency=series_frequency,
                target_column=forecast_variable,
                horizon=horizon
                )
            DATAFRAME_STORE["train_val_df"] = train_val_df
            DATAFRAME_STORE["test_df"] = test_df
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                "model_training_results": forecast
            }
        except Exception as e:
            logger.error(f"Error in forecasting pipeline: {e}")
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")]
            }
                    
                

    # Single series but datetime column is not continuous.  
    elif series_type == "single" and not is_datetime_continous:
        logger.info("Detected single series but datetime column is not continuous." )

        # Case where no exogenous varibles exists.
        if len(df.columns) == 2: 
            # Aggregate the data to the frequency specifies in the timeseris
            agg_func = aggregation_map.AGGREGATION_MAP.get(forecast_variable.lower(), "sum")
            df = df.resample(series_frequency, on=datetime_column).agg({forecast_variable: agg_func}).reset_index()

            # Check if the datetime column is now continous after resampling
            is_date_time_continous = timeseries_util.check_if_datetime_is_continuous(df[datetime_column], expected_freq=series_frequency)
            if is_date_time_continous:
                logger.info("Datetime column is now continous after resampling.")

                # Logic for modeling here
                # Split the data 
                train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                                    df, 
                                                                                    datetime_column, 
                                                                                    horizon=horizon, 
                                                                                    series_frequency=series_frequency)
                # Start Simple modeling.
                try:
                    forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                        train_val_df=train_val_df,
                        rolling_dates=rolling_dates,
                        datetime_column=datetime_column,
                        series_frequency=series_frequency,
                        target_column=forecast_variable,
                        horizon=horizon
                        )
                    DATAFRAME_STORE["train_val_df"] = train_val_df
                    DATAFRAME_STORE["test_df"] = test_df
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                        "model_training_results": forecast
                    }
                except Exception as e:
                    logger.error(f"Error in forecasting pipeline: {e}")
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")]
                    }   
            else:
                logger.info(f"Is datetime column still not continous after resampling? {is_date_time_continous}")
                return{
                    **state,
                    "messages": state["messages"] + [AIMessage(content=f"Is datetime column still not continous after resampling? {is_date_time_continous}. Please check the datetime column and resampling frequency.")]
                }

          
        # Case where exogenous varibales exist, 
        elif len(df.columns) > 2:

            df = timeseries_util.preprocess_single_exogenous_timeseries(
                df,
                datetime_column=datetime_column,
                target_column=forecast_variable,
                series_frequency=series_frequency
            )

            # Check if the datetime column is now continous after resampling
            is_date_time_continous = timeseries_util.check_if_datetime_is_continuous(df[datetime_column], expected_freq=series_frequency)
            
            if is_date_time_continous:
                logger.info("Datetime column is now continous after resampling.")

                # Split the data 
                train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                                    df, 
                                                                                    datetime_column, 
                                                                                    horizon=horizon, 
                                                                                    series_frequency=series_frequency)
                # Start Simple modeling. 
                try:
                    forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                        train_val_df=train_val_df,
                        rolling_dates=rolling_dates,
                        datetime_column=datetime_column,
                        series_frequency=series_frequency,
                        target_column=forecast_variable,
                        horizon=horizon
                        )
                    DATAFRAME_STORE["train_val_df"] = train_val_df
                    DATAFRAME_STORE["test_df"] = test_df
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                        "model_training_results": forecast
                    }
                except Exception as e:
                    logger.error(f"Error in forecasting pipeline: {e}")
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")]
                    }
            else:
                logger.info(f"Is datetime column still not continous after resampling? {is_date_time_continous}")



        
    
def forecasting_prep_and_training(state: MLAgentState) -> MLAgentState:
    # Get the structured data preprocessing plan from the state 
    timeseries_info = state.get("timeseries_info", {})


    #======================= Prepare the data for forecasting model============================================.

    datetime_column = timeseries_info.get("date_column")
    logger.info(f"Datetime column extracted from the data preprocessing plan: {datetime_column}")
    
    series_frequency = timeseries_info.get("series_frequency").upper()
    if series_frequency == "M":
        series_frequency = "MS" # for monthly frequency, we will use the start of the month for resampling to ensure the datetime column is continuous.
    logger.info(f"Series frequency extracted from the data preprocessing plan: {series_frequency}")

    horizon = timeseries_info.get("forecast_horizon")
    logger.info(f"Forecasting horizon extracted from the data preprocessing plan: {horizon}")

    forecast_variable = timeseries_info.get("target_column", None) # later we can also allow the forecast variable to be specified in the timeseries section of the plan.
    logger.info(f"Forecast variable extracted from the data preprocessing plan: {forecast_variable}")

    # Load the dataframe from the DATAFRAME_STORE using the filepath stored in the state
    filepath = state.get("dataframe_filepath", None)
    df = util.read_data(filepath)
    logger.info(f"Dataframe loaded successfully from {filepath} for forecasting model preparation.")

    # Remove the duplicate rows if any
    df = df.drop_duplicates()
    logger.info("Duplicate rows removed from the dataframe for forecasting model preparation.")

    # remove the rows with missing values in the datetime column
    df = df.dropna(subset=[datetime_column])
    logger.info("Rows with missing values in the datetime column removed.")


    # Determine single or multiple series 
    result = timeseries_util.detect_single_or_multiple_timeseries(
        df, 
        datetime_column=datetime_column, 
        series_frequency=series_frequency
        )
    logger.info(f"Timeseries detection result: {result}")

    series_type = result.get("series_type")
    is_all_dates_unique = result.get("all_dates_unique", False)
    is_datetime_continous = result.get("datetime_continuous", False)
    
    # Convert the datetime column to datetime
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_column]):
        df[datetime_column] = pd.to_datetime(df[datetime_column], errors='coerce') # Convert to datetime, coerce errors to NaT


    # ---------------------------------------------Case 1. Single Series ------------------------------------------------------------
    
    # Single series and continous datetime column.
    if series_type =="single" and is_datetime_continous:
        logger.info("Detected single series with continous datetime column.")


        # Split the data 
        train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                            df, 
                                                                            datetime_column, 
                                                                            horizon=horizon, 
                                                                            series_frequency=series_frequency)
        if not rolling_dates:
            return{
                **state,
                "messages": state["messages"] + [AIMessage(content=f"No rolling dates generated for walk forward validation. Data is likely too small for the specified forecast horizon of {horizon}. Please check the data and try again with a smaller forecast horizon.")],
                "model_training_results": None
            }

        # Start Simple modeling. 
        try:
            forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                train_val_df=train_val_df,
                rolling_dates=rolling_dates,
                datetime_column=datetime_column,
                series_frequency=series_frequency,
                target_column=forecast_variable,
                horizon=horizon
                )
            DATAFRAME_STORE["train_val_df"] = train_val_df
            DATAFRAME_STORE["test_df"] = test_df
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                "model_training_results": forecast
            }
        except Exception as e:
            logger.error(f"Error in forecasting pipeline: {e}")
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")],
                'model_training_results': None
            }
                    
                

    # Single series but datetime column is not continuous.  
    elif series_type == "single" and not is_datetime_continous:
        logger.info("Detected single series but datetime column is not continuous." )

        # Case where no exogenous varibles exists.
        if len(df.columns) == 2: 
            # Aggregate the data to the frequency specifies in the timeseris
            agg_func = aggregation_map.AGGREGATION_MAP.get(forecast_variable.lower(), "sum")
            df = df.resample(series_frequency, on=datetime_column).agg({forecast_variable: agg_func}).reset_index()

            # Check if the datetime column is now continous after resampling
            is_date_time_continous = timeseries_util.check_if_datetime_is_continuous(df[datetime_column], expected_freq=series_frequency)
            if is_date_time_continous:
                logger.info("Datetime column is now continous after resampling.")

                # Logic for modeling here
                # Split the data 
                train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                                    df, 
                                                                                    datetime_column, 
                                                                                    horizon=horizon, 
                                                                                    series_frequency=series_frequency)
                # Start Simple modeling.
                try:
                    forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                        train_val_df=train_val_df,
                        rolling_dates=rolling_dates,
                        datetime_column=datetime_column,
                        series_frequency=series_frequency,
                        target_column=forecast_variable,
                        horizon=horizon
                        )
                    DATAFRAME_STORE["train_val_df"] = train_val_df
                    DATAFRAME_STORE["test_df"] = test_df
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                        "model_training_results": forecast
                    }
                except Exception as e:
                    logger.error(f"Error in forecasting pipeline: {e}")
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")],
                        'model_training_results': None
                    }   
            else:
                logger.info(f"Is datetime column still not continous after resampling? {is_date_time_continous}")
                return{
                    **state,
                    "messages": state["messages"] + [AIMessage(content=f"Is datetime column still not continous after resampling? {is_date_time_continous}. Please check the datetime column and resampling frequency.")],
                    "model_training_results": None  
                }

          
        # Case where exogenous varibales exist, 
        elif len(df.columns) > 2:

            df = timeseries_util.preprocess_single_exogenous_timeseries(
                df,
                datetime_column=datetime_column,
                target_column=forecast_variable,
                series_frequency=series_frequency
            )

            # Check if the datetime column is now continous after resampling
            is_date_time_continous = timeseries_util.check_if_datetime_is_continuous(df[datetime_column], expected_freq=series_frequency)
            
            if is_date_time_continous:
                logger.info("Datetime column is now continous after resampling.")

                # Split the data 
                train_val_df, test_df, _, _, rolling_dates = timeseries_util.split_timeseries_data(
                                                                                    df, 
                                                                                    datetime_column, 
                                                                                    horizon=horizon, 
                                                                                    series_frequency=series_frequency)
                # Start Simple modeling. 
                try:
                    forecast = timeseries_util.simple_recursive_forecasting_pipeline(
                        train_val_df=train_val_df,
                        rolling_dates=rolling_dates,
                        datetime_column=datetime_column,
                        series_frequency=series_frequency,
                        target_column=forecast_variable,
                        horizon=horizon
                        )
                    DATAFRAME_STORE["train_val_df"] = train_val_df
                    DATAFRAME_STORE["test_df"] = test_df
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content="Model training with 5 folds walking forward validation is completed.")],
                        "model_training_results": forecast
                    }
                except Exception as e:
                    logger.error(f"Error in forecasting pipeline: {e}")
                    return {
                        **state,
                        "messages": state["messages"] + [AIMessage(content=f"Error in forecasting pipeline: {str(e)}")],
                        "model_training_results": None
                    }
            else:
                logger.info(f"Is datetime column still not continous after resampling? {is_date_time_continous}")



           
    
# Create a node to generate evaluation report and insights from the model evaluation results

def generate_forecasting_models_evaluation_report(state: MLAgentState) -> MLAgentState:
    model_training_results = state.get("model_training_results", None)
    if not model_training_results:
        logger.warning("No model training results found in the state for evaluation report generation.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="No model training results found in the state for evaluation report generation.")],
            "evaluation_report": None,
            "evaluation_decision": None
        }
   
    plan = state.get("plan", {})

    prompt = forecasting_prompts.forecasting_model_evaluator_prompt(model_training_results, plan)

    response = llm.invoke([HumanMessage(content=prompt)])
    report = response.content if response else None

    if not report:
        logger.warning("Evaluation Report Agent did not return any content in the response.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="Evaluation Report Agent did not return any content in the response.")],
            "evaluation_report": None
        }
    logger.info(f"Models Evaluation Report : {report}")

    post_evaluation_prompt = prompts.post_evaluation_prompt(report)
    content = llm.invoke([HumanMessage(content=post_evaluation_prompt)])

    decision = content.content if content else None

    # parse the decision 
    decision = util.parse_json_string(decision) if decision else None
    logger.info(f"Post Evaluation Decision: {decision}")

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=report)],
        "evaluation_report": report,
        "evaluation_decision": decision
    }
    
    


def full_train_forecasting_model(state: MLAgentState) -> MLAgentState:

    # get the evaluation decision from the state
    evaluation_decision = state.get("evaluation_decision", {}) 
    if not evaluation_decision:
        logger.warning("No evaluation decision found in the state for full model training.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="No evaluation decision found in the state for full model training.")],
            "final_evaluation_metrics": None
        } 
    action = evaluation_decision.get("next_action", None)
    time_series_info = state.get("timeseries_info", {})

    if action == "PROCEED_TO_HYPERPARAMETER_TUNING": 
        # extract the best model 
        suggested_model = evaluation_decision.get("model", "RandomForestRegressor") # default to random forest if no model is specified in the decision

        # get the train  and test dataframes from the DATAFRAME_STORE
        train_df = DATAFRAME_STORE.get("train_val_df", None)
        test_df = DATAFRAME_STORE.get("test_df", None)

        # Train the full model
        try:
            full_model_forecast_metrics = timeseries_util.simple_recursive_forecasting_final(
                train_val_df=train_df,
                test_df=test_df,
                datetime_column=time_series_info.get("date_column"),
                target_column=time_series_info.get("target_column"),
                series_frequency=time_series_info.get("series_frequency", "D"),
                model=suggested_model,
                horizon=time_series_info.get("forecast_horizon", 7)
            )
            logger.info(f"Full model training is completed. Forecasting metrics: {full_model_forecast_metrics}")
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=f"Full model training is completed. Forecasting metrics: {full_model_forecast_metrics}")],
                "final_evaluation_metrics": full_model_forecast_metrics
            }
        except Exception as e:
            logger.error(f"Error in full model training: {e}")
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=f"Error in full model training: {str(e)}")],
                "final_evaluation_metrics": None
            }


    else:
        logger.info("Evaluation decision is not to proceed to hyperparameter tuning. Skipping full model training.")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content="Evaluation decision is not to proceed to hyperparameter tuning. Skipping full model training.")]
        }
    
    

    
    
    
    
    
    

    
    
    
    
    
    
    
    
    
    

    
    
    
    
       
       
       
       
       
       
       
    

    
    
    
    

    



        


























if __name__ == "__main__":
    print(llm.invoke('hi'))







