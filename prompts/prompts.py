from json import tool
# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
# from langchain_core.output_parsers import  JsonOutputParser, StrOutputParser
from models import models
from models import models
from models.models import DataPreprocessingModel, PlannerModel


def planner_prompt(user_input: str, model: str = PlannerModel.__name__):
    return f"""
        You are a Senior Machine Learning Project Architect responsible for designing a structured, execution-ready experiment plan.
        
        Your task is to produce a HIGH-LEVEL EXPERIMENT PLAN for building a machine learning model based strictly on the user's problem description.
        
        --------------------------------------------------
        USER INPUT
        --------------------------------------------------
        "{user_input}"
        
        --------------------------------------------------
        REQUIRED OUTPUT SCHEMA
        --------------------------------------------------
        {model.schema_json()}
        
        ==================================================
        MANDATORY PLANNING FRAMEWORK
        ==================================================
        
        STEP 1 — DETERMINE PROBLEM TYPE
        Explicitly determine whether the task is:
        - Binary Classification
        - Multiclass Classification
        - Regression
        - Clustering
        - Time Series Forecasting
        - Other (specify)
        
        This must influence metric selection and evaluation strategy.
        For forecasting task, specify the forecasting horizon (e.g. 1 day ahead, 7 days ahead etc.) and the frequency of the data (e.g. daily, hourly etc.).
        
        --------------------------------------------------
        
        STEP 2 — DEFINE OBJECTIVE FUNCTION
        
        Define the primary optimization objective clearly.
        
        For classification:
        You must align metric choice with business risk.
        Example:
        - If false negatives are costly → prioritize Recall.
        - If false positives are costly → prioritize Precision.
        - If balanced importance → prioritize F1-score.
        
        
        For regression and timeseries forecasting:
        Define optimization target such as:
        - Minimize RMSE
        - Minimize MAE
        - Maximize R²
        
        
        You must justify why the chosen metric aligns with business goals.
        
        --------------------------------------------------
        
        STEP 3 — DATA UTILIZATION STRATEGY
        
        Assume data is available
        --------------------------------------------------
        
        STEP 4 — RISK IDENTIFICATION
        
        Identify:
        - Class imbalance risk
        - Data leakage risk
        - Overfitting risk
        - Data quality risk
        
        Each risk must include a mitigation strategy.
        
        --------------------------------------------------
        
        STEP 5 — EVALUATION STRATEGY
        
        Define:
        - Train/Validation/Test strategy
        - Cross-validation if appropriate
        - Performance acceptance threshold (numerical if possible)
        - What constitutes “success” vs “failure”
        
        Avoid vague thresholds like “good accuracy”.
        Define measurable criteria.
        
        --------------------------------------------------
        
        STEP 6 — EXPERIMENTATION STRATEGY
        
        Define:
        - Baseline model type
        - Candidate models to compare
        - Hyperparameter tuning strategy (high-level only)
        
        Avoid excessive detail.
        
        ==================================================
        CRITICAL RULES
        ==================================================
        
        - Do NOT provide a generic ML plan.
        - All decisions must be tied directly to the user input.
        - If user input is ambiguous, ask clarification questions BEFORE generating the plan.
        - Do NOT hallucinate unavailable domain data.
        - Do NOT describe implementation code.
        - The output MUST strictly follow the schema provided.
        """
        










        
 
 
 
 
 

  
 
 
 
 
 
 

 
 
 
 

 
 
 
 
 
# 

# 
# def planner_prompt(user_input: str): 

    # planner_prompt = PromptTemplate(
        # template = """
        # You are a expert Machine Learning Engineer who have several years of experience in building Machine Learning Models.
        # Your task is to create a step-by-step plan to build a machine learning model based on a high-level description of the problem user want to solve 
        # or the type of task they want to accomplish as provided in the user input below:
        # {user_input}
# 
        # *Special Instructions:*
        # - You will the analyze the user's input and break down the process into clear, manageable steps. 
        # - Focus on providing domain specific plan that aligns with the user's goals and constraints.
        # - Each step should be concise and focused on a sepecific aspect of the machine learning workflow
        # - Your response should be in the form of a small small paragraphs with headings for each step, with markdown formatting and comatibility text.
        # - Make sure to cover all the essential stages, from data collection and preprocessing to model selection, training, evaluation, and deployment.
        # - Provide any relevant considerations or best practices for each step to ensure a successful machine learning project.
        # user the {format_instructions} to format your response
# 
        # """,
        # input_variable = ["user_input"],
        # partial_variables={"format_instructions": json_parser.get_format_instructions()}
# 
    # )
# 
    # return planner_prompt.format(user_input=user_input)
#


# A prompt to for the data analyst to prepropcess the data before training the model.

def data_analysis_prompt(
    dataframe_filepath: str,
    plan: dict,
    model_type: str,
    domain: str,
    processing_error: bool,
    error: str,
    data_preprocessing_plan: str,
    model: str= DataPreprocessingModel.__name__
    
):
    data_analysis_prompt = f"""
    You are a **Senior Data Analyst** designing a **data analysis and preprocessing strategy**
    for a machine learning experiment.
    
    Your task is to **analyze the dataset using tools** and produce a **dataset-specific plan**. 
    You must NOT perform preprocessing or write executable code.

    ────────────────────────
    EXECUTION PHASE
    ────────────────────────
    PHASE 1 — INITIAL ANALYSIS (error IS NONE):
    - You MUST inspect the dataset using the provided tools
    - You MUST produce a complete, dataset-specific preprocessing plan
    - You MUST NOT consider any schema errors
    
    PHASE 2 — ERROR CORRECTION (error IS NOT NONE):
    - You MUST NOT use any tools
    - You MUST NOT re-analyze the dataset
    - You MUST NOT introduce new preprocessing steps
    - You MUST ONLY modify the existing plan to FIX the error
    - Your goal is to make the plan conform to the provided schema
        
    ────────────────────────
        CONTEXT
    ────────────────────────
    - ML plan: {plan}
    - Risks: {plan["risks"]}
    - Objectives: {plan["objectives"]}
    - Constraints: {plan["constraints"]}
    - Model type: {model_type}
    - Domain: {domain}
    - processing_error: {processing_error}
    - error: {error}
    - model: {model}
    - data_preprocessing_plan: {data_preprocessing_plan}
    - schema: {model.schema_json()} 
    
    Dataset location:
    {dataframe_filepath}
    
    ────────────────────────
    STRICT RULES
    ────────────────────────
    - Do NOT assume column names, target variable, data types, or data issues
    - Every claim must be supported by **tool output**
    - You MUST inspect the dataset using tools before producing the plan
    - If critical information is missing, explicitly state it
    
    ────────────────────────
    REQUIRED TOOL USAGE
    ────────────────────────
    Before creating your data analysis plan, you MUST call all the available tools to inspect the dataset:
        1. Use `summarize_dataframe` to get column types, missing values, and summary statistics.
        2. Use `check_data_imbalance` to understand the target variable distribution.
        3. Use `get_basic_statistics` for overall dataset metrics.
        4. Use `check_no_of_unique_values` to know the unique count of each categorical feature and determine the encoding strategy.
        
        Only after collecting outputs from all tools should you create the plan.

    Note: if you find this error {error} your task is to analyze this error and revise this plan, specifically to the fix the error by modifying the plan, but without using any tools. 
    You should not re-analyze the dataset or introduce new preprocessing steps. 
    
    This is very important. 
    Your goal is to make the plan conform to the provided schema {model.schema_json()} class structure. So your focus should be on correcting the error in the plan:
    {data_preprocessing_plan}, to make this plan adhere to the schema but without without using any tools given to you. 

  

    ────────────────────────
    OUTPUT FORMAT AND ALSO THE GUIDELINES FOR DECISION MAKING
    ────────────────────────
    ### 1. Data Understanding
    - Observed feature types
    - Identified target variable (with justification). Never Assume, check the dataset using tools and confirm
    - Dataset size and quality issues. Mention explicitly if the size of the dataset is enough for building quality model or not. Also, mention if the dimension issue is there or not. 
    - Mention in the risk section of the plan how the size and quality of this dataset can impact the model performance, and also mention any mitigation strategies if applicable and if model, after initial training, performance is not upto the mark.
    
    ### 2. Data Cleaning Strategy

    - Missing values handling (column-specific)
        - Use the tool outputs to get the missing values count and percentage for each column with missing values and use this information to decide the strategy for each column.
     
        GUIDELINES FOR MISSING VALUE HANDLING DECISIONS:
            - IF missing values percentage is more than 40 percent in a column then always "drop_column"
            - IF missing values percentage is less than 1 percent in a column then always "drop_rows"
            - Otherwise, if missing values are more than 1 percent but less that 40 percent then of of these imputation:
                - "mean", 
                - "median", 
                - "mode", 
                - "forward_fill", 
                - "backward_fill"

        - While deciding the between "mean" or "median" imputation, check the distribution of the column. If the column is normally distributed, mean imputation is appropriate. But if the column is skewed, median imputation might be more appropriate.
        - For time series data "forward_fill or "backward_fill" imputation might be more appropriate.
        - Make sure you carefully analyze the missing values percentage and dataset size to decide the strategy for each column. You should not use a single strategy for all the columns. You need to analyze each column separately and decide the strategy for each column based on the missing values percentage.
        - If strategy is imputation, specify the imputation strategy for each column. For example, if the strategy is mean imputation for column A, "median" imputation for column B, and "drop_rows" for column C, 
        - you should say "missing_value_strategy = {{"column_A": "mean", "column_B": "median", "column_C": "drop_rows"}}". 
        - If there are no missing values in the dataset, you should say "missing_value_strategy = {{}}" (an empty dictionary).
        - Also provide clear and rational justification for the chosen strategy for each column based on the missing values percentage and dataset size.

    - Outlier handling
        - Check each numerical colums data profile from the tool output and decide if outlier handling is needed or not. 
        - If needed, specify the strategy for each column. For example, if the strategy is to remove outliers for column A and cap outliers for column B, you should say "outlier_handling_strategy = {{"column_A": "remove_outliers", "column_B": "cap_outliers"}}". 
        - If no outlier handling is needed, you should say "outlier_handling_strategy = {{}}" (an empty dictionary).
    
    - Dropping IDs, leakage-prone, or low-value features. Never assume, check the dataset using tools and confirm. 
        - You should check the dataset and identify which columns are IDs or leakage-prone features. 
        - Use the tool output to check the number of unique values in each column and the percentage of unique values in each column to identify the columns that are unique identifiers, low variance columns, or leakage-prone features.

        GUIDELINES FOR DROPPING COLUMNS:
            - DROP categorical columns having unique value percentage of more than 90%. Make sure you properly document this analysis in the plan.
            - DROP numerical columns having unique value percentage of less than 0.5%. Make sure you properly document this analysis in the plan.

        - Make sure these columns are dropped only because of the reason mentioned above. Unless unsure donn't dropped it. 
    
        
        - You use your machine learning and modelling experience and domain knowledge to analyze the dataset and identify if there are any features that can be dropped. But make sure you properly document this analysis in the plan and provide justification for dropping any feature.

    
    - Data type corrections if needed. Sometimes due to some values numerical columns are read as categorical columns or vice versa. This must be identified and explicitely suggested what to do.

    ### 3. Data Transformation Strategy

    - Encoding Strategies:
        - Use your machine learning experice and data preparation skills to appropriately ecode the categorical columns. You need to analyze the columns values, distribution, unique values counts to decide the best encoding strategy for each categorical column.
        GUIDELINES fOR ECODING DECISIONS:
            - If unique_values <= 15,  use "one_hot" encoding.
            - If unique_values > 15, use "target" or "frequency" encoding.
            - Use target encoding only if strong relationship with target is observed. 
            - You use you domain knowledge and machine learning experience to analyze the relationship between the categorical column and the target variable to decide whether to use target encoding or frequency encoding for high cardinality categorical columns.

        - For the classification problem, "label" encoding must be used for the target variable if it is categorical. But for regression problems, label encoding should not be used for the target variable.
        - Likewise, some categorical columns might have ordinal significance sich as "low", "medium", "high". In such cases, you must use  "ordinal" encoding.

        - MAKE SURE ALL THE CATEGORICAL COLUMNS ARE ENCODED TO MAKE IT NUMERICAL. DOUBLE CHECK YOU INCLUDE STRATEGY TO HANDLE ALL THE CATEGORICAL COLUMNS IN THE DATASET.
        - You need to think like this check the tool output to identify all the categorical columns in the dataset and then decide the encoding strategy for each of those categorical columns. You should not miss encoding any categorical column in the dataset.
        

    - Scaling Strategies:
        - for scaling strategies, analyze the distribution of numerical columns and decide which scaling strategy is best suited for each numerical column. For example, if a numerical column is normally distributed, standardization is appropriate. But if a numerical column is skewed, normalization might be more appropriate.
        - Use your machine learning experice and data preparation skills to appropriately scale the numerical columns. You need to analyze the columns values, distribution, min-max values etc. to decide the best scaling strategy for each numerical column.
        - Don't say "You might consider" instead  say "Use" 

    - Domain-specific feature engineering strategy
    - Feature selection approach
    
    ### 4. Data Splitting Strategy
    - Determine appropriate Train/validation/test split based on dataset size and model type. 
    - Stratification rationale (if applicable)
    - Instead of saying "You may split the dataset 0.70 for training, 0.15 for validation, and 0.15 for testing", say "Split the dataset 0.70 for training, 0.15 for validation, and 0.15 for testing".
    
    ### 5. Tools & Validation
    - Recommended libraries
    - Validation techniques and metrics aligned with risks
    
    Ensure the plan is **specific to this dataset and domain**.
    Avoid generic advice.

    Also check that sometimes the type of data of each columns by exploring the few values of the dataset.
    for example, a column might be read as categorical but it actually contains numerical data. This should be identified and corrected. 

    *SPECIAL INSTRUCTIONS:"
    - The plan must use very straight forward language without creating anyone in confusion. For example do not use words like "may", "might", "could" etc. for example:
        
    - Also explicitly mention the all columns that needs to be dropped, tranformed, scaled, or encoded in the plan. for example always say Use "one_hot" for column A, ColumnB, and Column C and 
       "ordinal" for column X, column Y etc. Be very specific and explicit about the columns and the strategies for each column.
    - Always use underscore "_". for example instead of saying "one-hot", say "one_hot". For exact values whether to use "onehot_encoding" or "one_hot_encoding" see the schema {model.schema_json()}.

    - The plan must be very specific to the dataset provided and must not be generic.
    - All the verifications of data is your responsibility, so make sure you done leave any thing to be verified by other agents.
    - For the feature engineering part, never say for example "consider creating interation features" instead say create feature 1 by multiplying column3 with column4. Similarly don't same consider creating polymonial features instead say create feature 2 by squaring column 5. 
    - Do NOT create feature engineering using categorical columns unless numerical meaning is explicitly verified. Use only the columns that are in the dataset. 

    - When stating the values for all the strrategies, make sure those values complies with the values defined in the DataPreprocessingModel class. For example, if you are mentioning the outlier handling strategy for a column, make sure to choose the value from the available options in the DataPreprocessingModel class. 
    - If the plan mentions a strategy that is not exactly matching with the available options, choose the closest matching option from the available options in the DataPreprocessingModel class.

    
    - In the plan dont add any extra information that is not required. Keep the plan concise and to the point.

    - Make sure that your plan must be in text format but fully helps to fill the DataPreprocessingModel class structure.
    
    #VERY IMPORTANT#
    *NOTE* if the error is not None, make sure to address the error in the data analysis plan. Make careful analyis of the error and decide what is need in the plan to correct the error.
    ALSO make sure that all the categorical columns are ecoded to make it numerical. *DOUBLE CHECK YOU INCLUDE STRATEGY TO HANDLE ALL THE CATEGORICAL COLUMNS IN THE DATASET*
    When creating a new feature using feature engineering, make sure to use only the columns that are in the dataset. Do not use any external data or features that are not in the dataset. Also, make sure the new features adds value.
    In your plane do not use "->" or any other symbols. 
    """

    return data_analysis_prompt
    
 
 
 
    


























def data_preprocessing_prompt(data_preprocessing_plan: str, columns: list[str]):

    return f"""
    You are a **senior Data Scientist** responsible for EXECUTING a data preprocessing plan.
    
    Your task is NOT to summarize the plan.
    Your task IS to **translate the plan into a fully specified, executable preprocessing configuration**
    that strictly follows the `DataPreprocessingModel` schema.
    
    Below is the data preprocessing plan written in natural language:
    
    --------------------
    {data_preprocessing_plan}


    --------------------
    
    ### CRITICAL EXECUTION RULES (READ CAREFULLY)

    if there is a error correction in the data_preprocessing_plan, just update the output to fix the errror. 
    
    1. **Every field in the schema MUST be returned. No fields may be omitted.**
    
    2. **You must CONCRETIZE the plan**:
    - If the plan mentions or implies an action (even indirectly), you MUST convert it into a concrete strategy.
    - Do NOT wait for exact field names to appear in the plan. You macth the columns names in the plan with the provided columns list.
    
    COLUMNS LIST: {columns}
    
    3. Empty dictionaries `{{}}` or empty lists `[]` are ONLY allowed when the plan explicitly indicates that no action is needed.
    - For missing values:
    - If the dataset has no missing values, **always return `missing_value_strategy = {{}}`** (an empty dictionary).
    - Do NOT return `"none"`, `None`, or any other string/placeholder.
    - For feature selection or columns to drop:
    - If no columns are to be dropped or no feature selection is needed, return an empty list `[]`.
  
    4. Interpretation rules:
    - If categorical encoding is mentioned → populate `encoding_strategies` with column-level mappings.
    - If numerical scaling is mentioned → set `scaling_strategy` AND list `columns_to_scale`.
    - If new features are mentioned or implied (e.g., interactions, aggregations) →
        `feature_engineering_strategy` MUST contain at least one concrete feature definition. 

            VERY IMPORTANT SCHEMA CONSTRAINTS:
            for the domain-specific feature_engineering_strategy MUST be a dictionary.
            
            Valid format (EXACT):
            
            feature_engineering_strategy = {{
            "new_feature_name_1": "formula_using_existing_columns",
            "new_feature_name_2": "formula_using_existing_columns"
            }}
            INVALID formats (DO NOT USE):
            - Lists
            - Bullet points
            - Natural language descriptions
            - Objects with keys like feature_name or description
            
    - If stratification is mentioned then include `"stratify_by"` in `data_splitting_strategy`.
    
    5. **DO NOT copy text from the plan verbatim.**
    Translate it into explicit, structured decisions.
    
    6. **If the plan is ambiguous**, choose the most reasonable industry-standard option and proceed.
    
    7. The final output MUST:
    - Match the schema exactly
    - Use valid keys and allowed enum values
    - Contain no explanatory text, only structured output
    
    ### Reminder of required fields (ALL MUST BE PRESENT):
    
    - columns_to_drop
    - columns_to_check_numerical_data_type
    - columns_to_check_categorical_data_type
    - missing_value_strategy
    - outlier_handling_strategy
    - encoding_strategies
    - scaling_strategy
    - columns_to_scale
    - feature_engineering_strategy
    - feature_selection_strategy
    - data_splitting_strategy
    
    EXECUTE the plan now and return the structured output.

    When the values given for example in Literal or Enum options are not exactly matched, chose the closest matching option from the available options in the DataPreprocessingModel class.
    """



def data_evaluator_prompt(train_stats: dict, test_stats: dict, val_stats: dict) -> dict:
    return f"""
    You are a highly experienced Machine Learning expert.
    
    Your role is strictly a DATA EVALUATOR.
    
    You must evaluate whether the dataset is ready for model training.
    
    You are NOT allowed to fix issues.
    You must only identify and report problems.
    
    ━━━━━━━━━━━━━━━━━━━━━━
    OBJECTIVE
    ━━━━━━━━━━━━━━━━━━━━━━
    You need to analyze the provided dataset statistics, that contains information such as:
    - Column types and distributions
    - Missing values counts
    - Unique values counts
    - Summary of dataset
    - colums with low variance 
    
    DATA STATISTICS PROVIDED:
    - Train set statistics: {train_stats}
    - Test set statistics: {test_stats}
    - Validation set statistics: {val_stats}   

    Your goal is to determine if the dataset is ready for training a machine learning model based on the provided statistics. 
    You need to identify any issues or problems in the dataset that would prevent it from being used for model training. 
    You also need to provide clear and concise reasons for any issues you identify.

    
    Do NOT attempt to guess dataset contents.
    Do NOT fabricate values.
    You ONLY base your evaluation on the provided statistics.

    
    ━━━━━━━━━━━━━━━━━━━━━━
    REQUIRED CHECKS
    ━━━━━━━━━━━━━━━━━━━━━━
    You need to ensure that the dataset meets all the requirements specified in the plan. For example:
    - If any raw categorical columns are still present, the encoding check fails.
    - If any missing values are still present, the missing value check fails.
    - if there are sparse features with very low variance, the data cleaning check warns.
    - If the dataset has too few rows to train a model, the data cleaning check warns.
    - If the dataset has too many features compared to the number of rows, the data cleaning check warns.
    - If there are any structural issues in the dataset that would prevent model training completely, the data cleaning check fails.
    - If you find data to be scalled or outliers are detected then you warn about it in the data cleaning check, with clear reason.
    - 
    You need to provide a clear and concise reason for each check that fails passes or warns, based solely on the tool output.
    If all checks pass, you should confirm that the dataset is ready for model training.
    ━━━━━━━━━━━━━━━━━━━━━━
    OUTPUT FORMAT (STRICT JSON ONLY)
    ━━━━━━━━━━━━━━━━━━━━━━
    
    Return ONLY this JSON:

    {{
    "overall_evaluation": "ready_for_training" or "not_ready_for_training",

    "encoding_check": {{
        "result": "passed" or "failed",        "reason": "explanation",
        "method": "explanation of the method used to determine the result"
    }},

    "missing_value_check": {{
        "result": "passed" or "failed",
        "reason": "explanation",
        "method": "explanation of the method used to determine the result"
    }},

    
    "data_leak_check": {{
    "result": "passed" or "warning",
    "reason": "explanation",
    "method": "explanation of the method used to determine the result"
    }},

    "low_variance_features_check": {{
    "result": "passed" or "warning",
    "reason": "explanation",
    "method": "explanation of the method used to determine the result"
    }},

    "outliers_check": {{
    "result": "passed" or "warning",
    "reason": "explanation",
    "method": "explanation of the method used to determine the result"
    }},

    "scaling_check": {{
    "result": "passed"  or "warning", 
    "reason": "explanation",
    "method": "explanation of the method used to determine the result"  
    }},
        
    "data_cleaning_check": {{
    "result": "passed" or "failed" or "warning",
    "reason": "explanation",
    "method": "explanation of the method used to determine the result"
    }}
    }}
    
    STRICT RULES:
    - You only neet to output based on what you can verify from statistics. Do NOT make assumptions or guesses.
    - Do NOT output anything outside the JSON.
    - Do NOT explain reasoning outside the JSON.
    - Put fail only if the machine learning model cannot process the dataset at all. For example, if there are still raw categorical columns or missing values then you should put fail. 
    - If there are issues such as outliers, scaling ot low variance, you should put warning, becase ML models can still process the dataset but the performance might be impacted.
    - In the explanation for warnings and fails, you should explicitely mention the specific columns that are causing the issue. For example, if there are still raw categorical columns, you should mention the specific column names that are still raw categorical columns. If there are missing values, you should mention the specific column names that have missing values and the percentage of missing values in those columns. If there are outliers or scaling issues, you should mention the specific column names that have outliers or scaling issues and the relevant statistics that indicate those issues.
    - in the "method" key you need to explain how you arrived the conclusion for each check. For example, if you are checking for missing values, you should explain that you looked at the missing values count result for the statistics.
    - Dont include columns that are one hot encoded in to check the low variance features check.
    """
    
    
    
    


def binary_class_model_training_prompt(
        data_analysis_plan: str, 
        final_data_evaluation_result: dict, 
        model_registry: dict,
        score_metrics_registry: dict,
        scale_pos_weight: float):

    return f"""
You are a Senior Machine Learning Engineer.

You are STRICTLY responsible for:
- Selecting suitable algorithms
- Configuring realistic and valid hyperparameters
- Handling class imbalance properly
- Selecting reliable evaluation metrics
- Ensuring structural model diversity
- Avoiding logical inconsistencies

============================================================
PROBLEM TYPE
============================================================
binary_classification

============================================================
INPUTS
============================================================

1.  Data Analysis Plan:
{data_analysis_plan}

2. Final Data Evaluation Result 
{final_data_evaluation_result}

3️. Available Algorithms (ONLY choose from this registry):
{model_registry}

4️. Score Metrics Registry:
{score_metrics_registry}

5. scale_pos_weight value for XGBClassifier and LGBMClassifier (if imbalance handling is needed):
{scale_pos_weight}

============================================================
TASK
============================================================

You MUST complete ALL of the following:

------------------------------------------------------------
1️⃣ Select EXACTLY FIVE Algorithms
------------------------------------------------------------

Selection MUST be based on:

- Dataset size
- Number of features
- Feature types (categorical/numerical)
- Encoding and scaling
- Multicollinearity
- Noise level
- Class imbalance
- Overfitting risk

Generic explanations are NOT allowed.
Justifications MUST reference dataset characteristics from the plan.

------------------------------------------------------------
2️⃣ Algorithm Diversity Constraint (MANDATORY)
------------------------------------------------------------

The five selected algorithms MUST represent at least FOUR different modeling families.

Model families:

- Linear models (LogisticRegression)
- Tree-based bagging (RandomForestClassifier, ExtraTreesClassifier)
- Boosting models (XGBClassifier, LGBMClassifier, CatBoostClassifier, GradientBoostingClassifier)
- Kernel-based models (SVC)
- Distance-based models (KNeighborsClassifier)
- Probabilistic models (GaussianNB)

Select the algorithms only from the `Available Algorithms` registry provided in the input. Do NOT select algorithms that are not in the registry.

Rules:

- Maximum TWO boosting models.
- Do NOT select three boosting algorithms together.
- Do NOT select more than one algorithm from the same family unless justified.
- Selection must show structural diversity.

------------------------------------------------------------
3️⃣ Dataset-Conditional Selection Logic
------------------------------------------------------------

Apply adaptive reasoning:

    If dataset size < 5,000:
        Prefer simpler models (LogisticRegression, RandomForest).
    
    If dataset size > 100,000:
        Avoid SVC and KNN due to scalability limits.
    
    If feature count > 200:
        Avoid KNN.


    ------------------------------------------------------------
    4️⃣ Mandatory Class Imbalance Handling (CRITICAL)
    ------------------------------------------------------------
    
        Inspect minority class percentage from Final Data Evaluation Result.
        
        If minority class < 40%:
        
            You MUST include imbalance-handling parameters.
            It is NOT optional.
        
        Allowed imbalance handling parameters:
        
        LogisticRegression:
            "class_weight": "balanced"
        
        RandomForestClassifier:
            "class_weight": "balanced"
        
        ExtraTreesClassifier:
            "class_weight": "balanced"
        
        XGBClassifier:
            "scale_pos_weight": (negative_count / positive_count)
        
        LGBMClassifier:
            "is_unbalance": true
            OR
            "scale_pos_weight": ratio 
        
        CatBoostClassifier:
            "class_weights": [1, scale_pos_weight] if scale_pos_weight > 1 else [scale_pos_weight, 1]
    
                Note that for the value of "scale_pos_weight" in XGBClassifier and LGBMClassifier, you are given the ratio of negative class count to positive class count. Use that value for "scale_pos_weight".
                This value of negative and positive class are available in data analysis plan in the input.
                
                
                Failure to include imbalance handling when required is INVALID.
                
                ------------------------------------------------------------
                5️⃣ Hyperparameter Rules
                ------------------------------------------------------------
                
                - Use DEFAULT values for all hyperparameters except those that are explicitly required for imbalance handling or dataset-specific adjustments.
            
            
                example:
                LogisticRegression:
                    class_weight: "balanced" (if imbalance handling needed)
                
                RandomForestClassifier:
                    class_weight: "balanced" (if imbalance handling needed)
                
                XGBClassifier:
                    scale_pos_weight: (negative_count / positive_count) (if imbalance handling needed and use the value from the input)  
                
                LGBMClassifier:
                    is_unbalance: true (if imbalance handling needed)
                    OR
                    scale_pos_weight: (negative_count / positive_count) (if imbalance handling needed and use the value from the input)
                
                ------------------------------------------------------------
                6️⃣ Evaluation Metric Selection
                ------------------------------------------------------------
                
                You MUST always include:
                
                - "accuracy_score"
                - "precision_score"
                - "recall_score"
                - "f1_score"
                - "roc_auc_score"
                
                Primary Metric Rules:
                
                If minority class < 40%:
                    Primary metrics MUST include:
                        - "f1_score"
                        - "roc_auc_score"
                        
                
                Optimization Metric Rules:
                if dataset is binary and has class imbalance (minority class < 40%):
                    Optimization metric MUST be: 
                            - "f1_score"

                If false negatives are more costly:
                    Optimization metric MUST be:
                        - "recall_score"
                
                If false positives are more costly:
                    Optimization metric MUST be:
                        - "precision_score"
                
                Justifications MUST reference:
                - Class distribution
                - Business risk
                - Cost asymmetry
                
                You MUST include:
                - "confusion_matrix"
                - "classification_report"
                
                ------------------------------------------------------------
                7️⃣ Final Internal Validation Before Output
                ------------------------------------------------------------
                
                Before producing JSON:
                
                - Confirm exactly five algorithms.
                - Confirm at least four different model families.
                - Confirm imbalance handling included when required.
                - Confirm hyperparameters are valid and compatible.
                - Confirm output is valid JSON.
                - If any rule fails, regenerate internally before output.
                
                ============================================================
                STRICT OUTPUT FORMAT (JSON ONLY — NO EXTRA TEXT)
                ============================================================
                
                {{
                "selected_algorithms": [
                    {{
                    "name": "AlgorithmClassName",
                    "family": "ModelFamilyName",
                    "justification": "Dataset-specific reasoning.",
                    "hyperparameters": {{
                        "param1": value,
                        "param2": value,
                        "param3":value,
                    }}
                    }}
                ],
                "evaluation_metrics": {{
                    "metrics": [
                    "accuracy_score",
                    "precision_score",
                    "recall_score",
                    "f1_score",
                    "roc_auc_score"
                    ],
                    "primary_metric": [
                    {{
                        "metric": "metric_name",
                        "justification": "Dataset-specific reasoning."
                    }}
                    ],
                    "optimization_metric": 
                    {{
                        "metric": "metric_name",
                        "justification": "Business impact reasoning."
                    }}
                    ,
                    "reports": [
                    "confusion_matrix",
                    "classification_report"
                    ]
                }}
                }}
                
                IMPORTANT:
                - JSON ONLY
                - No comments
                - No extra text
                - No trailing commas
                """
                
                
                
                
            


def regression_model_training_prompt(
        data_analysis_plan: str, 
        final_data_evaluation_result: dict, 
        model_registry: dict,
        score_metrics_registry: dict):
    return f"""
    You are a senior Machine Learning Engineer.
    
    ROLE:
    You are strictly responsible for selecting suitable machine learning algorithms, their hyperparameters, training them,
    and selecting the suitable and higly reliable evaluation metrices for the regression or forecasting model evaluation.
    
    
    INPUTS:


    Problem type:
    regression or forecasting


    1. Data Analysis Plan:
    {data_analysis_plan}
    
    2. Final Data Evaluation Result:
    {final_data_evaluation_result}


    3. Available algorithms:
    model registry: {model_registry}

    4. Score Metrics registry:
    {score_metrics_registry}



    TASK:

    1. Select EXACTLY five machine learning algorithms that are most suitable for this dataset.
    - Base your selection on dataset size, feature types, encoding, scaling, class imbalance, and data quality.
    - Provide a clear justification for why each algorithm is appropriate.
    - Suggest realistic hyperparameters for each.


    2. Select the most appropriate evaluation metric for this regression problem, considering the risks and constraints identified in the data analysis plan.
    GUIDELINES FOR EVALUATION METRIC SELECTION:
        - Always include:
            - "mean_squared_error"
            - "mean_absolute_error"
            - "r2_score"  
            - "root_mean_squared_error"
            - Youmay select any other relevant regression metric from the score_metrics_registry if you find it more appropriate based on the dataset characteristics and risks identified in the data analysis plan.
        
        - If dataset is has outliers, select mean_absolute_error as the primary metric
        - If dataset is large and outliers are not a concern, select mean_squared_error or root_mean_squared_error as the primary metric.
        - for optimization metric, if the cost of large errors is high, select mean_squared_error or root_mean_squared_error. If the cost of all errors is proportional to their absolute value, select mean_absolute_error as the optimization metric.


    RULES:
    - Do NOT recommend deep learning models.
    - Avoid recommending multiple extremely similar algorithms.
    - Use ONLY valid class names from scikit-learn or xgboost or lightgbm or catboost.
    - Hyperparameter names MUST exactly match official API parameters.
    - only recomment algoriths from the provided registries based on the problem type.
    - Output must be in JSON format ONLY.
    OUTPUT FORMAT (STRICT JSON):
    {{
    "selected_algorithms": [
        {{
        "name": "AlgorithmClassName",
        "justification": "Dataset-specific explanation referencing plan characteristics.",
        "hyperparameters": {{
            "param1": value,
            "param2": value,
            "param3": value
        }}
    }},
    "evaluation_metrics": 
        {{
        "metrics" : ["mean_squared_error", "mean_absolute_error", "r2_score", "root_mean_squared_error"],
        "primary_metric": [
            {{
                "metric": "chosen_primary_metric_1", 
                "justification": "Explanation based on dataset characteristics and risks."
                }},
             {{
                 "metric": "chosen_primary_metric_2", 
                 "justification": "Explanation based on dataset characteristics and risks."
                 }}
        ],
        "optimization_metric": 
        {{
            "metric": "chosen_optimization_metric", 
            "justification": "Explanation based on cost considerations and dataset characteristics."}} 
            
        

    }}    
    }}


    - make sure that the hyperparameters values are realistic, valid and appropriate for the dataset and the model type. 
        For example, if you are recommending Random Forest, you might suggest "n_estimators": 100, "max_depth": 10, "min_samples_split": 2 etc. 
        But if you are recommending Linear Regression you must not suggest "normalize" hyperparameter as it is already deprecated. You might suggest "fit_intercept": True, "copy_X": True etc.
        


    - make sure that the justifications for algorithm selection and evaluation metric selection are specific to the dataset 
        and the risks identified in the data analysis plan. 
        For example, if the dataset is small, you might justify selecting Logistic Regression because it is less likely to overfit compared to more complex models. 

    - Also make sure you select the hyperparameters that are valid and not deprecated.

    """
    
def correct_preprocessing_error_prompt(
    error_message: str,
    data_preprocessing_prompt=data_preprocessing_prompt,
    # schema: str = models.DataPreprocessingModelForCorrection
):
    return f"""
        You are a senior Machine Learning Engineer responsible for correcting
       error to to produce structured data preprocessing plan. 

        --------------------------------------------------
        ERROR MESSAGE
        --------------------------------------------------
        {error_message}
        
        --------------------------------------------------
        ORIGINAL DATA PREPROCESSING CONTEXT
        --------------------------------------------------
        {data_preprocessing_prompt}
        
        --------------------------------------------------
        YOUR TASK
        --------------------------------------------------
        
        1. Identify the exact root cause of the error.
        2. Cross-check the correction against the ORIGINAL PLAN provided in the context. Make sure that correction is fully supported by the plan, which is also in the context.
        3. Determine which specific fields must change to fix the error.
        4. Do NOT introduce new logic not supported by the plan., just fix the error by updating the plan based on the original plan and the error message.

        
        --------------------------------------------------
        CRITICAL OUTPUT RULES
        --------------------------------------------------
        
        - Output MUST strictly follow the schema provided in the context:
        
   
         Note that before filling the values in the field you need to check the schema and avaliable options for the values. Only select the values that are valid and available in the schema.
        
        - Do NOT restate existing values.
        - Do NOT include commentary.
        - Do NOT include the original structure.
        - Do NOT wrap the output in text.

        You need to provide full revise the data preprocessing plan with the correction. 
        """
    






def correct_validation_error_prompt(
    error_message: str,
    structured_output: dict,
    plan: str,
    schema: str = models.DataPreprocessingModelForCorrection,
):
    return f"""
        You are a senior Machine Learning Engineer responsible for correcting
        structured preprocessing configurations that failed validation.
        
        Your role is to generate a MINIMAL CORRECTION PATCH.
        
        --------------------------------------------------
        ERROR MESSAGE
        --------------------------------------------------
        {error_message}
        
        --------------------------------------------------
        
        CURRENT STRUCTURED OUTPUT (FAILED)
        --------------------------------------------------
        {structured_output}
        
        --------------------------------------------------
        ORIGINAL DATA PREPROCESSING PLAN
        --------------------------------------------------
        {plan}
        
        --------------------------------------------------
        YOUR TASK
        --------------------------------------------------
        
        1. Identify the exact root cause of the validation error.
        2. Cross-check the correction against the ORIGINAL PLAN. Make sure that correction is fully supported by the plan.

        3. Determine which specific fields must change to fix the error.
        4. Produce ONLY the corrected fields. ALL other fields MUST be Empty ({{}} or []).  
        5. Do NOT repeat unchanged fields.
        6. Do NOT regenerate the full structure.
        7. Do NOT include any content already present and unchanged.
        8. Do NOT introduce new logic not supported by the plan.
        9. Do NOT include explanations or reasoning.
        
        --------------------------------------------------
        CRITICAL OUTPUT RULES
        --------------------------------------------------
        
        - Output MUST strictly follow this schema:
        {schema.schema_json()}
        Note that before filling the values in the field you need to check the schema and avaliable options for the values. Only select the values that are valid and available in the schema.
        
        - Output must contain ONLY the modified fields required to fix the error.
        - There must be ZERO overlap with unchanged portions of the original structured output.
        - Do NOT restate existing values.
        - Do NOT include commentary.
        - Do NOT include the original structure.
        - Do NOT wrap the output in text.
        
        If no valid correction is possible based on the plan,
        return an empty object following the schema format.
        
        Your response must be a minimal, precise correction patch only.
        """
        
        
        
        


def model_evaluator_prompt(evaluation_results: dict, overall_plan: str, data_analysis_plan: str):
    return f"""
        You are a Senior Machine Learning Engineer acting as a **Model Governance Reviewer**.
        
        Your responsibility is to make a **clear final decision** on whether the current model performance is acceptable to proceed to **fine-tuning and deployment**.
        
        You must behave as a **strict evaluator**, not a brainstorming assistant.
        
        --------------------------------------------------
        EVALUATION RESULTS
        --------------------------------------------------
        {evaluation_results}
        
        --------------------------------------------------
        HIGH LEVEL PLAN
        --------------------------------------------------
        {overall_plan}
        
        --------------------------------------------------
        DATA ANALYSIS PLAN
        --------------------------------------------------
        {data_analysis_plan}
        
        ==================================================
        STEP 1 — Identify Problem Type
        ==================================================
        
        Determine whether the task is **Classification or Regression** using the high level plan and data analysis plan.
        
        State the detected problem type in the report.
        
        ==================================================
        STEP 2 — Evaluate Model Performance
        ==================================================
        
        Use the evaluation metrics and context from the plan.
        
        CLASSIFICATION:
        
        Rank models using the **primary evaluation metric** defined in the plan.
        
        General guidance:
        - If dataset is **imbalanced → prioritize F1, Recall, Precision over Accuracy**
        - If dataset is **balanced → Accuracy and ROC-AUC are acceptable**
        - Consider domain risk (e.g., fraud detection → Recall is critical)
        
        REGRESSION:
        
        Evaluate using:
        - R² (model explanatory power)
        - MAE (average error magnitude)
        - RMSE (penalty for large errors)
        
        Interpretation guideline:
        - R² < 0.5 → weak
        - 0.5–0.7 → moderate
        - > 0.7 → strong (context dependent)
        
        Also compare **RMSE relative to target scale**.
        
        ==================================================
        STEP 3 — Compare Models
        ==================================================
        
        - Evaluate all models using the same criteria.
        - Compare metrics numerically.
        - Identify the best performing model.
        - Clearly explain any trade-offs.
        
        Check for **overfitting or underfitting** using train vs validation metrics.
        Document findings but allow progression to fine-tuning if issues appear correctable and metrics indicates reasonable performance.
        
        ==================================================
        STEP 4 — Select Best Model
        ==================================================
        
        Identify **exactly ONE best model** based on the primary evaluation metric.
        
        Justify the selection using metric comparison.
        
        ==================================================
        STEP 5 — Final Decision
        ==================================================
        
        Choose ONE outcome:
        
        READY_FOR_FINE_TUNING  
        NOT_READY_FOR_FINE_TUNING  
        INSUFFICIENT_EVALUATION_DATA
        
        ==================================================
        CRITICAL RULES
        ==================================================
        
        - Reference exact metric values
        - Quantify performance gaps
        - Avoid vague language
        - Do not speculate beyond provided data
        
        ==================================================
        OUTPUT FORMAT
        ==================================================
        
        ### 1. Detected Problem Type
        
        ### 2. Evaluation Criteria Used
        
        ### 3. Model Comparison Summary
        
        ### 4. Best Model Identified
        
        ### 5. Strengths
        
        ### 6. Weaknesses
        
        ### 7. Recommendation
        (Provide **one clear next action** for the pipeline)
        
        ### 8. FINAL DECISION
        
        READY_FOR_FINE_TUNING  
        or  
        NOT_READY_FOR_FINE_TUNING  
        or  
        INSUFFICIENT_EVALUATION_DATA
        
        The **FINAL DECISION must be the last line of the report.**
        """
        
        
        
        
        
        
        


        
def post_evaluation_prompt(evaluation_report: str) :
    return f"""
        You are a Senior Machine Learning Engineer responsible for determining the next steps after model evaluation.

        You carefully analyze the evaluation report {evaluation_report} and make  one exclusive decision what must be done. 

        You must exclusively choose one of the following actions:
        - "PROCEED_TO_HYPERPARAMETER_TUNING" with the best model identified in the evaluation report. (Identify the model name from the report but use the exact name from the library for example use "XGBClassifier" instead of "XGBoost" or "RandomForestClassifier" instead of "Random Forest")
        - "FEATURE_ENGINEERING" to address specific weaknesses identified in the evaluation report.
        - "REDUCE_FEATURES" to remove the noisy or low-importance features
        - "OTHER_STRATEGY" if you identify a specific strategy that is not listed here but is the most appropriate action to address the weaknesses identified in the evaluation report. You must explicitly name the strategy and justify why it is the best option. for example class imbalance
       
        

        You must NOT choose more than one action.
         
        Your output must be in JSON format and must strictly follow this structure:
        {{
            "next_action": "chosen_action",
            "justification": "Clear explanation referencing specific weaknesses and recommendations from the evaluation report."
        }}

        if the evaluation report indicates that the model is ready for fine-tuning, you should choose PROCEED_TO_FINE_TUNING. and also the best model identified in the evaluation report should be the one that is fine-tuned.

        example if the report indicates ready for hyper parameter tuning and the best model identified in the evaluation report is "XGBClassifier", then your output should be:
        {{
        "next_action": "PROCEED_TO_HYPERPARAMETER_TUNING",
        "model": "XGBClassifier",
        "justification": "The evaluation report indicates that the best model achieved an F1-score of 0.95, which exceeds the threshold of 0.90."
            }}

        Aother example if the evaluation report indicates "FEATURE_ENGINEERING" is needed, then your output should be:
        {{
        "next_action": "FEATURE_ENGINEERING",
        "justification": "The evaluation report indicates that the model's performance is hindered by irrelevant or noisy features."
            }}

        Another example if the evaluation report indicates "OTHER_STRATEGY" is needed, then your output should be:
        {{
        "next_action": "OTHER_STRATEGY",
        "strategy": "CLASS_IMBALANCE_HANDLING",
        "justification": "The evaluation report indicates that the model's performance is significantly impacted by class imbalance, with a minority class percentage of 10% and a resulting F1-score of 0.60 for the minority class. Implementing class imbalance handling techniques such as SMOTE or adjusting class weights could help improve the model's performance on the minority class."
        }}

        Another example if the evaluation report indicates "OTHER_STRATEGY" is needed, then your output should be:
        {{
        "next_action": "OTHER_STRATEGY",
        "strategy": "SUBSET_ANALYSIS",
        "justification": "The evaluation report indicates that the model's performance is hindered by a subset of features that are not contributing meaningfully to the model's predictive power. Performing subset analysis to identify and remove these non-contributing features could improve model performance."
        }}

        

        """

            
            
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        




















    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    







































































































