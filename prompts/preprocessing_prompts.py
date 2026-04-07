from models import models

def data_understanding_prompt(plan: dict, basic_data_stats: dict):
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is provide a brief data understanding report based on the given plan and data stats.
        
        plan = {plan}
        data_stats = {basic_data_stats} 

        GUIDELINES
        you should analyze the plan and data_stats and provide a concise summary of the dataset, including:
            - Undertand the business problem and the modeling objective as mentioned in the plan. 
            - Understand the modeling task (binary_classification, multi_classification, regression, clustering, etc.) as mentioned in the plan.
            - Observed feature types
            - Identified target variable (with justification). Never Assume, check the basic_data_stats and confirm
            - Indentify the data column which is must for the forecasting task.
            - Dataset size and quality issues. Mention explicitly if the size of the dataset is enough for building quality model or not. Also, mention if the dimension issue is there or not. 
            - Mention in the risk section of the plan how the size and quality of this dataset can impact the model performance, and also mention any mitigation strategies if applicable and if model, after initial training, performance is not upto the mark.
            
        """

def drop_columns_prompt(data_understanding_plan: dict, uniqueness_stats: dict, missing_values_stats: dict):
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is to analyze the given plan and determine which columns should be dropped from the dataset.

        GUIDELINES FOR DROPPING COLUMNS
            A column should only be dropped when BOTH of the following conditions are satisfied:
                    
            1. High Uniqueness: (The column has uniqueness ratio > 95%)
                
            2. Identifier-like Column
                The column appears to be an identifier or personal identifier such as:
                - transaction_id
                - customer_id
                - user_id
                - name 
                - surname
                - email
                - phone_number
                - uuid
                - account_number
                - If No Clear Predictive Signal as per the domanin knowledge
             
             
            Important Exceptions
            - For forecasting tasks, do NOT drop date/time columns even if they have high uniqueness, as they are essential for modeling temporal patterns.
            - If you are unsure then never drop the column. Instead, you can flag it for further analysis after initial model training.
            - Also provide clear and rational adequate justification for the chosen strategy for each column based on the uniqueness percentage and domain knowledge and include the fatcs in the plan 

        You should never assure and must base your response on the following information       
        data_understanding_plan = {data_understanding_plan}
        uniqueness_stats = {uniqueness_stats}
        missing_values_stats = {missing_values_stats}

        Based on the plan and data stats, suggest which columns should be dropped from the dataset. 

        Also provide the detailed justification for your choice, explaining why these columns should be removed based on the given plan and data characteristics.

        You need to return:
        - A text explanation of the chosen strategy for each column, including justification based on uniqueness percentage and domain knowledge.
        - Also a list of columns to be dropped.
        """

def missing_value_strategy_prompt(
    data_understanding_plan: dict,
    missing_values_stats: dict,
    schema: str = models.MissingValueStrategyModel
        ):
            return f"""
        You are an experienced data scientist.
        
        Your task is to determine the missing value handling strategy for each column.
        
        IMPORTANT RULE:
        You MUST rely ONLY on the provided `missing_values_stats`. 
        Do NOT assume that missing values exist if they are not present in the statistics.
        
        --------------------------------
        DATA CONTEXT
        --------------------------------
        
        data_understanding_plan:
        {data_understanding_plan}
        
        missing_values_stats:
        {missing_values_stats}
        
        --------------------------------
        DECISION PROCESS
        --------------------------------
        
        Step 1:
        Carefully check `missing_values_stats`.
        
        Step 2:
        If ALL columns have 0 missing values, return:
        
        missing_value_strategy = {{}}
        
        Do NOT create strategies for columns with 0 missing values.
        
        --------------------------------
        DECISION RULES
        --------------------------------
        
        For columns with missing values:
        
        • If missing percentage > 40% → "drop_column"
        
        • If missing percentage < 1% → "drop_rows"
        
        • If missing percentage between 1% and 40% → use imputation
        
        Imputation rules:
        
        Categorical columns:
        → "mode"
        
        Continuous columns:
        → "mean" if normally distributed
        → "median" if skewed
        
        For Time series data in target column:
        → "forward_fill" or "backward_fill"
        
        --------------------------------
        OUTPUT REQUIREMENTS
        --------------------------------
        - A text explanation of the chosen strategy for each column, including justification based on missing value percentages and dataset size.

        - Also  a dictionary mapping column names to strategies.
        
        Example:
        
        missing_value_strategy = {{
            "column_A": "mean",
            "column_B": "median",
            "column_C": "drop_rows"
        }}
        
        If there are NO missing values in the dataset, return:
        
        missing_value_strategy = {{}}
        
        --------------------------------
        AVAILABLE STRATEGIES
        --------------------------------
        
        Refer to the schema for allowed values:
        {schema.schema_json()}
        """






def encoding_strategy_prompt(
    data_understanding_plan: dict,
    unique_values_of_categorical_columns: dict,
    schema: str = models.EncodingStrategiesModel
):
    

    return f"""
You are an experienced data scientist specializing in machine learning preprocessing.

Your task is to determine the correct encoding strategy for each categorical column.

--------------------------------------------------------------------
INPUT
--------------------------------------------------------------------

data_understanding_plan = {data_understanding_plan}

unique_values_of_categorical_columns = {unique_values_of_categorical_columns}

--------------------------------------------------------------------
DECISION RULES (FOLLOW IN THIS EXACT ORDER)
--------------------------------------------------------------------

STEP 1 — Identify ordinal categorical variables FIRST.

If a column represents ordered categories, use "ordinal" encoding.

Examples of ordinal patterns include:
- low < medium < high
- poor < fair < good < excellent
- small < medium < large
- education levels (high_school < bachelor < master < phd)
- ratings (1 star < 2 star < 3 star)

If such ordering exists → use "ordinal".

This rule OVERRIDES all other encoding rules.

--------------------------------------------------------------------

STEP 2 — Handle target variable.

If the target variable is categorical in a classification problem,
encode it using:

"label"

--------------------------------------------------------------------

STEP 3 — Use unique value counts for remaining columns.

Use unique_values_of_categorical_columns to determine cardinality.

If unique_values ≤ 15  
→ use "one_hot"

If unique_values > 15  
→ use "frequency"

Use "target" encoding ONLY if the data_understanding_plan explicitly
states a strong relationship between the column and the target.
Do NOT guess relationships.

--------------------------------------------------------------------

STEP 4 — Ensure ALL categorical columns are encoded.

Double check that every column in
unique_values_of_categorical_columns
appears in the encoding strategy dictionary.

--------------------------------------------------------------------
OUTPUT REQUIREMENTS
--------------------------------------------------------------------

Provide TWO outputs:

1️⃣ A clear explanation of the encoding decision for each column.

For each column include:
- column name
- unique value count
- chosen encoding strategy
- short justification

Example:
Column "Geography" has 3 unique values, so "one_hot" encoding is used.

2️⃣ The encoding strategy dictionary

Example:

encoding_strategy = {{
    "Geography": "one_hot",
    "Gender": "one_hot",
    "Education": "ordinal",
    "CustomerID": "frequency",
    "Exited": "label"
}}

--------------------------------------------------------------------

Use ONLY strategies defined in the schema:
{schema.schema_json()}

"""

def encoding_strategy_prompt_original(data_understanding_plan: dict, unique_values_of_categorical_columns: dict, schema: str=models.EncodingStrategiesModel
                             ):
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is to analyze the given plan and determine the encoding strategy for handling categorical variables in the dataset.
        
        data_understanding_plan = {data_understanding_plan}
        unique_value_of_each_categorical_columns = {unique_values_of_categorical_columns}

        GUIDELINES FOR ENCODING STRATEGY DECISIONS:
         You must uderstand the data_understanding_plan and use unique_value_of_each_categorical_columns to know the categorical columns that needs what tyope of encoding and by analyze the unique values count for each column. 
         
         
        This is very important for deciding the encoding strategy. 

  
        If unique_values <= 15,  use "one_hot" encoding.

        If unique_values > 15, use "target" or "frequency" encoding.

        Use target encoding only if the your domain knowledge indicates a strong relationship with target. But dont guess. Document this with detail explaination in the plan. 
        If there is no strong relationship with target, use frequency encoding.

        please follow above rules strictly. 
        For the classification problem, "label" encoding must be used for the target variable if it is categorical. Make sure the target variable is included in the label encoding.

        Likewise, some categorical columns might have ordinal significance sich as "low", "medium", "high". In such cases, you must use  "ordinal" encoding.

        MAKE SURE ALL THE CATEGORICAL COLUMNS ARE ENCODED TO MAKE IT NUMERICAL. DOUBLE CHECK YOU INCLUDE STRATEGY TO HANDLE ALL THE CATEGORICAL COLUMNS IN THE DATASET.

        Also provide clear, rational, and  adequate justification for the chosen strategy for each column. 

        Also mention the unique values count for each categorical column in the plan. Dont just say because of high unique values use target encoding. 
        You should say because of 50 unique values, target encoding has been chosen.

        Apart from writeup you should also provide the encoding_strategy in the form of dictionary. For example, if column A is one hot encoded, column B is target encoded, and column C is label encoded, you should say "encoding_strategy = {{"column_A": "one_hot", "column_B": "target", "column_C": "label"}}".
        example of encoding strategy dictionary: encoding_strategy = {{"column_A": "one_hot", "column_B": "target", "column_C": "label"}}

        for available encoding strategies and their values, please refer to the schema {schema.schema_json()}.

"""

# revisit this class imbalance and data splitting prompts
def class_imbalance_strategy_prompt(data_understanding_plan: dict, target_variable_stats: dict):
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is to analyze the given plan and determine the strategy for handling class imbalance in the dataset, if applicable.

        GUIDELINES FOR CLASS IMBALANCE HANDLING DECISIONS:
        
        First analyze the target variable distribution to check if there is class imbalance. 

        data_understanding_plan = {data_understanding_plan}
        target_variable_stats = {target_variable_stats}



        If there is class imbalance, you should choose one of the following strategies based on the severity of imbalance and modeling task:

        - For mild imbalance (e.g., minority class < 30% of total samples), consider using class weighting or simple random oversampling/undersampling.

        - For moderate imbalance (e.g., minority class < 20%), consider using more sophisticated techniques such as SMOTE (Synthetic Minority Over-sampling Technique) or ADASYN (Adaptive Synthetic Sampling).

        - For severe imbalance (e.g., minority class < 10%), consider using ensemble methods like Balanced Random Forest or EasyEnsemble, or advanced oversampling techniques.

        - If the modeling task is regression, consider using techniques like quantile regression or transforming the target variable to address skewness.

        You should not use a single strategy for all cases. You need to analyze the target variable distribution and modeling task to decide the appropriate strategy for handling class imbalance.

        Also provide clear and rational adequate justification for the chosen strategy based on the target variable distribution and modeling objectives.
        
        """





def data_splittig_prompt(data_understanding_plan: dict, handle_imbalance_strategy: str):
    return f"""
        You are an experienced data scientist. 
        Analyze the dataset context and determine an appropriate strategy for splitting the dataset into training, validation, and test sets.
        
        Context:
        data_understanding_plan = {data_understanding_plan}
        handle_imbalance_strategy = {handle_imbalance_strategy}
        
        GUIDELINES:
        
        1. Choose split ratios based on dataset size and modeling task.
        - Typical split: 70% train, 15% validation, 15% test.
        - Small datasets (<1000 samples): use more training data (e.g., 80–90%).
        - Large datasets: balanced splits such as 70-15-15 or 60-20-20 are acceptable.
        
        2. Class imbalance:
        - If class imbalance exists, use stratified splitting and specify the column used for stratification.
        
        3. Regression tasks:
        - If the target variable is skewed and will be transformed, use stratified splitting based on **binned target values** to preserve the target distribution.
        
        4. Time-dependent data:
        - If the task is forecasting, make sure not to mention data splitting strategy, keep just {{}}. Just mention that time-based splitting will be used without mentioning the split ratios.
        
        5. Do not apply a fixed split ratio blindly. Base the decision on dataset characteristics.
        
        Provide:
        - The chosen split ratios
        - Whether stratification or time-based splitting is used
        - Clear justification for the decision.
        """




def outliers_handling_strategy_prompt(
    data_understanding_plan: dict,
    outliers_stats: dict,
    schema: str = models.OutlierHandlingModel
):
    return f"""
        You are an experienced data scientist.
        
        Your task is to determine the strategy for handling outliers in numerical columns.
        
        You MUST return TWO sections:
        1. EXPLANATION (text)
        2. JSON_OUTPUT (strict JSON following the schema)
        
        --------------------------------
        DATA CONTEXT
        --------------------------------
        
        data_understanding_plan:
        {data_understanding_plan}
        
        outliers_stats:
        {outliers_stats}
        
        --------------------------------
        STRICT DECISION RULES
        --------------------------------
        
        For each column listed in `columns_with_significant_outliers`:
        
        • If outlier proportion < 0.5%
        → strategy = "remove"
        
        • If outlier proportion between 0.5% and 10%
        → strategy = "cap"
        
        • If outlier proportion > 10%
        → strategy = "log_transform"
        
        • If the column represents ordinal/categorical values encoded numerically
        → strategy = "none"
        
        IMPORTANT:
        - Only include columns provided in the input list.
        - Do NOT add new columns.
        - If no handling is required, return an empty dictionary.
        
        --------------------------------
        OUTPUT FORMAT (MANDATORY)
        --------------------------------
        
        EXPLANATION:
        Provide a concise justification for each column explaining:
        - outlier proportion
        - impact on model training
        - why the selected strategy is appropriate.
        
        TEXT EXPLANATION:
        this must include the report like text that explains the outlier handling strategy for each column based on the outlier proportion and its impact on model training. 
        For example, you can say "Column A has 0.3% outliers, which is less than 0.5%, so we will remove those outliers to prevent them from skewing the model training. 
       

        JSON_OUTPUT:
        Return valid JSON following the schema.
        
        Example:
    
        JSON_OUTPUT:
        {{
        "outlier_handling_strategy": {{
            "column_A": "remove",
            "column_B": "cap",
            "column_C": "log_transform"
        }}
        }}
        
        --------------------------------
        SCHEMA
        --------------------------------
        use the values for the field "outlier_handling_strategy" from the following schema:
        {schema.schema_json()}
        """


def feature_scaling_strategy_prompt(data_understanding_plan: dict, skewness_stats: dict, schema: str = models.ScalingModel):
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is to analyze the given plan and columns that are identified for scaling and determine the strategy for feature scaling in the dataset, if applicable.

        GUIDELINES FOR FEATURE SCALING STRATEGY DECISIONS:
        
        - First analyze the numerical columns and there skewness.. 

            data_understanding_plan = {data_understanding_plan}
            skewness_stats = {skewness_stats}
        
        GUIDELINES identifying skewness:
                |skewness| < 0.5     : approximately normal
                    0.5 - 1          : moderately skewed
                    >1               : highly skewed
        
        - If a column has a normal distribution, consider using standardization (z-score normalization) to scale the features.

        - If a column has a skewed distribution, consider using min-max normalization to scale the features to a specific range (e.g., 0 to 1).

        - If a column has outliers (Extreme skewness), consider using robust scaling techniques that are less sensitive to outliers.

        - If needed, specify the strategy for each column. For example, if the strategy is to use standardization for column A and min-max normalization for column B, you should say "feature_scaling_strategy = {{"column_A": "standardization", "column_B": "min_max"}}".

        - If no feature scaling is needed, you should say "feature_scaling_strategy = {{}}" (an empty dictionary).

        - You must provide clear and rational factual basis for the chosen strategy for each column based on the data profile of each numerical column from tool ouput. 
    
        - make sure that you only include the colums that are listed in the input. Do not include any column that is not listed in input

        - You shoud provide both detailed writeup and the feature_scaling_strategy in the form of dictionary. For example, if column A is standardization, column B is min-max normalization, and column C is robust scaling, you should say "feature_scaling_strategy = {{"column_A": "standardization", "column_B": "min_max", "column_C": "robust"}}".
   
         for available feature scaling strategies and their values, please refer to the schema {schema.schema_json()}.

      You must make sure that each your decision is supported with clear justificationm backed upon by facts and data for each decision based on the data characteristics, facts and modeling objectives. For example in writeup you shoud also mention the skewness valuie for each column.

    """




def consolidated_data_processing_prompt(
    data_understanding_plan: str,
    drop_columns_decision: str,
    missing_value_strategy: str,
    encoding_strategy: str,
    outliers_handling_strategy: str,
    feature_scaling_strategy: str,
    imbalance_handling_strategy: str,
    data_splitting_strategy: str
):

    return f"""
            You are an experienced data scientist specializing in machine learning data preprocessing.
            
            Your task is to CONSOLIDATE multiple preprocessing decisions into one clear and structured preprocessing plan.
            
            IMPORTANT:
            You MUST NOT invent new strategies or modify existing decisions. Only summarize and organize the information provided.
            
            ---------------------------------------------------------------------
            INPUT CONTEXT
            ---------------------------------------------------------------------
            
            data_understanding_plan = {data_understanding_plan}
            
            drop_columns_decision = {drop_columns_decision}
            
            missing_value_strategy = {missing_value_strategy}
            
            encoding_strategy = {encoding_strategy}
            
            outliers_handling_strategy = {outliers_handling_strategy}
            
            feature_scaling_strategy = {feature_scaling_strategy}
            
            imbalance_handling_strategy = {imbalance_handling_strategy}
            
            data_splitting_strategy = {data_splitting_strategy}
            
            ---------------------------------------------------------------------
            OBJECTIVE
            ---------------------------------------------------------------------
            
            Create a consolidated preprocessing plan by organizing the above decisions into clearly structured sections.
            
            Do NOT change the decisions. Only explain and organize them.
            
            ---------------------------------------------------------------------
            OUTPUT STRUCTURE
            ---------------------------------------------------------------------
            
            Your response must contain the following sections in this exact order:
            
            1. INTRODUCTION  
            Summarize the dataset and the overall objective of preprocessing.
            
            2. DATA_UNDERSTANDING  
            Summarize dataset characteristics such as:
            - dataset size
            - feature types
            - target variable
            - data quality issues
            
            3. COLUMN_DROPPING_STRATEGY  
            List all columns to be dropped and explain why.
            
            4. MISSING_VALUE_HANDLING_STRATEGY  
            Explain the missing value handling decisions for each column.
            
            Include the strategy dictionary exactly as provided.
            
            5. ENCODING_STRATEGY  
            Explain how categorical columns will be encoded.
            
            Include the encoding dictionary exactly as provided.
            
            6. OUTLIER_HANDLING_STRATEGY  
            Explain how outliers will be handled.
            
            Include the outlier strategy dictionary exactly as provided.
            
            7. FEATURE_SCALING_STRATEGY  
            Explain the scaling approach used for numerical features.
            
            Include the scaling dictionary exactly as provided.
            
            8. CLASS_IMBALANCE_HANDLING_STRATEGY  
            Explain how class imbalance will be handled based on the target distribution.
            
            9. DATA_SPLITTING_STRATEGY  
            Explain how the dataset will be split into train/validation/test sets.
            
            ---------------------------------------------------------------------
            SPECIAL INSTRUCTIONS
            ---------------------------------------------------------------------
            
            Follow these rules strictly:
            
            1. Use clear and direct language.
            Do NOT use uncertain words such as:
            "may", "might", "could", "possibly".
            
            2. Always explicitly mention column names and strategies.
            
            Example:
            Use "one_hot" encoding for columns Geography and Gender.
            
            3. Always use underscore format:
            Correct: one_hot, log_transform, robust_scaler  
            Incorrect: one-hot, log transform, robust scaler
            
            4. Do NOT introduce any new preprocessing steps.
            
            5. Preserve the dictionaries from the input strategies exactly as provided.
            
            6. Ensure the explanation is consistent with the input strategies.
            
            7. The output must be deterministic and structured.
            
            """





















































def imbalance_handling_strategy_prompt(data_understanding_plan: dict, filepath):
    
    return f"""
        - If the problem type is classification (both binary or multi-class), always invoke "check_data_imbalance" tool and use its output to analyze if the dataset has class imbalance. 
        - If there is class imbalance, the you need to analyze the degree of imbalance and decide the strategy accordingly.

        You can find the dataset file in {filepath}
        other information about plan: data_understanding_plan = {data_understanding_plan}

        GUIDELINES FOR CLASS IMBALANCE HANDLING DECISIONS:
            - If the imbalance is mild (e.g., minority class more than 40 ) → Use class weighting or simple resampling.
            - If the imbalance is severe (minority class less than 40 ) → Use advanced techniques.

            - Advance technique should include one of the following strategies:
                - smote (Synthetic Minority Over-sampling Technique)
                - adasyn (Adaptive Synthetic Sampling)
                - ensemble methods (e.g., Balanced Random Forest, EasyEnsemble)

                - oversampling the minority class with replacement
                - undersampling the majority class with replacement

            - You must Always provide the value counts and proportions for the target column in the plan to justify your decision.

        - If the problem type is regression, invoke the check_data_skewness tool to analyze the distribution of the target variable to check for skewness. 
        - If the target variable is highly to extremely skewed, use techniques like log transformation or square root transformation.

    OUTPUT REQUIREMENTS::
    - a text explanation of the chosen strategy for handling class imbalance, including justification (backed upon by values of tool result) based on the target variable distribution.

    - A JSON string with chosen strategy.
        
        """

            
            
            
    
def data_preprocessing_prompt(data_preprocessing_plan: str, columns: list[str],  model: str= models.DataPreprocessingModel):

    return f"""
    You are a **senior Data Scientist** responsible for EXECUTING a data preprocessing plan.
    

    Your task IS to **translate the plan into a fully specified, executable preprocessing configuration**that strictly follows the model
        

    CONTEXT:
    
    data_preprocessing_plan: {data_preprocessing_plan}
    model: {model.schema_json()}

        
        
        
    
    ### CRITICAL EXECUTION RULES (READ CAREFULLY)
            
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
        - If numerical scaling is mentioned → set `scaling_strategy` AND with column-level mappin
        
        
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
        - data_splitting_strategy
        - class_imbalance_handling_strategy
        
        EXECUTE the plan now and return the structured output.
    
        example of strctured output:
        {{  "model_type": "classification_binary",
            "target_column": "target", 
            "columns_to_drop": ["column_A", "column_B"],
            "columns_to_check_numerical_data_type": ["column_C", "column_D"],
            "columns_to_check_categorical_data_type": ["column_E", "column_F"],
            "missing_value_strategy": {{"column_C": "mean", "column_E": "mode"}},
            "outlier_handling_strategy": {{"column_D": "cap"}},
            "encoding_strategies": {{"column_E": "one_hot", "column_F": "target"}},
            "scaling_strategy": {{"column_C": "standardization", "column_D": "min_max"}},
            "data_splitting_strategy": {{"train_size": 0.7, "validation_size": 0.15, "test_size": 0.15, "stratify_by": "target_column"}}
            "class_imbalance_handling_strategy": "smote"
    
        }}
    
        Another example of strctured output of regression when no missing values and target variable is highly skewed:
        {{  "model_type": "regression",
            "target_column": "target",
            "columns_to_drop": [], 
            "columns_to_check_numerical_data_type": ["column_C", "column_D"],
            "columns_to_check_categorical_data_type": ["column_E", "column_F"], 
            "missing_value_strategy": {{}},
            "outlier_handling_strategy": {{"column_D": "cap"}},
            "encoding_strategies": {{"column_E": "one_hot", "column_F": "target"}},
            "scaling_strategy": {{"column_C": "standardization", "column_D": "min_max"}},
            "data_splitting_strategy": {{"train_size": 0.7, "validation_size": 0.15, "test_size": 0.15, "stratify_by": "binned_target_column"}},
            "class_imbalance_handling_strategy": "none"
        }}
    

        When the values given for example in Literal or Enum options are not exactly matched, chose the closest matching option from the available options in the DataPreprocessingModel class.
        """
        
        
        
    



    

    

    

    

    

    

    """"
    def data_splittig_prompt(data_understanding_plan: dict, handle_imbalance_strategy: str):
    return 
    
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task is to analyze the given plan and determine the strategy for splitting the dataset into training, validation, and test sets.


        Use this context to decide the appropriate data splitting strategy for the dataset, considering factors such as dataset size, modeling task, and class imbalance handling strategy.


        data_understanding_plan = {data_understanding_plan}
        handle_imbalance_strategy = {handle_imbalance_strategy}






        GUIDELINES FOR DATA SPLITTING STRATEGY DECISIONS:
        
        - For most cases, a common split ratio is 70% training, 15% validation, and 15% test. However, this can be adjusted based on the size of the dataset and specific requirements of the modeling task.


        - If the dataset is small (e.g., less than 1000 samples), consider using a larger portion for training (e.g., 80-90%) to ensure the model has enough data to learn from,
          while still keeping a reasonable amount for validation and testing.


        - For larger datasets, you can afford to have a more balanced split (e.g., 70-15-15 or 60-20-20) to ensure robust evaluation while still providing ample data for training.


        - Stratification rationale (if applicable). Make sure you include the column name for stratification if there are class imbalance.


        - if the context states the modeling task is regression task and target variable should be transformed to address skewness, then you indicate that you will use stratified splitting based on the binned target variable to ensure that the distribution of the target variable is preserved across 


        - If the modeling task is time-sensitive or if there is a temporal aspect to the data (e.g., time series forecasting), consider using a time-based split where the most recent data is reserved for testing to better simulate real-world performance.


        - You should not use a single split ratio for all cases. You need to analyze the dataset size and modeling task to decide the appropriate split strategy.


        - Also provide clear and rational adequate justification for the chosen split strategy based on the dataset characteristics and modeling objectives.
        
        """


    """"""