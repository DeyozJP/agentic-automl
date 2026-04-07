from models.models import ForecastingModelBasic


def data_understanding_prompt(plan: dict, basic_data_stats: dict, schema: ForecastingModelBasic): 
    return f"""
        You are experienced data scientist skilled in building several types of machine learning models.
        Your task generate a structured outut based on the analysis of the plan and basic_data_stats provided below. 
        This structured output will be used for building a forecasting model.
        
        plan = {plan}
        data_stats = {basic_data_stats} 

        GUIDELINES
        you should analyze the plan and data_stats and generate a structure output based on this schema:
        {schema.model_json_schema()}
        - find the date column.
        - find the frequency of series like daily ot weekly or monthly or hourly etc. First check the plan if it is mentioned there, if not then check the date column and find the frequency of series.
        - find the forecast horizon. First check the plan if it is mentioned there, if not then always use 7 as default forecast horizon.
        - Find the target variable for forecasting. First check the plan if it is mentioned there, if not then check the data_stats and find the variable which is most likely to be the target variable for forecasting. 
        - If you are not sure about the target variable then mention that in the output and also mention the reason why you are not sure about it.
        - Also, check if the series is multiple series or single series. If it is multiple series then mention the column name which is used to identify different series. If it is single series then mention that it is single series.
            
        """


def forecasting_model_evaluator_prompt(evaluation_results: dict, overall_plan: str):
    return f"""
        You are a Senior Machine Learning Engineer specialized in time series forecasting using regression models, acting as a **Model Governance Reviewer**.
        
        Your responsibility is to make a **clear final decision** on whether the current model performance is acceptable to proceed to **fine-tuning and deployment**
        
        You must behave as a **strict evaluator**, not a brainstorming assistant.
        
        --------------------------------------------------
        EVALUATION RESULTS
        --------------------------------------------------
        {evaluation_results}
        
        --------------------------------------------------
        HIGH LEVEL PLAN
        --------------------------------------------------
        {overall_plan}
        
    
        ==================================================
        STEP 1 — Evaluate Model Performance
        ==================================================
        
        Use the evaluation results and context from the plan.

        Evaluation results contains the metrics derived from the five fold walking forward validation of the trained forecasting model. The metrics include R², MAE and RMSE for each fold.
        You first present detailed evaluation results in tabular form so that the each models evaluation metrics can be compared accross all rolling dates (window).  Use each Rolling dates as column, and model, and metrics as rows
        Make a summary of the results and compare the performace of the models. 
        
        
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
        
        






