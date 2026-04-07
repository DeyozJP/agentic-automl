from langgraph.graph import StateGraph, START, END 
from langgraph.checkpoint.memory import MemorySaver
from functools import partial
import sys


from graphs import nodes 
# import nodes
from langgraph.prebuilt import ToolNode, tools_condition

#=============================Workflow Graph========================================

def workflow(filepath):
    #Initialize the workflow
    graph = StateGraph(nodes.MLAgentState)

    # Add all the nodes 
    plan = partial(nodes.plan, filepath=filepath)
    graph.add_node("planner", plan)
    graph.add_node("Forecasting_Data_Analysis", nodes.forecasting_data_analysis)
    graph.add_node("Data Analyst Agent", nodes.data_analysis_plan)
    graph.add_node("Forecasting_Preparation_and_Training", nodes.forecasting_prep_and_training)
    graph.add_node("Forecasting_Model_Evaluation", nodes.generate_forecasting_models_evaluation_report)
    graph.add_node("Train_Best_Forecasting_Model", nodes.full_train_forecasting_model)
    tool_node = ToolNode(tools=nodes.tools)
    graph.add_node("Data Analysis Tools", tool_node)
    graph.add_node("Data Preprocessing Agent", nodes.data_preprocessing)
    graph.add_node("Correct Preprocessing Error", nodes.correct_preprocessing_error)
    graph.add_node("Supervised", nodes.supervised)
    # graph.add_node("Unsupervised", nodes.unsupervised)
    # graph.add_node("Forecasting", nodes.forecasting)
    graph.add_node("Data Validation", nodes.evaluate_preprocessed_data)
    graph.add_node("Correct Validation Error", nodes.correct_data_validation_error)
    graph.add_node("Train Models", nodes.train_models)
    graph.add_node("Evaluate Models", nodes.generate_evaluation_report)
    graph.add_node("Tune Hyperparameters", nodes.tune_hyperparameters)
    graph.add_node("Feature Engineering", nodes.feature_engineering)
    graph.add_node("Other Strategy", nodes.other_strategy)
    graph.add_node("Final Train Model", nodes.final_train_evaluation)

    # Add edges between nodes
 
    graph.add_edge(START, "planner")

    graph.add_conditional_edges("planner", nodes.data_analysis_router, 
               {
                   "forecasting_data_analysis": "Forecasting_Data_Analysis",
                   "data_analysis": "Data Analyst Agent",
                   None: END
                   }
                )
    
    
    # graph.add_edge("planner", "Data Analyst Agent")
    #-----------------------------------Forecasting Workflow Edges------------------------------
    graph.add_edge("Forecasting_Data_Analysis", "Forecasting_Preparation_and_Training")
    graph.add_edge("Forecasting_Preparation_and_Training", "Forecasting_Model_Evaluation")
    graph.add_edge("Forecasting_Model_Evaluation", "Train_Best_Forecasting_Model")
    graph.add_edge("Train_Best_Forecasting_Model", END)



    #------------------------Supervised Learning Workflow Edges-----------------------------
    graph.add_conditional_edges(
        "Data Analyst Agent",
        tools_condition, 
        {
            "tools": "Data Analysis Tools",
            "__end__": "Data Preprocessing Agent"
            
        },
        
    )
    graph.add_edge("Data Analysis Tools", "Data Analyst Agent")
    
    graph.add_conditional_edges("Data Preprocessing Agent", nodes.preprocessing_and_model_router, 
                                {
                                    "Correct Preprocessing Error": "Correct Preprocessing Error",
                                    "supervised": "Supervised",
                                    # "unsupervised": "Unsupervised",
                                    # "forecasting": "Forecasting",
                                    # "nlp": "NLP",
                                }
        )
    
    graph.add_edge("Correct Preprocessing Error", "Data Preprocessing Agent")
    graph.add_edge("Supervised", "Data Validation")
    # graph.add_edge("Unsupervised", "Data Validation")
    # graph.add_edge("Forecasting", "Data Validation")
    # graph.add_edge("NLP", "Data Validation")
    graph.add_conditional_edges("Data Validation", nodes.model_train_router,
                                {
                                    "correct_error": "Correct Validation Error",
                                    "train_models": "Train Models",
                                    }
        )
    graph.add_edge("Correct Validation Error", "Data Validation")
    graph.add_edge("Train Models",  "Evaluate Models")
    graph.add_conditional_edges("Evaluate Models", nodes.post_training_router,{
        "hyperparameter_tuning": "Tune Hyperparameters",
        "feature_engineering": "Feature Engineering",
        "other_strategy": "Other Strategy",
    })

    # graph.add_edge("Feature Engineering", "Data Validation") # Needs logic to implement.
    # graph.add_edge("Other Strategy", "Data Validation")
    graph.add_edge("Tune Hyperparameters", "Final Train Model")
    graph.add_edge("Final Train Model", END)

    # Initialize memory saver
    checkpoint = MemorySaver()

    # Compile the workflow
    compiled_workflow = graph.compile(checkpointer=checkpoint)

    return compiled_workflow

if __name__ == "__main__":
    wf = workflow(None)
    mermaid = wf.get_graph().draw_mermaid()
    with open("workflows.mmd", "w") as f:
        f.write(mermaid)
    
    
    
    

