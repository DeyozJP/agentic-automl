#### Agentic AutoML
Agentic AutoML is a lightweight, easy-to-use platform that automates the end-to-end machine learning workflow. By simply providing a dataset and a natural language instruction, the system inteligently determines the task and performs data preprocessing, model selection, training, evaluation, hyperparameter tuning and reporting—delivering a ready-to-use trained model.

This project is designed for both machine learning engineers looking to speed up experimentation and non-technical users who want to build ML models with minimal effort.

#### Key Features
- Fully automated workflow for classification (binary & multi-class), regression, and single-series forecasting.
- Deterministic multi-step process with branching based on data characteristics and evaluation metrics. 
- Easy-to-use interface: simply provide a dataset and a natural language instruction.
- Generates final trained models and comprehensive evaluation reports
- Modular and extendable for future upgrades:
    - Multi-series forecasting
    - Feature engineering node
    - Unsupervised learning (clustering)


#### Folder Structure
```
ML_AGENTS/
├── data/                     # Dataset used in development process
├── graphs/                   # Workflow diagrams and visualizations
│   ├── nodes.py              # Core functions for langgraph nodes
|   |── workflow.py           # Compiled workflow of nodes
│   ├── workflows_full.png    # Diagram showing overall nodes and routes
│   └── workflows.mmd         # Code to generate langgrah diagram
├── logs/                     # Logs generated during experiments
├── models/                   # Schema, Model definitions and registry
│   ├── aggregation_map.py
│   ├── models.py
│   ├── models_registry.py
│   ├── scores_registry.py
│   └── search_spaces.py
├── prompts/                  # Predefined prompts for different tasks
│   ├── forecasting_prompts.py
│   ├── preprocessing_prompts.py
│   └── prompts.py
├── tools/                    # Utility tools for data analysis and validation
│   ├── data_analysis_tools.py
│   └── data_validation_tools.py
├── utils/                    # Helper functions and utility scripts
│   ├── logger_config.py
│   ├── normalize.py
│   ├── timeseries_util.py
│   ├── util.py
│   └── test.ipynb
├── main.py                   # Entry point of the system
```



#### How it works
The project follows a deterministic agentic workflow:

1. Planner – decides the route based on problem type and data.
2. Data Analysis Agent – analyzes dataset and selects preprocessing tools.
3. Data Preprocessing Agent – cleans and prepares data for modeling.
4. Supervised Learning – handles classification/regression:
5. Data validation
6. Model training & evaluation
7. Hyperparameter tuning
8. Final model selection, training and final evanuation on test set
9 Forecasting Agent – prepares data, evaluates models, and trains the best forecasting model.
10. Output – trained model and all the reports (Data Analysis Report, Model Evaluation Report, and Final Report)

![Workflow Graph](./graphs/workflows_full.png)

*Agentic AutoML workflow showing decision paths and model lifecycle.*

#### Installation 

1. Clone the repository
git clone <repo_url>
cd ML_AGENTS

2. Create a Virtual environment
python -m vevn .mlagentsvenv 

3. Activate virtual environment
source .mlagentsvenv/bin/activate   # Linux/macOS <br>
.\\.mlagentsvenv\\Scripts\\activate # windows

4. Install Dependencies:
pip install -r requirements.txt


#### Usage 
Run the main.py file from the terminal or alternative method to run the main.py scripts, while running the path to the dataset (csv file) must be provided. 
From terminal run like this     python main.py <path to the dataset>         
Then the main.py file will run and it will ask to provide the instruction. Just write a prompt what you would like a agent to do. For exaple "Build a classification model to predict a customer churn"


#### Future Enhancement
- Multi-series forecasting
- Feature engineering automation
- Unsupervised learning (clustering)
- GUI interface for non-technical users

#### Contribution
Contributions are welcome! You can help by:

- Adding new ML algorithms
- Extending workflow nodes
- Improving preprocessing techniques
- Writing detailed documentation

Please fork the repository, create a new branch, and submit a pull request.


#### Vide Demo 
Watch a short video demo here:
[Project Demo Video](https://www.loom.com/share/86ca91991fb54986860ae792b06da360)

