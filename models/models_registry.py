from sklearn.linear_model import(
    LogisticRegression,
    LinearRegression,
    RidgeClassifier,
    Ridge,
    Lasso,
    ElasticNet,
    SGDClassifier,
    SGDRegressor,
    PassiveAggressiveClassifier,
    PassiveAggressiveRegressor, 
    Perceptron,
    HuberRegressor,
    RANSACRegressor,
    TheilSenRegressor,
    TweedieRegressor,
    PoissonRegressor,
    GammaRegressor,
    QuantileRegressor,
    LogisticRegressionCV,
    LassoCV,
    RidgeCV,
    ElasticNetCV,
    MultiTaskLasso,
    MultiTaskElasticNet,
    MultiTaskLassoCV,
    MultiTaskElasticNetCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    ARDRegression,
    BayesianRidge,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    RANSACRegressor,
    HuberRegressor,
    TheilSenRegressor,
    TweedieRegressor,
    PoissonRegressor,
    GammaRegressor,
    QuantileRegressor)

from sklearn.ensemble import(
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    BaggingClassifier,
    StackingClassifier,
    VotingClassifier,
    IsolationForest,
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    BaggingRegressor,
    StackingRegressor,
    VotingRegressor,
    IsolationForest)
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor



models = {
    "LogisticRegression": LogisticRegression,
    "RidgeClassifier": RidgeClassifier,
    "SGDClassifier": SGDClassifier,
    "PassiveAggressiveClassifier": PassiveAggressiveClassifier,
    "Perceptron": Perceptron,
    "LinearSVC": LinearSVC,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "AdaBoostClassifier": AdaBoostClassifier,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    "BaggingClassifier": BaggingClassifier,
    "StackingClassifier": StackingClassifier,
    "VotingClassifier": VotingClassifier,
    "IsolationForest": IsolationForest,  
    "XGBClassifier": XGBClassifier,  
    "LGBMClassifier": LGBMClassifier,  
    "CatBoostClassifier": CatBoostClassifier,
    "KNeighborsClassifier": KNeighborsClassifier,
    "MultinomialNB": MultinomialNB,
    "BernoulliNB": BernoulliNB,
    "GaussianNB": GaussianNB,
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ElasticNet": ElasticNet,
    "SGDRegressor": SGDRegressor,
    "PassiveAggressiveRegressor": PassiveAggressiveRegressor,
    "HuberRegressor": HuberRegressor,
    "RANSACRegressor": RANSACRegressor,
    "TheilSenRegressor": TheilSenRegressor,
    "TweedieRegressor": TweedieRegressor,
    "PoissonRegressor": PoissonRegressor,
    "GammaRegressor": GammaRegressor,
    "QuantileRegressor": QuantileRegressor,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "AdaBoostRegressor": AdaBoostRegressor,
    "ExtraTreesRegressor": ExtraTreesRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "BaggingRegressor": BaggingRegressor,
    "StackingRegressor": StackingRegressor,
    "VotingRegressor": VotingRegressor,  
    "IsolationForest": IsolationForest,  
    "XGBRegressor": XGBRegressor,  
    "LGBMRegressor": LGBMRegressor,  
    "CatBoostRegressor": CatBoostRegressor, 
    "KNeighborsRegressor": KNeighborsRegressor,
    "decision_tree_classifier": DecisionTreeClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
}

tree_based_models ={
    "decision_tree_classifier": DecisionTreeClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "AdaBoostClassifier": AdaBoostClassifier,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    "BaggingClassifier": BaggingClassifier,
    "StackingClassifier": StackingClassifier,
    "VotingClassifier": VotingClassifier,
    "IsolationForest": IsolationForest,  
    "XGBClassifier": XGBClassifier,  
    "LGBMClassifier": LGBMClassifier,  
    "CatBoostClassifier": CatBoostClassifier,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "AdaBoostRegressor": AdaBoostRegressor,
    "ExtraTreesRegressor": ExtraTreesRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "BaggingRegressor": BaggingRegressor,
    "StackingRegressor": StackingRegressor,
    "VotingRegressor": VotingRegressor,  
    "IsolationForest": IsolationForest,  
    "XGBRegressor": XGBRegressor,  
    "LGBMRegressor": LGBMRegressor,  
    "CatBoostRegressor": CatBoostRegressor,
}


fallback_classification_algorithms = [LogisticRegression, RandomForestClassifier, SVC]
fallback_regression_algorithms = [LinearRegression, RandomForestRegressor, SVR]
fallback_evaluation_metrics_classifications = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
fallback_evaluation_metrics_regression = ["mse", "mae", "r2_score"]


# if __name__ == "__main__":
    # print("Available Classifier Models:")
    # for model_name in models.keys():
        # print(f"- {model_name}")
    
    # print("\nAvailable Regressor Models:")
    # for model_name in models.keys():
        # if "Regressor" in model_name:
            # print(f"- {model_name}")







forecasting_models = {
    'lr': LinearRegression,
    'dt': DecisionTreeRegressor,
    'rf': RandomForestRegressor,
    'hgb':HistGradientBoostingRegressor,
    'et': ExtraTreesRegressor,
    "xgb":XGBRegressor,
    'lgbm': LGBMRegressor,
}