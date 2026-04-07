
from sklearn.utils.class_weight import compute_sample_weight

SEARCH_SPACE = {

# =========================
# CLASSIFICATION MODELS
# =========================

"LogisticRegression": {
    "C": (1e-4, 10),
    "solver": ["liblinear", "saga", "lbfgs", "newton-cg"],
    
},

"RidgeClassifier": {
    "alpha": (1e-4, 10),
    "solver": ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga"],
   
    
},

"SGDClassifier": {
    "loss": ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"],
    "alpha": (1e-6, 1e-2),
    "max_iter": (1000, 5000),
    "learning_rate": ["constant", "optimal", "invscaling", "adaptive"],
 
},

"PassiveAggressiveClassifier": {
    "C": (0.01, 10),
    "max_iter": (100, 1000),
    "loss": ["hinge", "squared_hinge"]
},

"Perceptron": {
    "alpha": (1e-6, 1e-2),
    "max_iter": (1000, 5000),
    "eta0": (0.001, 1.0),
    "learning_rate": ["constant", "optimal", "invscaling", "adaptive"]
},

"LinearSVC": {
    "C": (0.001, 100),
    "loss": ["hinge", "squared_hinge"],
    "max_iter": (1000, 5000),
    "dual": [True, False],
   
},

"RandomForestClassifier": {
    "n_estimators": (50, 300),
    "max_depth": (3, 30),
    "min_samples_split": (2, 10),
    "min_samples_leaf": (2, 10),
    "max_features": ["sqrt", "log2", None],
    "bootstrap": [True, False],
   
},

"ExtraTreesClassifier": {
    "n_estimators": (50, 300),
    "max_depth": (3, 30),
    "min_samples_split": (2, 10),
    "min_samples_leaf": (2, 10),
    "max_features": ["sqrt", "log2", None],
    "bootstrap": [True, False],
   
},

"GradientBoostingClassifier": {
    "n_estimators": (50, 300),
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 10),
    "subsample": (0.5, 1.0),
    "max_features": ["sqrt", "log2", None]
},

"AdaBoostClassifier": {
    "n_estimators": (50, 300),
    "learning_rate": (0.01, 1.0),
    "algorithm": ["SAMME", "SAMME.R"]
},

"HistGradientBoostingClassifier": {
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 20),
    "max_iter": (100, 500),
    "min_samples_leaf": (20, 100),
    "l2_regularization": (0.0, 1.0)
},

"BaggingClassifier": {
    "n_estimators": (10, 200),
    "max_samples": (0.5, 1.0),
    "max_features": (0.5, 1.0),
    "bootstrap": [True, False]
},

"KNeighborsClassifier": {
    "n_neighbors": (3, 50),
    "weights": ["uniform", "distance"],
    "p": [1, 2],
    "algorithm": ["auto", "ball_tree", "kd_tree", "brute"]
},

"MultinomialNB": {
    "alpha": (0.001, 10),
    "fit_prior": [True, False]
},

"BernoulliNB": {
    "alpha": (0.001, 10),
    "fit_prior": [True, False],
    "binarize": (0.0, 1.0)
},

"GaussianNB": {
    "var_smoothing": (1e-12, 1e-6)
},

"XGBClassifier": {
    "n_estimators": (50, 300),
    "max_depth": (3, 12),
    "learning_rate": (0.001, 0.3),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "gamma": (0, 5),
    "reg_alpha": (0, 5),
    "reg_lambda": (0, 5)
},

"LGBMClassifier": {
    "n_estimators": (50, 300),
    "learning_rate": (0.001, 0.3),
    "num_leaves": (20, 200),
    "max_depth": (-1, 20),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "reg_alpha": (0, 5),
    "reg_lambda": (0, 5)
},

"CatBoostClassifier": {
    "iterations": (50, 300),
    "depth": (4, 10),
    "learning_rate": (0.001, 0.3),
    "l2_leaf_reg": (1, 10),
    "bagging_temperature": (0.0, 1.0),
    "random_strength": (0.0, 1.0)
},

"decision_tree_classifier": {
    "max_depth": (3, 30),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 10),
    "max_features": ["sqrt", "log2", None],
    "class_weight": [None, "balanced"]
},

# =========================
# REGRESSION MODELS
# =========================

"LinearRegression": {},

"Ridge": {"alpha": (1e-4, 100)},

"Lasso": {"alpha": (1e-4, 10)},

"ElasticNet": {"alpha": (1e-4, 10)},  # l1_ratio removed to avoid conditional

"SGDRegressor": {
    "alpha": (1e-6, 1e-2),
    "learning_rate": ["optimal", "adaptive"],
    "max_iter": (1000, 5000)
},

"PassiveAggressiveRegressor": {"C": (0.01, 10)},

"HuberRegressor": {"epsilon": (1.1, 2.0), "alpha": (1e-4, 1)},

"RANSACRegressor": {"min_samples": (0.1, 0.9)},

"TheilSenRegressor": {"max_subpopulation": (1000, 10000)},

"TweedieRegressor": {"power": (1, 2), "alpha": (1e-4, 10)},

"PoissonRegressor": {"alpha": (1e-4, 10)},

"GammaRegressor": {"alpha": (1e-4, 10)},

"QuantileRegressor": {"alpha": (1e-4, 10)},

"decision_tree_regressor": {
    "max_depth": (3, 30),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 10),
    "max_features": ["sqrt", "log2", None]
},

"RandomForestRegressor": {
    "n_estimators": (50, 300),
    "max_depth": (3, 30),
    "min_samples_split": (2, 10),
    "min_samples_leaf": (1, 6),
    "max_features": [1.0, 0.8, "sqrt", "log2"],
   
    "bootstrap": [True]
},

"ExtraTreesRegressor": {
    "n_estimators": (50, 300),
    "max_depth": (3, 30),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 10),
    "max_features": ["sqrt", "log2", None]
},

"GradientBoostingRegressor": {
    "n_estimators": (50, 300),
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 10),
    "subsample": (0.5, 1),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 10)
},

"AdaBoostRegressor": {
    "n_estimators": (50, 300),
    "learning_rate": (0.01, 1.0),
    "loss": ["linear", "square", "exponential"]
},

"HistGradientBoostingRegressor": {
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 20),
    "max_iter": (100, 500),
    "min_samples_leaf": (20, 100)
},

"KNeighborsRegressor": {
    "n_neighbors": (3, 50),
    "weights": ["uniform", "distance"],
    "p": [1, 2]
},

"XGBRegressor": {
    "n_estimators": (50, 300),
    "max_depth": (3, 12),
    "learning_rate": (0.001, 0.3),
    "subsample": (0.5, 1),
    "colsample_bytree": (0.5, 1),
    "gamma": (0, 5),
    "min_child_weight": (1, 10)
},

"LGBMRegressor": {
    "n_estimators": (50, 300),
    "learning_rate": (0.001, 0.3),
    "num_leaves": (20, 200),
    "max_depth": (-1, 20),
    "subsample": (0.5, 1),
    "colsample_bytree": (0.5, 1),
    "min_child_samples": (5, 50)
},

"CatBoostRegressor": {
    "iterations": (50, 300),
    "depth": (4, 10),
    "learning_rate": (0.001, 0.3),
    "l2_leaf_reg": (1, 10),
    "bagging_temperature": (0.0, 1.0)
}

}