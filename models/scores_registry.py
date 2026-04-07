from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    classification_report,
    explained_variance_score,
    max_error,
    mean_squared_log_error,
    mean_poisson_deviance,
    mean_gamma_deviance,
    mean_absolute_percentage_error,
    median_absolute_error,
    mean_tweedie_deviance,
)


from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

scalers = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    
}




classification_metrics = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1_score": f1_score,
    "roc_auc": roc_auc_score,
    "confusion": confusion_matrix,
    "classification": classification_report,
    "accuracy_score": accuracy_score,
    "precision_score": precision_score,
    "recall_score": recall_score,
    "f1_score": f1_score,
    "roc_auc_score": roc_auc_score,
    "confusion_matrix": confusion_matrix,
    "classification_report": classification_report,
    "classification_metrics": confusion_matrix,
    "classification_reports": classification_report,

}

regression_metrics = {
    "mse": mean_squared_error,
    "mae": mean_absolute_error,
    "r2_score": r2_score,
    "explained_variance": explained_variance_score,
    "max_error": max_error,
    "mean_squared_log_error": mean_squared_log_error,
    "mean_poisson_deviance": mean_poisson_deviance,
    "mean_gamma_deviance": mean_gamma_deviance,
    "mean_absolute_percentage_error": mean_absolute_percentage_error,
    "median_absolute_error": median_absolute_error,
    "mean_tweedie_deviance": mean_tweedie_deviance,
    "mean_squared_error": mean_squared_error,
    "mean_absolute_error": mean_absolute_error,
    "r_squared_score": r2_score,
    "mean-squared-error": mean_squared_error,
    "mean-absolute-error": mean_absolute_error,
}


metrics = classification_metrics.copy()

metrics.update(regression_metrics)





if __name__ == "__main__":
    print("Available Classification Metrics:")
    print(metrics)
    
    
    
    
    