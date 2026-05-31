from src.data_preprocessing import load_data, preprocess_data, split_data
from src.model import (
    train_logistic,
    train_decision_tree,
    train_random_forest,
    train_naive_bayes,
    tune_random_forest,
    best_random_forest
)
from src.evaluate import evaluate_model, evaluate_with_threshold
from src.evaluate import plot_roc_curve
from src.evaluate import plot_precision_recall_curve

df = load_data("data/loan_default.csv")
df = preprocess_data(df)
X_train, X_test, y_train, y_test = split_data(df)

#log_model = train_logistic(X_train, y_train)
#tree_model = train_decision_tree(X_train, y_train)
#rf_model = train_random_forest(X_train, y_train)
#nb_model = train_naive_bayes(X_train, y_train)
#tunedrf_model= tune_random_forest(X_train, y_train)
bestrf_model = best_random_forest(X_train,y_train)
#evaluate_model(log_model, X_test, y_test, "Logistic Regression")
#evaluate_model(tree_model, X_test, y_test, "Decision Tree")
#evaluate_model(rf_model, X_test, y_test, "Random Forest")
#evaluate_model(nb_model, X_test, y_test, "Naive Bayes")
#evaluate_model(tunedrf_model, X_test, y_test, "Tuned Random Forrest")
evaluate_model(bestrf_model, X_test, y_test, "Best Random Forrest")
#evaluate_with_threshold(rf_model, X_test, y_test, 0.5, "RF Default")
#evaluate_with_threshold(rf_model, X_test, y_test, 0.3, "RF Tuned")
#evaluate_with_threshold(rf_model, X_test, y_test, 0.25, "RF Tuned")

#evaluate_with_threshold(tunedrf_model, X_test, y_test, 0.5, "RF Default")
#evaluate_with_threshold(tunedrf_model, X_test, y_test, 0.3, "RF Tuned")
#evaluate_with_threshold(tunedrf_model, X_test, y_test, 0.25, "RF Tuned")


plot_roc_curve(bestrf_model, X_test, y_test)
plot_precision_recall_curve(bestrf_model, X_test, y_test)