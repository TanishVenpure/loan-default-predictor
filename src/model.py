from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV

def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model

def train_naive_bayes(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model

def tune_random_forest(X_train, y_train):
    model = RandomForestClassifier(class_weight='balanced')

    params = {
        'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]   
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=3,
        scoring='recall',  
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("Best Parameters:", grid.best_params_)

    return grid.best_estimator_

def best_random_forest(X_train, y_train):

    model = RandomForestClassifier(
        max_depth=5,
        min_samples_leaf=4,
        min_samples_split=5,
        n_estimators=100,
        class_weight='balanced',
        random_state=42
    )

    model.fit(X_train, y_train)

    return model