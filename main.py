import pandas as pd
from pathlib import Path

# Load bank.csv from the folder containing main.py
data_path = Path(__file__).resolve().parent / "bank.csv"
data = pd.read_csv(data_path, sep=";")

# show the number of rows and columns
print("Dataset shape", data.shape)

# show the first five rows
print(data.head())

# List every column name.
print("\nColumns:")
print(data.columns.tolist())

# Count how many examples belong to each target class.
print("\nTarget counts:")
print(data["y"].value_counts())

# Next session:
# 1. Understand the dataset's columns.
# 2. Choose the input features and remove call duration.
# 3. Prepare a train/test split and try a simple baseline model.
# Show oclumn type snad how many non-missing values each has
data.info()

# count missing vlaues in each column
print("\nMissing values:")
print(data.isna().sum())

# Count duplicate rows
print("\nDuplicate rows:", data.duplicated().sum())

# Count entries recorded as "unknown"
print("\nUnknown values:")
print(data.isin(["unknown"]).sum())

# Summarise numeric columns
print("\nNumeric summary:")
print(data.describe().round(2))

# Show each text column's categories and their counts
for column in data.select_dtypes(include=["str", "object"]).columns:
    print(f"\n{column}:")
    print(data[column].value_counts())


"""
DATASPLIT
"""

from sklearn.model_selection import train_test_split

#Inputs: everything except the target and call duration
x = data.drop(columns=["y", "duration"]) # y is answer we wnat to predict

# Target: what we want to predict
y = data["y"]

# 80% for training, 20% for final testing
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y # when splitting keep roughly the same percentage of each asnwers in both groups
)

print("Training inputs:", X_train.shape) # shape tells how mnay rows and columns a Dataframe has
print("Test inputs:", X_test.shape)
print("\nTraining target counts:")
print(y_train.value_counts())

"""
DATA PREPROCESSING
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Get the names of numeric and text input columns
numeric_columns =   X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(exclude="number").columns

# Define how each group of columns should be prepared
preprocessor = ColumnTransformer(
    transformers=[
        # we call our operation(num) which uses standard scaler on age and balance
        # # StandardScaler: scaled value = (value - training mean) / training standard deviation
        ("num", StandardScaler(), numeric_columns),
        # cat / our operation creates indictor column fro the categories.
        # onehotencoder creates the 0/1 indicator oclumns
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

print("Numeric columns:", numeric_columns.tolist())
print("Categorical columns:", categorical_columns.tolist())

"""
FIRST MODEL
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Connect data prepartion to the classfier
model = Pipeline(steps=[
    ("processing", preprocessor), 
    # Logistic regression learns feature weights to estimate the probability
    # that a client will subscribe, then classifies them as "yes" or "no".
    ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# .fit trains logistic regression on the preprocessed X_train,
# adjusting its weights using the correct answers in y_train.
model.fit(X_train, y_train)
print("Model training complete")

"""
FIVE FOLD CROSS VALIDATION
"""
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

# Five folds with similar yes/no proportions
# StratiFiedKFold defines how to divide the data into folds/groups
# random_state=42 Make the shuffle repeatable, so reruns produce the same folds
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Treat "yes" as the positive class
# We focus precision, recall, and F1 on “yes” because we want to know how well it identifies potential subscribers.
scoring = {  # we create python dictionary contiang pairs "name we give the result": how_to_calculate_it
    "accuracy": "accuracy",
    "precision": make_scorer(
        # pos_label means “which label should count as the positive class?”
        precision_score, pos_label="yes", zero_division=0
    ),
    "recall": make_scorer(
        # Return 0 if the metric would require division by zero
        recall_score, pos_label="yes", zero_division=0
    ),
    "f1": make_scorer(
        f1_score, pos_label="yes", zero_division=0
    )
}

# Train and evaluate fresh pipeline copies across the five folds
cv_results = cross_validate(
    model, # Our pipeline: preprocessing followed by logistic regression
    X_train, # The 3,616 clients’ input information
    y_train, # Their correct yes/no answers
    cv=cv, # The five-fold splitting instructions we created
    scoring=scoring # The dictionary of metrics we want calculated
)

print("\nLogistic regression — cross-validation:")
for metric in scoring:
    scores = cv_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")

"""
MOST FRQUENT
"""
from sklearn.dummy import DummyClassifier

# Always predict the most comon class in the training fold
# DummyClassifier ignores the input features and simply learns which answer is most frequent
baseline = DummyClassifier(strategy="most_frequent")

# Use the same folds and metrics as logsitic regression
baseline_results = cross_validate(
    baseline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

print("\nAlways-no baseline — cross-validation:")
for metric in scoring:
    scores = baseline_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")

"""
LOGISTIC REGRESSION WITH class_weight="balanced"
"""

from sklearn.base import clone

# Copy the pipeline settings without copyign its learned weigths and create a fresh model
balanced_model = clone(model)

# Give the less frequent class more influence during training
# set_parmas simple mean chage setting
balanced_model.set_params(classifier__class_weight="balanced")

# Evaulate using the same folds adn metrics 
balanced_results = cross_validate(
    balanced_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

print("\nBalanced logistic regression — cross-validation:")
for metric in scoring:
    scores = balanced_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")

"""
DESCION TREE
"""
from sklearn.tree import DecisionTreeClassifier

# Copy the pipeline and replace logistic regression with a decision tree
tree_model = clone(model)

tree_model.set_params(classifier=DecisionTreeClassifier(max_depth=5,min_samples_leaf=10,random_state=42))

# Evaluate using the same folds and metrics
tree_results = cross_validate(
    tree_model, X_train, y_train, cv=cv, scoring=scoring
)

print("\nDecision tree — cross-validation:")
for metric in scoring:
    scores = tree_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")

"""
DESCSION TREE WITH WIRGHTED CLASSES
"""
balanced_tree = clone(tree_model)
balanced_tree.set_params(classifier__class_weight="balanced")

balanced_tree_results = cross_validate(
    balanced_tree, X_train, y_train, cv=cv, scoring=scoring
)

print("\nBalanced Decision tree — cross-validation:")
for metric in scoring:
    scores = balanced_tree_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")

"""
RANDOM FOREST
"""
from sklearn.ensemble import RandomForestClassifier

# Keep the preprocessing and replace the classifier with a random forest
forest_model = clone(model)

forest_model.set_params(classifier=RandomForestClassifier(
    n_estimators=100, # Build 100 trees
    min_samples_leaf=5, # require at least 5 training samples in each leaf
    class_weight="balanced", # give the rarer class more weight
    random_state=42, # make the random choices repeatable
    n_jobs=-1 # use all avaialble cpu cores to speed up training
    )
)

# Evaluate using the same folds and metrics
forest_results = cross_validate(
    forest_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

print("\nBalanced random forest — cross-validation:")
for metric in scoring:
    scores = forest_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f}")


"""
Logistic Regression Hyperparameter Tuning

"""
from sklearn.model_selection import GridSearchCV

# Settings to compare: 4 C values x 2 class-weight options
logistic_grid = { # Grid is combination of all the settings
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__class_weight": [None, "balanced"]
}

logistic_search = GridSearchCV(
    estimator=clone(model), 
    param_grid=logistic_grid, # try grid above or all 8 combinations
    scoring=scoring, # Measure accuracy, precision, recall and F1
    # refit="f1": choose the settings with the highest mean cross-validation F1,
    # then train the selected model on all training data, leaving the test set untouched.
    refit="f1",
    cv=cv, # use out five-fold splitting instructions
    n_jobs=2, # run up to two fits simultanesoult
    verbose=1 # print basic progress information
)

# Compare settings using only the training data
logistic_search.fit(X_train, y_train)

print("\nBest logistic regression settings:")
print(logistic_search.best_params_) # gridsearchcv created best_parmas to store the winning settings

print("Best man CV f1:", round(logistic_search.best_score_,3))  # we round up the best score to 3 decimal places

"""
Decsion Tree Hyperparameter Tuning

"""

tree_grid = {
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_leaf": [5, 10, 20],
    "classifier__class_weight": [None, "balanced"]
}

tree_search = GridSearchCV(
    estimator=clone(tree_model),
    param_grid=tree_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=2, # Train two decisons tree at once
    verbose=1
)

tree_search.fit(X_train, y_train)

print("\nBest decision tree settings:")
print(tree_search.best_params_)
print("Best mean CV F1:", round(tree_search.best_score_,3))

"""
Radnom Forest Tree Hyperparameter Tuning

"""

forest_grid = {
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_leaf": [5, 10],
    "classifier__class_weight": [None, "balanced"]
}


forest_search = GridSearchCV(
    # Each forest build its 100 tree one at a time
    estimator=clone(forest_model).set_params(classifier__n_jobs=1),
    param_grid=forest_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    # run two fits at once, with one worker per forest,
    n_jobs=2, # train 2 forests at once
    verbose=2
)

forest_search.fit(X_train, y_train)
print("\nBest random forest settings:")
print(forest_search.best_params_)
print("Best mean CV F1:", round(forest_search.best_score_,3))

"""
Automatically select the model with highest CV F1

"""

searches = {
    "Logistic regression": logistic_search,
    "Decision tree": tree_search,
    "Random forest": forest_search
}

best_name = None
best_score = -1 # Below every possible F1 score

for name, search in searches.items():
    print(name, "- mean CV F1:", round(search.best_score_,3))

    if search.best_score_ > best_score:
        best_score = search.best_score_
        best_name = name

best_search = searches[best_name]
best_model = best_search.best_estimator_

print("\nSelected model:", best_name)
print("Best settings:", best_search.best_params_) # prints the hyperparameter combination that won
print("Mean CV F1:", round(best_search.best_score_, 3))

"""
Comparison table containing accuracy, precision, recall, and F1 for each model’s winning settings.

"""
from pathlib import Path

# Collect CV metrics for each model winning settings
comparison_rows = []

for name, search in searches.items():
    best_index = search.best_index_
    results = search.cv_results_

    comparison_rows.append({
        "Model": name,
        "Accuracy": results["mean_test_accuracy"][best_index],
        "Precision": results["mean_test_precision"][best_index],
        "Recall": results["mean_test_recall"][best_index],
        "F1": results["mean_test_f1"][best_index]
    })

# Create a table and put the higheest F1 first
comparison_table = pd.DataFrame(comparison_rows)
comparison_table = comparison_table.sort_values(
    by="F1", ascending=False
)

print("\nCross-validation comparison:")
print(comparison_table.round(3).to_string(index=False))

# Save besides main.py, inside a results folder
#__file__ is the current file running and Path make it a path object
# we get the absoulte path of my current folder using .resolve()
results_dir = Path(__file__).resolve().parent / "results"  # adds folder name results to that path
results_dir.mkdir(exist_ok=True) # if it exists dont raise an error 

comparison_table.to_csv( # CSV is a text file containing rows and colmuns
    results_dir / "model_comparison.csv",
    index=False # dont save pandas extra row numbers
)

"""
Save the results for every hyperparameter combinations we tested

"""

# Save all the tuning results for each model
for name, search in searches.items():
    tuning_table = pd.DataFrame(search.cv_results_)

    # Put the combinations with the highest mean F1 first
    tuning_table = tuning_table.sort_values(
        by="mean_test_f1",
        ascending=False
    )

    # NEW: print scores for every settings combination
    print("\nTuning results:", name)
    print(tuning_table[
        ["params", "mean_test_accuracy", "mean_test_precision",
         "mean_test_recall", "mean_test_f1"]
    ].to_string(index=False))

    filename = name.lower().replace(" ", "_") + "_tuning.csv"

    tuning_table.to_csv(
        results_dir / filename,
        index = False
    )

    print("Saved:", filename)

"""
Plot each tuned model’s mean CV F1,

"""
import matplotlib.pyplot as plt

# Create the whole figure and the plotting area
fig, ax = plt.subplots(figsize=(8,5))

# Draw one bar per model
bars = ax.bar(
    comparison_table["Model"],
    comparison_table["F1"],
    color="steelblue"
)

# Label the chart
ax.set_title("Tuned models: five-fold cross-validation")
ax.set_ylabel("Mean validation F1 for 'yes'") 
ax.set_ylim(0, 1) # shows the full possible F1 range

# Show each bar's score to three decimal places
ax.bar_label(bars, fmt="%.3f", padding=3)

# Adjust spacing so labels fit and save the plot
fig.tight_layout()
fig.savefig(results_dir / "model_comparison.png", dpi=300)

plt.show()
plt.close(fig)

"""
how well our chosen random forest performs on the test data it hasn’t seen before, 
and compares it with always guessing “no.”

"""
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# The selected pipeline is already trained on all training data
test_predictions = best_model.predict(X_test)

# Train the baseline using only the training data
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

# Evaulate both against the actual test labels
test_rows = []

for name, predictions in [
    ("Baseline", baseline_predictions),
    (best_name, test_predictions)
]:
    test_rows.append({
        "Model": name, 
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test,predictions, pos_label="yes", zero_division=0),
        "Recall": recall_score(y_test, predictions, pos_label="yes", zero_division=0),
        "F1": f1_score(y_test, predictions, pos_label="yes", zero_division=0)
    })

test_table = pd.DataFrame(test_rows)

print("\nFinal test results:")
print(test_table.round(3).to_string(index=False))

test_table.to_csv(results_dir / "test_results.csv", index=False)

"""
Confusion matrix to exactly see the exact numbers of correct predictions

"""
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Rows = actual labels; columns = predicted labels
cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=["no", "yes"]
)

print("\nConfusion matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["no", "yes"]
)

fig, ax = plt.subplots(figsize=(6, 5))
display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Random forest: final test set")

fig.tight_layout()
fig.savefig(results_dir / "confusion_matrix.png", dpi=300)
plt.show()
plt.close(fig)