import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils import plot_decision_tree, plot_feature_importance

def main():
    print("Loading Iris Dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    class_names = list(iris.target_names)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 1. Gini Index
    print("\n--- Decision Tree (Gini) ---")
    clf_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
    clf_gini.fit(X_train, y_train)
    y_pred_gini = clf_gini.predict(X_test)
    print("Accuracy (Gini):", accuracy_score(y_test, y_pred_gini))
    print(classification_report(y_test, y_pred_gini))

    plot_decision_tree(clf_gini, feature_names, class_names, "Decision Tree (Gini)", "dt_classification_gini.png")
    plot_feature_importance(clf_gini, feature_names, "Feature Importance (Gini)", "feature_importance_gini.png")

    # 2. Entropy
    print("\n--- Decision Tree (Entropy) ---")
    clf_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)
    clf_entropy.fit(X_train, y_train)
    y_pred_entropy = clf_entropy.predict(X_test)
    print("Accuracy (Entropy):", accuracy_score(y_test, y_pred_entropy))
    print(classification_report(y_test, y_pred_entropy))

    plot_decision_tree(clf_entropy, feature_names, class_names, "Decision Tree (Entropy)", "dt_classification_entropy.png")
    plot_feature_importance(clf_entropy, feature_names, "Feature Importance (Entropy)", "feature_importance_entropy.png")

if __name__ == "__main__":
    main()
