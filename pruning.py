import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from utils import check_dir

def main():
    print("Loading Breast Cancer Dataset for Pruning Experiments...")
    # Using Breast Cancer dataset as it's a binary classification problem suitable for pruning demonstation
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Pre-Pruning Experiments ---
    print("\n--- Pre-Pruning (Limiting Max Depth) ---")
    depths = range(1, 21)
    train_scores = []
    test_scores = []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        train_scores.append(clf.score(X_train, y_train))
        test_scores.append(clf.score(X_test, y_test))

    plt.figure(figsize=(10, 6))
    plt.plot(depths, train_scores, label='Train Accuracy')
    plt.plot(depths, test_scores, label='Test Accuracy')
    plt.xlabel('Max Depth')
    plt.ylabel('Accuracy')
    plt.title('Pre-Pruning: Accuracy vs Max Depth')
    plt.legend()
    check_dir('plots')
    plt.savefig('plots/pre_pruning_max_depth.png')
    plt.close()
    print("Saved plot: plots/pre_pruning_max_depth.png")
    
    # --- Post-Pruning (Cost Complexity Pruning) ---
    print("\n--- Post-Pruning (Cost Complexity Pruning) ---")
    clf = DecisionTreeClassifier(random_state=42)
    path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities
    
    print(f"Found {len(ccp_alphas)} alphas.")

    clfs = []
    for ccp_alpha in ccp_alphas:
        clf = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp_alpha)
        clf.fit(X_train, y_train)
        clfs.append(clf)
    
    # Remove the last element in clfs and ccp_alphas, because it is the trivial tree with only one node.
    clfs = clfs[:-1]
    ccp_alphas = ccp_alphas[:-1]

    train_scores = [clf.score(X_train, y_train) for clf in clfs]
    test_scores = [clf.score(X_test, y_test) for clf in clfs]

    plt.figure(figsize=(10, 6))
    plt.plot(ccp_alphas, train_scores, marker='o', label="Train", drawstyle="steps-post")
    plt.plot(ccp_alphas, test_scores, marker='o', label="Test", drawstyle="steps-post")
    plt.xlabel("alpha (ccp_alpha)")
    plt.ylabel("Accuracy")
    plt.title("Post-Pruning: Accuracy vs Alpha")
    plt.legend()
    plt.savefig('plots/post_pruning_alpha.png')
    plt.close()
    print("Saved plot: plots/post_pruning_alpha.png")
    
    # Find optimal alpha
    # Use the alpha that gives the max test score
    best_idx = np.argmax(test_scores)
    best_alpha = ccp_alphas[best_idx]
    print(f"Optimal Alpha: {best_alpha}")
    print(f"Best Test Accuracy: {test_scores[best_idx]}")

if __name__ == "__main__":
    main()
