import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import os

def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def plot_decision_tree(clf, feature_names, class_names, title, filename):
    plt.figure(figsize=(20,10))
    plot_tree(clf, feature_names=feature_names, class_names=class_names, filled=True, rounded=True)
    plt.title(title)
    check_dir('plots')
    plt.savefig(f'plots/{filename}')
    plt.close()
    print(f"Saved plot: plots/{filename}")

def plot_feature_importance(clf, feature_names, title, filename):
    importance = clf.feature_importances_
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(importance)), importance, align='center')
    plt.yticks(range(len(importance)), feature_names)
    plt.xlabel("Feature Importance")
    plt.title(title)
    check_dir('plots')
    plt.savefig(f'plots/{filename}')
    plt.close()
    print(f"Saved plot: plots/{filename}")
