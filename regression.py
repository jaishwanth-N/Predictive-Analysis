import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from utils import plot_decision_tree, plot_feature_importance

def main():
    print("Loading Diabetes Dataset...")
    diabetes = load_diabetes()
    X = diabetes.data
    y = diabetes.target
    feature_names = diabetes.feature_names
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Decision Tree Regressor
    print("\n--- Decision Tree Regressor ---")
    regressor = DecisionTreeRegressor(random_state=42)
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("Mean Squared Error:", mse)
    print("R2 Score:", r2)
    
    # Visualization
    # Regression trees can be very deep, so we limit depth for visualization clarity if needed, 
    # but here we plot the full tree (might be large).
    plot_decision_tree(regressor, feature_names, None, "Decision Tree Regression", "dt_regression.png")
    plot_feature_importance(regressor, feature_names, "Feature Importance (Regression)", "feature_importance_regression.png")

if __name__ == "__main__":
    main()
