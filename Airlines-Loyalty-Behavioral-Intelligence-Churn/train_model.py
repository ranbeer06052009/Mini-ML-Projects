import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import joblib

def load_data():
    train_df = pd.read_csv('train_data.csv')
    val_df = pd.read_csv('val_data.csv')
    return train_df, val_df

def main():
    train_df, val_df = load_data()
    
    # Feature Selection
    categorical_features = ['Province', 'Gender', 'Education', 'Marital Status', 'Loyalty Card']
    numeric_features = [
        'Salary', 'CLV', 
        'Hist_Total_Flights', 'Hist_Distance', 'Hist_Points_Accumulated', 'Hist_Points_Redeemed', 'Hist_Dollar_Cost', 
        'L6M_Total_Flights', 'L6M_Distance'
    ]
    
    features = categorical_features + numeric_features
    target = 'Target_Churn'
    
    X_train = train_df[features]
    y_train = train_df[target]
    
    X_val = val_df[features]
    y_val = val_df[target]
    
    print(f"Training features shape: {X_train.shape}")
    print(f"Validation features shape: {X_val.shape}")
    
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
        
    # Model 1: Random Forest
    print("\n--- Training Random Forest ---")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    
    rf_param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [5, 10, None]
    }
    
    rf_grid = GridSearchCV(rf_pipeline, rf_param_grid, cv=3, scoring='f1', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    
    print(f"Best RF Parameters: {rf_grid.best_params_}")
    
    y_pred_rf = rf_grid.predict(X_val)
    print("Random Forest Classification Report:")
    print(classification_report(y_val, y_pred_rf))
    
    # Model 2: Gradient Boosting
    print("\n--- Training Gradient Boosting ---")
    gb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(random_state=42))
    ])
    
    gb_param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__learning_rate': [0.05, 0.1],
        'classifier__max_depth': [3, 5]
    }
    
    gb_grid = GridSearchCV(gb_pipeline, gb_param_grid, cv=3, scoring='f1', n_jobs=-1)
    gb_grid.fit(X_train, y_train)
    
    print(f"Best GB Parameters: {gb_grid.best_params_}")
    
    y_pred_gb = gb_grid.predict(X_val)
    print("Gradient Boosting Classification Report:")
    print(classification_report(y_val, y_pred_gb))
    
    # Select best model based on validation F1 score
    f1_rf = f1_score(y_val, y_pred_rf)
    f1_gb = f1_score(y_val, y_pred_gb)
    
    if f1_gb > f1_rf:
        best_model = gb_grid.best_estimator_
        print("\nSelected Gradient Boosting as the best model.")
    else:
        best_model = rf_grid.best_estimator_
        print("\nSelected Random Forest as the best model.")
        
    joblib.dump(best_model, 'churn_model.pkl')
    print("Saved model to churn_model.pkl")

if __name__ == "__main__":
    main()
