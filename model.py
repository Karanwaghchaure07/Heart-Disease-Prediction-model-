import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Column names as per UCI documentation
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Read the dataset
raw_df = pd.read_csv('heart.csv', header=None, names=columns)

# Replace '?' with np.nan
raw_df.replace('?', np.nan, inplace=True)

# Convert columns to appropriate dtypes
for col in ['ca', 'thal']:
    raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')

# Target: 0 = no disease, 1-4 = disease (binary classification)
raw_df['target'] = raw_df['target'].apply(lambda x: 1 if int(x) > 0 else 0)

# Features and target
X = raw_df.drop('target', axis=1)
y = raw_df['target']

# Categorical and numerical columns
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# Preprocessing pipelines
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numerical_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
lr_pred = lr_pipeline.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

# Random Forest pipeline
rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])
rf_pipeline.fit(X_train, y_train)
rf_pred = rf_pipeline.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# Choose best model
if rf_acc > lr_acc:
    best_model = rf_pipeline
    best_model_name = 'Random Forest'
    best_acc = rf_acc
else:
    best_model = lr_pipeline
    best_model_name = 'Logistic Regression'
    best_acc = lr_acc

# Save the best model and accuracy
joblib.dump({'model': best_model, 'accuracy': best_acc, 'model_name': best_model_name}, 'heart_model.joblib')

print(f"Best Model: {best_model_name} (Accuracy: {best_acc:.2%})")
