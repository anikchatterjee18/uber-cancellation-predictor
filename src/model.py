import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
from src.preprocess import preprocess_uber_data # Import your cleaning logic

# 1. Load data
df = pd.read_csv('data/uber_data.csv')

# 2. Preprocess data
df_cleaned = preprocess_uber_data(df)

# 3. Define Features and Target
X = df_cleaned.drop(columns=['target_customer_cancelled'])
y = df_cleaned['target_customer_cancelled']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Handle Imbalanced Data
# Calculate class weights to ensure the model focuses on minority (cancelled) cases 
weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: weights[0], 1: weights[1]}

# 6. Train model
model = XGBClassifier(scale_pos_weight=weights[1]/weights[0])
model.fit(X_train, y_train)

# 7. Save the model
joblib.dump(model, 'model.pkl')
print("Model trained and saved successfully as model.pkl")