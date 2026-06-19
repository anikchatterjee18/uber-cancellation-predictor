import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def preprocess_uber_data(df):
    """
    Cleans raw Uber booking data and performs feature engineering.
    """
    # 1. Date and Time processing [cite: 12]
    df['booking_time'] = pd.to_datetime(df['booking_time'])
    df['hour'] = df['booking_time'].dt.hour
    df['day_of_week'] = df['booking_time'].dt.dayofweek
    
    # 2. Missing value treatment 
    df['CTAT'] = df['CTAT'].fillna(df['CTAT'].median())
    df['VTAT'] = df['VTAT'].fillna(df['VTAT'].median())
    
    # 3. Handle categorical variables (Location grouping) 
    # Keeping only top 10 locations to reduce cardinality
    top_locations = df['pickup_location'].value_counts().nlargest(10).index
    df['pickup_location'] = df['pickup_location'].apply(lambda x: x if x in top_locations else 'Other')
    
    # 4. Encoding 
    # One-hot encoding vehicle type
    df = pd.get_dummies(df, columns=['vehicle_type'], drop_first=True)
    
    # 5. Drop identifiers [cite: 17]
    cols_to_drop = ['booking_id', 'customer_id', 'booking_time']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    return df