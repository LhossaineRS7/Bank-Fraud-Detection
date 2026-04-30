import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


def load_and_preprocess_data(filepath='data/creditcard.csv'):
    """
    Loads raw data, splits it, applies scaling, and uses SMOTE for imbalance.
    """
    print("1. Loading raw dataset...")
    df = pd.read_csv(filepath)

    # Separate features (X) and target (y)
    # The 'Class' column is what we want to predict, 'Amount' and 'Time' need scaling.
    # V1-V28 are already PCA transformed and scaled.
    X = df.drop('Class', axis=1)
    y = df['Class']

    print("2. Splitting into Train and Test sets (80/20 Stratified)...")
    # Stratified split ensures the 0.17% fraud ratio is maintained in both train and test sets initially
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print("3. Applying StandardScaler to 'Amount' and 'Time'...")
    scaler = StandardScaler()

    # We only fit the scaler on the training data to prevent data leakage
    X_train[['Time', 'Amount']] = scaler.fit_transform(X_train[['Time', 'Amount']])
    # We use the trained scaler to transform the test data
    X_test[['Time', 'Amount']] = scaler.transform(X_test[['Time', 'Amount']])

    # Save the scaler for later use in the Flask app
    os.makedirs('app/models', exist_ok=True)
    joblib.dump(scaler, 'app/models/scaler.pkl')

    print(f"Before SMOTE: Normal = {sum(y_train == 0)}, Fraud = {sum(y_train == 1)}")

    print("4. Applying SMOTE (Synthetic Minority Over-sampling Technique) to Training Data ONLY...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"After SMOTE: Normal = {sum(y_train_resampled == 0)}, Fraud = {sum(y_train_resampled == 1)}")

    return X_train_resampled, X_test, y_train_resampled, y_test


if __name__ == "__main__":
    # Execute the pipeline
    X_train_res, X_test, y_train_res, y_test = load_and_preprocess_data('../data/creditcard.csv')
    print("\nPreprocessing complete. Data is ready for model training.")