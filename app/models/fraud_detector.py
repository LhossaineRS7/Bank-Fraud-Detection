import joblib
import numpy as np
import pandas as pd
import os


class FraudDetector:
    def __init__(self):
        """Loads the model and scaler when the Flask app starts."""
        # Get absolute paths to avoid routing errors in Flask
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'saved_model.pkl')
        scaler_path = os.path.join(base_dir, 'scaler.pkl')

        print("Loading ML artifacts into memory...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        print("Model and Scaler loaded successfully!")

    def predict(self, amount, time, pca_features):
        """
        Takes raw inputs, scales Amount/Time, and returns fraud probability.
        pca_features should be a list of 28 floats (V1-V28).
        """
        # 1. Prepare the dataframe for the scaler (needs specific column names)
        df_scale = pd.DataFrame([[time, amount]], columns=['Time', 'Amount'])
        scaled_values = self.scaler.transform(df_scale)[0]

        # 2. Combine scaled Time, V1-V28, and scaled Amount
        # Order must match training: Time, V1...V28, Amount (Wait, let's check our training order)
        # Actually, in our preprocess.py, the columns were exactly as they appeared in the CSV:
        # Time, V1, V2 ... V28, Amount.

        final_features = np.array([[scaled_values[0]] + pca_features + [scaled_values[1]]])

        # 3. Predict probability of fraud (Class 1)
        probability = self.model.predict_proba(final_features)[0][1]

        return {
            "fraud_probability": round(probability * 100, 2),
            "is_fraud": bool(probability > 0.5)
        }