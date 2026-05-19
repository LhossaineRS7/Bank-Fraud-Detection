import joblib
import numpy as np
import pandas as pd
import os
import shap


class FraudDetector:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model = joblib.load(os.path.join(base_dir, 'saved_model.pkl'))
        self.scaler = joblib.load(os.path.join(base_dir, 'scaler.pkl'))

        print("Initializing SHAP Explainer (this might take a second)...")
        # Initialize the SHAP TreeExplainer for our Random Forest
        self.explainer = shap.TreeExplainer(self.model)

        # We need the exact feature names in the exact order we trained them
        self.feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        print("Model, Scaler, and SHAP loaded successfully!")

    def predict(self, amount, time, pca_features):
        # 1. Scale Amount and Time
        df_scale = pd.DataFrame([[time, amount]], columns=['Time', 'Amount'])
        scaled_values = self.scaler.transform(df_scale)[0]

        # 2. Combine features into a Pandas DataFrame (This fixes the UserWarning!)
        final_features_list = [scaled_values[0]] + pca_features + [scaled_values[1]]
        final_features_df = pd.DataFrame([final_features_list], columns=self.feature_names)

        # 3. Predict probability
        probability = self.model.predict_proba(final_features_df)[0][1]

        # 4. Calculate SHAP values for interpretability
        shap_values = self.explainer.shap_values(final_features_df, check_additivity=False)

        # Robustly extract the SHAP values for the "Fraud" class depending on SHAP version
        if isinstance(shap_values, list):
            # Older SHAP versions return a list of arrays: [Class 0 array, Class 1 array]
            fraud_shap_vals = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            # Newer SHAP versions return a 3D array: (n_samples, n_features, n_classes)
            # We want the 1st sample [0], all features [:], and the 2nd class (Fraud) [1]
            fraud_shap_vals = shap_values[0, :, 1]
        else:
            # Fallback if it returns a 2D array
            fraud_shap_vals = shap_values[0]

        # Combine feature names with their SHAP impact values
        feature_impacts = list(zip(self.feature_names, fraud_shap_vals))

        # Sort by absolute impact (which features pushed the prediction the most)
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

        # Extract the top 3 drivers
        top_3_reasons = []
        for feature, impact in feature_impacts[:3]:
            # Now 'impact' is guaranteed to be a single number!
            direction = "augmenté" if impact > 0 else "diminué"
            top_3_reasons.append(f"{feature} a {direction} le risque")

        return {
            "fraud_probability": round(probability * 100, 2),
            "is_fraud": bool(probability > 0.3),
            "top_reasons": top_3_reasons
        }