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

        # 2. Combine features (Order: Time, V1-V28, Amount)
        final_features = np.array([[scaled_values[0]] + pca_features + [scaled_values[1]]])

        # 3. Predict probability
        probability = self.model.predict_proba(final_features)[0][1]

        # 4. Calculate SHAP values for interpretability
        shap_values = self.explainer.shap_values(final_features)

        # For Random Forest, shap_values returns a list [Class 0, Class 1]. We want Class 1 (Fraud)
        fraud_shap_vals = shap_values[1][0]

        # Combine feature names with their SHAP impact values
        feature_impacts = list(zip(self.feature_names, fraud_shap_vals))

        # Sort by absolute impact (which features pushed the prediction the most, up or down)
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

        # Extract the top 3 drivers for this specific prediction
        top_3_reasons = []
        for feature, impact in feature_impacts[:3]:
            direction = "augmenté" if impact > 0 else "diminué"
            top_3_reasons.append(f"{feature} a {direction} le risque")

        return {
            "fraud_probability": round(probability * 100, 2),
            "is_fraud": bool(probability > 0.3),  # Our strict 30% bank threshold
            "top_reasons": top_3_reasons
        }