from flask import Flask
from app.models.fraud_detector import FraudDetector

# Initialize the detector globally so it's loaded into RAM once
detector = FraudDetector()


def create_app():
    """Application Factory pattern required by the project brief."""
    app = Flask(__name__)

    # Import routes after app is created to avoid circular imports
    from app import routes
    app.register_blueprint(routes.bp)

    return app