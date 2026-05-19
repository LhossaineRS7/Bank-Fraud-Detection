from flask import Flask
from app.models.fraud_detector import FraudDetector
from app.models.db_models import db

# Initialize the detector globally
detector = FraudDetector()


def create_app():
    """Application Factory pattern."""
    app = Flask(__name__)

    # Configure SQLite Database
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fraud_logs.db'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

    # Initialize database with the app
    db.init_app(app)

    # Create the database file and tables if they don't exist
    with app.app_context():
        db.create_all()

    # Register routes
    from app import routes
    app.register_blueprint(routes.bp)

    return app