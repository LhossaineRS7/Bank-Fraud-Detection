from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

# Initialize SQLAlchemy
db = SQLAlchemy()


class TransactionLog(db.Model):
    """Table to store every prediction made by the API."""
    __tablename__ = 'transaction_logs'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    amount = db.Column(db.Float, nullable=False)
    time_feature = db.Column(db.Float, nullable=False)
    fraud_probability = db.Column(db.Float, nullable=False)
    is_fraud = db.Column(db.Boolean, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "amount": self.amount,
            "time_feature": self.time_feature,
            "fraud_probability": self.fraud_probability,
            "is_fraud": self.is_fraud
        }