from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import numpy as np

# Training data
TRAINING_DATA = [
    # Delivery Issues
    ("My package hasn't arrived yet and it's been 2 weeks", "Delivery Issue"),
    ("The delivery was delayed with no notification", "Delivery Issue"),
    ("Wrong item was delivered to my address", "Delivery Issue"),
    ("My order shows delivered but I never received it", "Delivery Issue"),
    ("Shipping took way longer than estimated", "Delivery Issue"),
    ("My parcel is stuck in transit", "Delivery Issue"),
    ("The courier left my package outside in the rain", "Delivery Issue"),

    # Product Defects
    ("The product stopped working after one day", "Product Defect"),
    ("Item arrived completely broken", "Product Defect"),
    ("The quality is very poor, it fell apart immediately", "Product Defect"),
    ("Screen cracked on its own within a week", "Product Defect"),
    ("Product doesn't match the description at all", "Product Defect"),
    ("The item I received looks nothing like the photo", "Product Defect"),
    ("This product is defective and unsafe to use", "Product Defect"),

    # Billing Problems
    ("I was charged twice for the same order", "Billing Problem"),
    ("My refund hasn't been processed after 2 weeks", "Billing Problem"),
    ("There's an unauthorized charge on my account", "Billing Problem"),
    ("I was charged the wrong amount", "Billing Problem"),
    ("My discount code wasn't applied to my order", "Billing Problem"),
    ("I need an invoice for my recent purchase", "Billing Problem"),
    ("The price I was charged doesn't match the website", "Billing Problem"),

    # Return Requests
    ("I want to return this item, it's not what I expected", "Return Request"),
    ("How do I initiate a return for my order?", "Return Request"),
    ("I'd like to exchange this for a different size", "Return Request"),
    ("The return window hasn't expired, please help me return", "Return Request"),
    ("I need a prepaid return label for my package", "Return Request"),
    ("Can I get store credit instead of a refund?", "Return Request"),
    ("I want to send this back, it doesn't fit", "Return Request"),
]

class TicketClassifier:
    def __init__(self):
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.model = LogisticRegression(max_iter=1000)
        self.le = LabelEncoder()
        self.is_trained = False

    def train(self):
        texts = [d[0] for d in TRAINING_DATA]
        labels = [d[1] for d in TRAINING_DATA]

        # Encode labels
        y = self.le.fit_transform(labels)

        # Generate embeddings
        X = self.embedder.encode(texts)

        # Train model
        self.model.fit(X, y)
        self.is_trained = True
        print("Model trained successfully!")

    def predict(self, text):
        if not self.is_trained:
            self.train()

        # Embed and predict
        vec = self.embedder.encode([text])
        prediction = self.model.predict(vec)[0]
        probabilities = self.model.predict_proba(vec)[0]

        label = self.le.inverse_transform([prediction])[0]
        confidence = round(float(probabilities.max()) * 100, 1)

        # All category scores
        all_scores = {
            self.le.inverse_transform([i])[0]: round(float(p) * 100, 1)
            for i, p in enumerate(probabilities)
        }

        return {
            "label": label,
            "confidence": confidence,
            "all_scores": all_scores
        }

# Initialize and train on startup
classifier = TicketClassifier()
classifier.train()