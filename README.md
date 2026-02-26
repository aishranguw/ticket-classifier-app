# Customer Support Ticket Classifier
An AI-powered web application that automatically classifies 
retail customer support tickets into categories in real time.

## Business Problem
Customer support teams receive thousands of tickets daily. 
Manual categorization is slow, inconsistent, and delays resolution. 
This app automates ticket routing so the right team gets the right 
ticket instantly — reducing handling time and improving customer satisfaction.

## Demo
Type a support issue, hit Classify, and instantly see:
- The predicted category
- Confidence score
- Probability breakdown across all categories

## Categories
- 🚚 Delivery Issue
- 🔧 Product Defect
- 💳 Billing Problem
- 📦 Return Request

## How It Works
1. User submits a ticket description via the web interface
2. The text is converted into a semantic embedding using 
   HuggingFace's sentence-transformers (all-MiniLM-L6-v2)
3. A Logistic Regression classifier predicts the category
4. Confidence scores are returned for all categories
5. Low-confidence predictions can be flagged for human review

## Model Performance
- Accuracy: XX% on held-out test set
- Embeddings: Semantic (HuggingFace all-MiniLM-L6-v2)
- Classifier: Logistic Regression with probability scores

## Tech Stack
- Everything here was coded using Claude Code:
- **Backend:** Python, Flask
- **ML:** scikit-learn, sentence-transformers, HuggingFace
- **Frontend:** HTML, CSS, JavaScript

## Why Confidence Scores Matter
The app doesn't just predict a category — it shows how confident 
it is across all categories. In a real enterprise setting, tickets 
below a confidence threshold (e.g. under 70%) would be escalated 
to a human agent rather than auto-routed. This is critical for 
edge cases like "I want my money back for this broken item" which 
touches both Product Defect and Return Request.

## How to Run Locally
1. Clone the repo
```bash
   git clone https://github.com/aishranguw/ticket-classifier-app.git
   cd ticket-classifier-app
```
2. Install dependencies
```bash
   pip3 install flask scikit-learn pandas sentence-transformers
```
3. Run the app
```bash
   python3 app.py
```
4. Open http://127.0.0.1:5000 in your browser

## Future Improvements
- Add more ticket categories (Technical Support, Account Access)
- Integrate with CRM systems like Salesforce or ServiceNow
- Fine-tune on real enterprise ticket data for higher accuracy
- Add multilingual support for global customer bases
- Build an escalation threshold dashboard for support managers
