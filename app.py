from flask import Flask, render_template, request, jsonify
from model import classifier

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify():
    data = request.get_json()
    ticket_text = data.get('text', '').strip()

    if not ticket_text:
        return jsonify({"error": "Please enter a ticket description"}), 400

    if len(ticket_text) < 10:
        return jsonify({"error": "Please provide more detail"}), 400

    result = classifier.predict(ticket_text)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)