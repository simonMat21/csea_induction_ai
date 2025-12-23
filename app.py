from flask import Flask, render_template, request, jsonify
from predict import predict_bio

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    bio = data.get("bio", "").strip()
    
    if not bio:
        return jsonify({"error": "Please enter a bio to analyze"}), 400
    
    result = predict_bio(bio)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
