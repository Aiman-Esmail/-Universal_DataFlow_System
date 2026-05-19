import os
import requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Route to fix the 404 error and confirm the app is alive
@app.route('/')
def home():
    return "Universal DataFlow System is Live and Running!"

# Route to handle AI queries using direct requests
@app.route('/ask', methods=['POST'])
def ask_groq():
    api_key = os.environ.get("GROQ_API_KEY")
    user_prompt = request.json.get("prompt")
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama3-8b-8192",
        "messages": [{"role": "user", "content": user_prompt}]
    }
    
    # Direct request to bypass any proxy issues
    response = requests.post(url, json=payload, headers=headers)
    return jsonify(response.json())

# Health check route
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)