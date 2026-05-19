import os
import io
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from groq import Groq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import xlsxwriter
import openpyxl
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Remove proxy environment variables that cause conflicts on cloud servers
if "HTTP_PROXY" in os.environ:
    del os.environ["HTTP_PROXY"]
if "HTTPS_PROXY" in os.environ:
    del os.environ["HTTPS_PROXY"]

app = Flask(__name__)
CORS(app)

# Initialize Groq client
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

DATA_STORE = {
    'df': None,
    'metrics': {
        'initial_rows': 0,
        'final_rows': 0,
        'num_columns': 0,
        'duplicates': 0
    }
}

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

# Add your existing routes and logic here...
# Ensure that all your functions remain below this line.

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)