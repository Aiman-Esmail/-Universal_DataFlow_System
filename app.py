import os
import io
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from groq import Groq

# Data Engineering & Imbalance Handling
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Visualization (Headless mode for servers)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# File Export Utilities
import xlsxwriter
import openpyxl
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

app = Flask(__name__)
CORS(app)

# Initialize Groq Client Safely
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_API_KEY, http_client=None) if GROQ_API_KEY else None

# Global dictionary to simulate session storage for data matrix
# In production, this can be managed via database or cache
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
    return "OK", 200

@app.route('/', methods=['GET'])
def index():
    return render_template(
        'index.html', 
        initial_rows=DATA_STORE['metrics']['initial_rows'], 
        final_rows=DATA_STORE['metrics']['final_rows'], 
        num_columns=DATA_STORE['metrics']['num_columns'], 
        duplicates=DATA_STORE['metrics']['duplicates']
    )

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part found'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400

        initial_rows = len(df)
        initial_cols = len(df.columns)
        
        # 1. Automatic Duplicate Handling
        df_cleaned = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df_cleaned)
        
        # 2. Automatic Outlier Handling using IQR Method for numeric columns
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = df_cleaned[col].quantile(0.25)
            Q3 = df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            # Clip outliers to sustain data integrity without extreme row loss
            df_cleaned[col] = np.clip(df_cleaned[col], lower_bound, upper_bound)

        # Update System State Store
        DATA_STORE['df'] = df_cleaned
        DATA_STORE['metrics'] = {
            'initial_rows': initial_rows,
            'final_rows': len(df_cleaned),
            'num_columns': initial_cols,
            'duplicates': duplicates_removed
        }

        return jsonify({
            'success': True,
            'metrics': DATA_STORE['metrics']
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/balance', methods=['POST'])
def balance_data():
    if DATA_STORE['df'] is None:
        return jsonify({'error': 'No data available to balance'}), 400

    data = request.json or {}
    target_column = data.get('target_column')
    strategy = data.get('strategy', 'smote') # Options: smote, undersample

    df = DATA_STORE['df']
    if target_column not in df.columns:
        return jsonify({'error': f'Target column {target_column} not found'}), 400

    try:
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Convert categorical data to numeric encodings safely for resampling
        X_encoded = pd.get_dummies(X, drop_first=True)
        
        if strategy == 'smote':
            sampler = SMOTE(random_state=42)
        else:
            sampler = RandomUnderSampler(random_state=42)

        X_res, y_res = sampler.fit_resample(X_encoded, y)
        
        # Reconstruct balanced dataframe framework
        df_balanced = pd.DataFrame(X_res, columns=X_encoded.columns)
        df_balanced[target_column] = y_res

        DATA_STORE['df'] = df_balanced
        DATA_STORE['metrics']['final_rows'] = len(df_balanced)

        return jsonify({
            'success': True,
            'final_rows': len(df_balanced),
            'message': f'Data balance completed using {strategy}'
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat_scope():
    if not client:
        return jsonify({'error': 'AI Chat service client is not configured'}), 500

    data = request.json or {}
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({'error': 'Empty prompt message'}), 400

    # Dynamic System Data Context Injection
    df_context = ""
    if DATA_STORE['df'] is not None:
        df_context = f"Current active dataset contains {DATA_STORE['metrics']['final_rows']} rows and {DATA_STORE['metrics']['num_columns']} columns. Columns list: {list(DATA_STORE['df'].columns)}."
    else:
        df_context = "No active dataset uploaded yet."

    system_prompt = (
        "You are an expert Data Analysis Assistant built inside the Universal DataFlow System. "
        "Strict Constraint: You must ONLY answer questions, provide guidelines, or write code snippets "
        f"directly related to data engineering, data cleaning, outliers, imbalances, and data analysis scope. "
        f"Do not respond to general topics outside this context. Current Context: {df_context}"
    )

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            model="llama3-8b-8192",
            temperature=0.3
        )
        
        bot_response = chat_completion.choices[0].message.content
        return jsonify({'response': bot_response}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/export/pdf', methods=['GET'])
def export_pdf_report():
    try:
        buffer = io.BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        
        p.setFont("Helvetica-Bold", 20)
        p.drawString(100, 750, "Universal DataFlow System - Analysis Report")
        
        p.setFont("Helvetica", 12)
        p.drawString(100, 700, f"Initial Data Rows Processed: {DATA_STORE['metrics']['initial_rows']}")
        p.drawString(100, 680, f"Final Operational Rows: {DATA_STORE['metrics']['final_rows']}")
        p.drawString(100, 660, f"Total Features/Columns Detected: {DATA_STORE['metrics']['num_columns']}")
        p.drawString(100, 640, f"Duplicate Records Scrubbed: {DATA_STORE['metrics']['duplicates']}")
        
        p.showPage()
        p.save()
        
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name='dataflow_report.pdf', mime_type='application/pdf')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)
