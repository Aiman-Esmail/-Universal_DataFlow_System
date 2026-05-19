import os
from flask import Flask, render_template, request, jsonify
import pandas as pd
from data_processor import process_data # تأكد أن هذا الملف موجود

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# مسار الصفحة الرئيسية
@app.route('/')
def home():
    # هنا نقوم بتمرير القيم الافتراضية للواجهة
    return render_template('index.html', 
                           initial_rows=0, 
                           final_rows=0, 
                           num_columns=0, 
                           duplicates=0)


@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    
    return jsonify({'response': f"You said: {user_message}. Data processing is active!"})


@app.route('/upload', methods=['POST'])
def upload_file():
    
    return jsonify({'status': 'File received'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)