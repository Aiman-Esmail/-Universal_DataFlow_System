import gc
import pandas as pd
import time
import numpy as np
import io
import os
import re
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, send_file, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from groq import Groq
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import resample
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib import colors
from reportlab.lib.units import inch

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
# llama-3.1-8b-instant was shut down by Groq on 16.08.2026; openai/gpt-oss-20b is the official replacement.
# Can be changed on Render via the GROQ_MODEL environment variable without touching the code.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

df_original = None
df_cleaned = None
df_ml_ready = None
latest_ai_report = ""
latest_viz_report = ""
processing_summary = {}
quality_scores = {}

plt.rcParams['figure.max_open_warning'] = 0


@app.route('/health')
def health():
    return "OK", 200


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(e):
    return render_template('index.html', message="Error: File too large. Maximum size is 100MB.")


def clean_text(text):
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'`+', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def highlight_keywords(text):
    keywords = [
        'Undersampling', 'Oversampling', 'Missing', 'Duplicate', 'Duplicates',
        'Correlation', 'Imbalance', 'Cleaned', 'Removed', 'Applied', 'Fixed',
        'Detected', 'Variance', 'Encoding', 'Scaling', 'Median', 'Mode',
        'Overview', 'Assessment', 'Findings', 'Quality', 'Pipeline'
    ]
    for kw in keywords:
        text = re.sub(
            rf'\b({kw})\b',
            r'<span class="rpt-keyword">\1</span>',
            text,
            flags=re.IGNORECASE
        )
    return text


def format_report(text):
    lines = text.split('\n')
    result = []
    for line in lines:
        line = line.strip()
        if not line:
            result.append('<br>')
            continue
        if re.match(r'^\d+\.\s+[A-Z]', line):
            result.append('<div class="rpt-heading">' + line + '</div>')
        elif line.startswith('-'):
            line = line[1:].strip()
            line = re.sub(r'\b(\d[\d,\.]*)\b', r'<span class="rpt-number">\1</span>', line)
            line = highlight_keywords(line)
            result.append('<div class="rpt-bullet">— ' + line + '</div>')
        else:
            line = re.sub(r'\b(\d[\d,\.]*)\b', r'<span class="rpt-number">\1</span>', line)
            line = highlight_keywords(line)
            result.append('<p class="rpt-text">' + line + '</p>')
    return '\n'.join(result)


def compact_stats(df, max_cols=30):
    """Short statistics for the AI prompts: fewer tokens -> no timeouts on the free API tier."""
    cols = list(df.columns)[:max_cols]
    num = df[cols].select_dtypes(include='number')
    parts = []
    if not num.empty:
        parts.append(num.describe().T[['mean', 'std', 'min', 'max']].round(2).to_string())
    for col in df[cols].select_dtypes(exclude='number').columns[:10]:
        parts.append(str(col) + ' top values: ' + str(df[col].value_counts().head(3).to_dict()))
    return '\n'.join(parts)


def calculate_quality_scores(df_orig, df_clean, summary):
    scores = {}

    # 1. Duplicate Score
    total_rows = summary['initial_rows']
    dup_count = summary['duplicates']
    if total_rows > 0:
        dup_pct = round((dup_count / total_rows) * 100, 1)
        scores['duplicate_removed_pct'] = dup_pct
        scores['duplicate_score'] = min(100, round(100 - dup_pct + (dup_pct * 0.5), 1))
    else:
        scores['duplicate_removed_pct'] = 0
        scores['duplicate_score'] = 100

    # 2. Missing Values Score
    nulls = summary['nulls_before']
    total_nulls = sum(nulls.values())
    total_cells = summary['initial_rows'] * summary['initial_cols']
    if total_cells > 0:
        missing_pct = round((total_nulls / total_cells) * 100, 1)
        scores['missing_pct'] = missing_pct
        scores['missing_score'] = 100 if missing_pct == 0 else min(100, round(100 - missing_pct, 1))
    else:
        scores['missing_pct'] = 0
        scores['missing_score'] = 100

    # 3. Imbalance Score
    imbalance_fixed = summary.get('imbalance_fixed', [])
    scores['imbalance_score'] = 100
    scores['imbalance_fixed_count'] = len(imbalance_fixed)
    if imbalance_fixed:
        scores['imbalance_label'] = imbalance_fixed[0]
    elif summary.get('target_col'):
        scores['imbalance_label'] = 'Target ' + str(summary['target_col']) + ': no balancing applied'
    else:
        scores['imbalance_label'] = 'No target column selected, distributions unchanged'

    # 4. Correlation Score
    high_corr = summary.get('high_corr_pairs', [])
    num_cols = summary['initial_cols']
    if num_cols > 0:
        corr_pct = round((len(high_corr) / max(num_cols, 1)) * 100, 1)
        scores['correlation_pairs'] = len(high_corr)
        scores['correlation_score'] = max(0, round(100 - corr_pct * 2, 1))
        scores['correlation_label'] = str(len(high_corr)) + ' pair(s) detected'
    else:
        scores['correlation_score'] = 100
        scores['correlation_pairs'] = 0
        scores['correlation_label'] = 'No correlation issues'

    # 5. Data Volume
    initial = summary['initial_rows']
    final = summary['final_rows']
    if initial > 0:
        reduction = round(abs(initial - final) / initial * 100, 1)
        scores['data_reduction_pct'] = reduction
        scores['data_volume_pct'] = round(min(final, initial) / initial * 100, 1)
        parts = [str(final) + ' rows (from ' + str(initial) + ')',
                 str(summary.get('duplicates', 0)) + ' duplicates removed']
        if summary.get('balance_rows_removed'):
            parts.append(str(summary['balance_rows_removed']) + ' removed by ' + str(summary['balance_method']))
        if summary.get('balance_rows_added'):
            parts.append(str(summary['balance_rows_added']) + ' duplicated by ' + str(summary['balance_method']))
        scores['data_reduction_label'] = ', '.join(parts)
    else:
        scores['data_reduction_pct'] = 0
        scores['data_volume_pct'] = 100
        scores['data_reduction_label'] = 'No change'

    # 6. Overall Score
    weights = {
        'missing':     (scores['missing_score'],     0.3),
        'duplicate':   (scores['duplicate_score'],   0.2),
        'imbalance':   (scores['imbalance_score'],   0.25),
        'correlation': (scores['correlation_score'], 0.25),
    }
    overall = sum(score * weight for score, weight in weights.values())
    scores['overall_score'] = round(overall, 1)

    if overall >= 90:
        scores['grade'] = 'A+'
        scores['grade_color'] = '#38a169'
        scores['grade_label'] = 'Excellent'
    elif overall >= 80:
        scores['grade'] = 'A'
        scores['grade_color'] = '#38a169'
        scores['grade_label'] = 'Very Good'
    elif overall >= 70:
        scores['grade'] = 'B'
        scores['grade_color'] = '#d69e2e'
        scores['grade_label'] = 'Good'
    elif overall >= 60:
        scores['grade'] = 'C'
        scores['grade_color'] = '#e53e3e'
        scores['grade_label'] = 'Fair'
    else:
        scores['grade'] = 'D'
        scores['grade_color'] = '#e53e3e'
        scores['grade_label'] = 'Needs Work'

    return scores


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=72, bbox_inches='tight')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close('all')
    return "data:image/png;base64," + encoded


def generate_charts(df):
    charts = []

    try:
        numeric_cols = df.select_dtypes(include='number').columns[:2]
        if len(numeric_cols) > 0:
            sample = df[numeric_cols].sample(min(5000, len(df)), random_state=42)
            fig, axes = plt.subplots(1, len(numeric_cols), figsize=(8, 3))
            if len(numeric_cols) == 1:
                axes = [axes]
            for ax, col in zip(axes, numeric_cols):
                sample[col].dropna().hist(ax=ax, bins=15, color='steelblue', edgecolor='white')
                ax.set_title(str(col))
            plt.tight_layout()
            charts.append(('Numeric Distributions', fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_df = df.select_dtypes(include='number')
        if numeric_df.shape[1] >= 2:
            sample = numeric_df.sample(min(5000, len(numeric_df)), random_state=42)
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.heatmap(sample.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.5)
            ax.set_title('Correlation Heatmap')
            plt.tight_layout()
            charts.append(('Correlation Heatmap', fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_cols = df.select_dtypes(include='number').columns[:3]
        if len(numeric_cols) > 0:
            sample = df[numeric_cols].sample(min(5000, len(df)), random_state=42)
            fig, ax = plt.subplots(figsize=(7, 4))
            sample.boxplot(ax=ax)
            ax.set_title('Boxplot - Outlier Detection')
            plt.tight_layout()
            charts.append(('Boxplot', fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        cat_cols = df.select_dtypes(include='object').columns[:1]
        for col in cat_cols:
            fig, ax = plt.subplots(figsize=(7, 3))
            df[col].value_counts().head(5).plot(kind='bar', ax=ax, color='mediumseagreen', edgecolor='white')
            ax.set_title('Class Distribution: ' + str(col))
            plt.tight_layout()
            charts.append(('Class Distribution: ' + str(col), fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        if processing_summary.get('nulls_before'):
            nulls = pd.Series(processing_summary['nulls_before'])
            nulls = nulls[nulls > 0]
            if not nulls.empty:
                fig, ax = plt.subplots(figsize=(8, 3))
                nulls.plot(kind='bar', ax=ax, color='tomato', edgecolor='white')
                ax.set_title('Missing Values Before Cleaning')
                plt.tight_layout()
                charts.append(('Missing Values', fig_to_base64(fig)))
                plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_df = df.select_dtypes(include='number')
        if not numeric_df.empty:
            outlier_counts = {}
            for col in numeric_df.columns[:10]:
                Q1 = numeric_df[col].quantile(0.25)
                Q3 = numeric_df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((numeric_df[col] < (Q1 - 1.5 * IQR)) | (numeric_df[col] > (Q3 + 1.5 * IQR))).sum()
                if outliers > 0:
                    outlier_counts[col] = outliers
            if outlier_counts:
                fig, ax = plt.subplots(figsize=(8, 3))
                pd.Series(outlier_counts).sort_values(ascending=False).plot(kind='bar', ax=ax, color='darkorange', edgecolor='white')
                ax.set_title('Outliers Count per Column')
                ax.set_ylabel('Number of Outliers')
                plt.tight_layout()
                charts.append(('Outliers Count per Column', fig_to_base64(fig)))
                plt.close('all')
    except Exception:
        plt.close('all')

    try:
        dtype_counts = {
            'Numeric': len(df.select_dtypes(include='number').columns),
            'Categorical': len(df.select_dtypes(include='object').columns),
            'Boolean': len(df.select_dtypes(include='bool').columns),
        }
        dtype_counts = {k: v for k, v in dtype_counts.items() if v > 0}
        if dtype_counts:
            fig, ax = plt.subplots(figsize=(5, 4))
            colors_list = ['#667eea', '#38a169', '#e53e3e']
            wedges, texts, autotexts = ax.pie(
                dtype_counts.values(),
                labels=dtype_counts.keys(),
                autopct='%1.1f%%',
                colors=colors_list[:len(dtype_counts)],
                startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 2}
            )
            for text in autotexts:
                text.set_fontsize(11)
                text.set_fontweight('bold')
            ax.set_title('Data Types Distribution')
            plt.tight_layout()
            charts.append(('Data Types Distribution', fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_cols = df.select_dtypes(include='number').columns[:2]
        if len(numeric_cols) >= 2:
            sample = df[list(numeric_cols)].sample(min(1000, len(df)), random_state=42)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(sample[numeric_cols[0]], sample[numeric_cols[1]], alpha=0.4, color='#667eea', edgecolors='none', s=15)
            ax.set_xlabel(numeric_cols[0])
            ax.set_ylabel(numeric_cols[1])
            ax.set_title('Scatter: ' + str(numeric_cols[0]) + ' vs ' + str(numeric_cols[1]))
            plt.tight_layout()
            charts.append(('Scatter Plot: ' + str(numeric_cols[0]) + ' vs ' + str(numeric_cols[1]), fig_to_base64(fig)))
            plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_df = df.select_dtypes(include='number')
        if not numeric_df.empty:
            skewness = numeric_df.skew().abs().sort_values(ascending=False).head(10)
            if not skewness.empty:
                colors_skew = ['#e53e3e' if v > 1 else '#d69e2e' if v > 0.5 else '#38a169' for v in skewness.values]
                fig, ax = plt.subplots(figsize=(8, 3))
                skewness.plot(kind='bar', ax=ax, color=colors_skew, edgecolor='white')
                ax.set_title('Skewness per Column')
                ax.set_ylabel('Absolute Skewness')
                ax.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='High (>1)')
                ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Moderate (>0.5)')
                ax.legend(fontsize=8)
                plt.tight_layout()
                charts.append(('Skewness per Column', fig_to_base64(fig)))
                plt.close('all')
    except Exception:
        plt.close('all')

    try:
        numeric_df = df.select_dtypes(include='number')
        if not numeric_df.empty:
            variance = numeric_df.var().sort_values(ascending=False).head(10)
            if not variance.empty:
                norm_variance = (variance / variance.sum() * 100).round(2)
                fig, ax = plt.subplots(figsize=(8, 3))
                norm_variance.plot(kind='barh', ax=ax, color='#667eea', edgecolor='white')
                ax.set_title('Feature Importance (Variance-Based)')
                ax.set_xlabel('Relative Variance (%)')
                for i, v in enumerate(norm_variance.values):
                    ax.text(v + 0.3, i, str(round(v, 1)) + '%', va='center', fontsize=8, color='#1a1a2e')
                plt.tight_layout()
                charts.append(('Feature Importance (Variance-Based)', fig_to_base64(fig)))
                plt.close('all')
    except Exception:
        plt.close('all')

    return charts


def process_dataframe(df, target_col=None, balance=False):
    global processing_summary
    log = []
    summary = {}

    summary['initial_rows'] = len(df)
    summary['initial_cols'] = len(df.columns)
    summary['nulls_before'] = df.isnull().sum().to_dict()
    summary['duplicates'] = int(df.duplicated().sum())

    empty_cols = df.columns[df.isnull().all()].tolist()
    if empty_cols:
        df = df.drop(columns=empty_cols)
        log.append('Removed ' + str(len(empty_cols)) + ' completely empty columns: ' + str(empty_cols))

    if summary['duplicates'] > 0:
        df = df.drop_duplicates()
        log.append('Removed ' + str(summary['duplicates']) + ' duplicate rows')

    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
        log.append('Removed ' + str(len(constant_cols)) + ' constant columns: ' + str(constant_cols))

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
                log.append('Column ' + str(col) + ': converted from text to numeric')
            except Exception:
                pass

    for col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            if df[col].dtype == 'object':
                mode_val = df[col].mode()
                fill_val = mode_val[0] if not mode_val.empty else 'Unknown'
                df[col] = df[col].fillna(fill_val)
                log.append('Column ' + str(col) + ': filled ' + str(null_count) + ' missing values with mode')
            elif pd.api.types.is_numeric_dtype(df[col]):
                med_val = df[col].median()
                df[col] = df[col].fillna(med_val)
                log.append('Column ' + str(col) + ': filled ' + str(null_count) + ' missing values with median ' + str(round(med_val, 2)))

    high_corr_pairs = []
    try:
        numeric_df = df.select_dtypes(include='number')
        if numeric_df.shape[1] >= 2:
            sample_df = numeric_df.sample(min(5000, len(numeric_df)), random_state=42)
            corr_matrix = sample_df.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            high_corr = [
                (col, row, round(upper.loc[row, col], 2))
                for col in upper.columns
                for row in upper.index
                if upper.loc[row, col] > 0.95
            ]
            if high_corr:
                high_corr_pairs = high_corr
                log.append('Detected ' + str(len(high_corr)) + ' highly correlated column pairs (above 0.95)')
    except Exception:
        pass

    try:
        numeric_df = df.select_dtypes(include='number')
        low_var_cols = [col for col in numeric_df.columns if numeric_df[col].std() < 0.01]
        if low_var_cols:
            log.append('Detected ' + str(len(low_var_cols)) + ' low variance columns: ' + str(low_var_cols))
    except Exception:
        pass

    # ── Class balancing: ONLY on the target column chosen by the user ──
    # Balancing feature columns (e.g. Stroke, Veggies) would distort the real
    # distribution of the data, so it is never done automatically.
    imbalance_fixed = []
    summary['target_col'] = target_col or None
    summary['balance_method'] = None
    summary['balance_rows_removed'] = 0
    summary['balance_rows_added'] = 0
    summary['rows_before_balancing'] = len(df)

    if not target_col:
        log.append('No target column selected: class balancing skipped, original distributions kept')
    elif target_col not in df.columns:
        log.append('Target column "' + str(target_col) + '" not found: class balancing skipped')
    elif not balance:
        counts = df[target_col].value_counts()
        if len(counts) >= 2:
            ratio = counts.min() / counts.max()
            log.append('Target column ' + str(target_col) + ': class ratio ' + str(round(ratio, 2))
                       + ' (balancing not requested)')
    else:
        counts = df[target_col].value_counts()
        if len(counts) != 2:
            log.append('Target column ' + str(target_col) + ' has ' + str(len(counts))
                       + ' classes: automatic balancing supports binary targets only, skipped')
        else:
            ratio = counts.min() / counts.max()
            if ratio >= 0.5:
                log.append('Target column ' + str(target_col) + ': ratio ' + str(round(ratio, 2))
                           + ', already balanced enough')
            else:
                majority = df[df[target_col] == counts.idxmax()]
                minority = df[df[target_col] == counts.idxmin()]
                before = len(df)
                if before > 50000:
                    # large dataset: reduce the majority class to 2x the minority class
                    majority = resample(majority, replace=False,
                                        n_samples=min(len(minority) * 2, len(majority)), random_state=42)
                    method = 'Undersampling'
                else:
                    # small dataset: duplicate minority rows up to the majority size
                    minority = resample(minority, replace=True, n_samples=len(majority), random_state=42)
                    method = 'Oversampling'
                df = pd.concat([majority, minority]).sample(frac=1, random_state=42).reset_index(drop=True)
                removed = max(0, before - len(df))
                added = max(0, len(df) - before)
                summary['balance_method'] = method
                summary['balance_rows_removed'] = removed
                summary['balance_rows_added'] = added
                change = ('removed ' + str(removed) + ' rows') if removed else ('added ' + str(added) + ' duplicated rows')
                imbalance_fixed.append('Column ' + str(target_col) + ': ' + method + ', ' + change)
                log.append('Target column ' + str(target_col) + ': ratio ' + str(round(ratio, 2)) + ', applied '
                           + method + ' (' + change + '). Note: for model training, balance only the training split.')

    summary['final_rows'] = len(df)
    summary['final_cols'] = len(df.columns)
    summary['high_corr_pairs'] = high_corr_pairs
    summary['imbalance_fixed'] = imbalance_fixed
    summary['log'] = log
    processing_summary = summary

    return df, summary, log


def shrink_dtypes(df):
    # downcast numbers to the smallest type that holds them: cuts memory by 50-85%
    for col in df.select_dtypes(include='float').columns:
        df[col] = pd.to_numeric(df[col], downcast='float')
    for col in df.select_dtypes(include='integer').columns:
        df[col] = pd.to_numeric(df[col], downcast='integer')
    return df


def create_ml_ready(df):
    df_ml = df.copy()
    for col in df_ml.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
    numeric_cols = df_ml.select_dtypes(include='number').columns
    if len(numeric_cols) > 0:
        scaler = StandardScaler()
        if len(df_ml) > 50000:
            sample = df_ml[numeric_cols].sample(10000, random_state=42)
            scaler.fit(sample)
        else:
            scaler.fit(df_ml[numeric_cols])
        df_ml[numeric_cols] = scaler.transform(df_ml[numeric_cols])
    return df_ml


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process_data():
    global df_original, df_cleaned, df_ml_ready
    global latest_ai_report, latest_viz_report, processing_summary, quality_scores

    if 'file' not in request.files:
        return render_template('index.html', message="No file uploaded")

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', message="No file selected")

    try:
        start_time = time.time()
        # free the previous upload before loading a new one (Render free tier has 512 MB RAM)
        df_original = df_cleaned = df_ml_ready = None
        gc.collect()
        # read in chunks and shrink each one: parsing a large CSV at once can exceed 512 MB
        df_original = pd.concat([shrink_dtypes(chunk) for chunk in pd.read_csv(file, chunksize=50000)],
                                ignore_index=True)
        target_col = request.form.get('target_col', '').strip()
        balance = request.form.get('balance') == 'on'
        df_cleaned, summary, log = process_dataframe(df_original.copy(), target_col, balance)
        df_ml_ready = create_ml_ready(df_cleaned)
        quality_scores = calculate_quality_scores(df_original, df_cleaned, summary)

        real_stats = compact_stats(df_cleaned)

        preprocessing_prompt = (
            "Write a professional data preprocessing report.\n"
            "Use plain sentences only. No bullet symbols, no asterisks, no hashtags, no markdown.\n"
            "Use simple numbered sections: 1. Overview  2. Steps Applied  3. Quality Assessment  4. Key Findings\n\n"
            "Use ONLY this real data, do not invent numbers:\n"
            "Initial rows: " + str(summary['initial_rows']) + "\n"
            "Initial columns: " + str(summary['initial_cols']) + "\n"
            "Final rows: " + str(summary['final_rows']) + "\n"
            "Final columns: " + str(summary['final_cols']) + "\n"
            "Duplicates removed: " + str(summary['duplicates']) + "\n"
            "Missing values before cleaning: " + str(summary['nulls_before']) + "\n"
            "High correlation pairs detected: " + str(summary['high_corr_pairs']) + "\n"
            "Imbalance fixed: " + str(summary['imbalance_fixed']) + "\n"
            "All steps applied: " + str(log) + "\n"
            "Data Quality Score: " + str(quality_scores['overall_score']) + "%\n"
            "Statistics after cleaning:\n" + real_stats
        )

        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a professional Data Analyst. Write clean reports in plain English. Never use asterisks, hashtags, bullet symbols, or any markdown. Use numbered sections and plain paragraphs only."},
                    {"role": "user", "content": preprocessing_prompt}
                ],
                model=GROQ_MODEL,
                timeout=45,
            )
            latest_ai_report = format_report(clean_text(response.choices[0].message.content))
        except Exception as ai_err:
            print("AI report error:", repr(ai_err), flush=True)
            latest_ai_report = format_report("Data was processed successfully. AI report generation timed out.")

        viz_prompt = (
            "Write a professional data visualization report explaining what the charts show.\n"
            "Use plain sentences only. No bullet symbols, no asterisks, no hashtags, no markdown.\n"
            "Use simple numbered sections.\n"
            "Dataset columns: " + str(list(df_cleaned.columns)) + "\n"
            "Statistics: " + real_stats + "\n"
            "Explain clearly:\n"
            "1. What the distribution charts show\n"
            "2. What the correlation heatmap reveals\n"
            "3. What the boxplot indicates about outliers\n"
            "4. What the class distribution shows\n"
            "5. What the outliers count chart reveals\n"
            "6. What the data types distribution shows\n"
            "7. What the scatter plot indicates\n"
            "8. What the skewness chart reveals\n"
            "9. What the feature importance chart shows\n"
        )

        try:
            viz_response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a Data Visualization Expert. Write clean reports in plain English. Never use asterisks, hashtags, bullet symbols, or markdown. Use numbered sections and plain paragraphs only."},
                    {"role": "user", "content": viz_prompt}
                ],
                model=GROQ_MODEL,
                timeout=45,
            )
            latest_viz_report = format_report(clean_text(viz_response.choices[0].message.content))
        except Exception as viz_err:
            print("Visualization report error:", repr(viz_err), flush=True)
            latest_viz_report = format_report("Visualization report generation timed out. Charts are available below.")

        charts = generate_charts(df_cleaned)
        preview_table = df_cleaned.head(10).to_html(classes='table table-hover table-bordered', index=True)

        return render_template(
            'index.html',
            message="Data Processed Successfully!",
            ai_response=latest_ai_report,
            viz_response=latest_viz_report,
            tables=[preview_table],
            charts=charts,
            initial_rows=summary['initial_rows'],
            final_rows=summary['final_rows'],
            duplicates=summary['duplicates'],
            columns=list(df_cleaned.columns),
            preprocessing_log=log,
            quality_scores=quality_scores,
            balance_status=(summary.get('balance_method') or 'Off'),
            processing_time=round(time.time() - start_time, 2),
        )

    except Exception as e:
        return render_template('index.html', message="Error: " + str(e))


@app.route('/chat', methods=['POST'])
def chat():
    global df_cleaned, processing_summary

    if df_cleaned is None:
        return jsonify({"reply": "Please upload a CSV file first before asking questions."})

    user_message = request.json.get('message', '')
    if not user_message:
        return jsonify({"reply": "Please enter a question."})

    try:
        real_stats = compact_stats(df_cleaned)
        sample_data = df_cleaned.head(5).to_string()

        system_prompt = (
            "You are a strict Data Analysis Assistant.\n"
            "Your ONLY job is to answer questions about the uploaded dataset.\n"
            "Dataset: " + str(df_cleaned.shape[0]) + " rows, " + str(df_cleaned.shape[1]) + " columns\n"
            "Columns: " + str(list(df_cleaned.columns)) + "\n"
            "Real Statistics:\n" + real_stats + "\n"
            "Sample Data:\n" + sample_data + "\n"
            "Processing Steps Applied:\n" + str(processing_summary.get('log', [])) + "\n"
            "Imbalance Fixed:\n" + str(processing_summary.get('imbalance_fixed', [])) + "\n"
            "High Correlation Detected:\n" + str(processing_summary.get('high_corr_pairs', [])) + "\n"
            "Quality Scores:\n" + str(quality_scores) + "\n"
            "STRICT RULES:\n"
            "1. Answer in the SAME language the user uses\n"
            "2. ONLY answer questions about this dataset\n"
            "3. If user asks anything off-topic respond in their language: I am a Data Analysis Assistant. I can only answer questions about your uploaded dataset.\n"
            "4. Never invent values\n"
            "5. Be concise and professional\n"
            "6. Never use asterisks or markdown symbols in responses"
        )

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            model=GROQ_MODEL,
            timeout=30,
        )
        reply = clean_text(response.choices[0].message.content)
        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"reply": "Error: " + str(e)})


@app.route('/download_csv', methods=['GET'])
def download_csv():
    global df_cleaned
    if df_cleaned is None:
        return render_template('index.html', message="No data available")
    output = io.StringIO()
    df_cleaned.to_csv(output, index=False)
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()), mimetype='text/csv', as_attachment=True, download_name='Cleaned_Data.csv')


@app.route('/download_ml', methods=['GET'])
def download_ml():
    global df_ml_ready
    if df_ml_ready is None:
        return render_template('index.html', message="No data available")
    output = io.StringIO()
    df_ml_ready.to_csv(output, index=False)
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()), mimetype='text/csv', as_attachment=True, download_name='ML_Ready_Data.csv')


@app.route('/download_excel', methods=['GET'])
def download_excel():
    global df_cleaned
    if df_cleaned is None:
        return render_template('index.html', message="No data available")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df_cleaned.to_excel(writer, index=False, sheet_name='Cleaned_Data')
    output.seek(0)
    return send_file(output, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', as_attachment=True, download_name='Cleaned_Data.xlsx')


@app.route('/download_pdf', methods=['GET'])
def download_pdf():
    global df_cleaned, latest_ai_report, latest_viz_report, processing_summary, quality_scores

    if df_cleaned is None:
        return render_template('index.html', message="No data available")

    try:
        output = io.BytesIO()
        doc = SimpleDocTemplate(output, pagesize=letter, rightMargin=inch, leftMargin=inch, topMargin=inch, bottomMargin=inch)
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle('CustomTitle', parent=styles['Title'], fontSize=22, spaceAfter=6, textColor=colors.HexColor('#1a1a2e'), fontName='Helvetica-Bold')
        subtitle_style = ParagraphStyle('SubTitle', parent=styles['Normal'], fontSize=12, spaceAfter=20, textColor=colors.HexColor('#667eea'))
        heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading1'], fontSize=15, spaceBefore=18, spaceAfter=10, textColor=colors.HexColor('#667eea'), fontName='Helvetica-Bold')
        section_style = ParagraphStyle('SectionStyle', parent=styles['Normal'], fontSize=12, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor('#38a169'), fontName='Helvetica-Bold')
        normal_style = ParagraphStyle('CustomNormal', parent=styles['Normal'], fontSize=10, spaceAfter=6, leading=16, textColor=colors.HexColor('#2d3748'))
        bullet_style = ParagraphStyle('BulletStyle', parent=styles['Normal'], fontSize=9.5, spaceAfter=4, leading=15, textColor=colors.HexColor('#4a5568'), leftIndent=20)
        log_style = ParagraphStyle('LogStyle', parent=styles['Normal'], fontSize=9, spaceAfter=5, leftIndent=20, textColor=colors.HexColor('#276749'), leading=14)

        def add_report_to_story(story, report_text):
            for line in report_text.split('\n'):
                line = line.strip()
                if not line:
                    story.append(Spacer(1, 4))
                    continue
                if re.match(r'^\d+\.\s+[A-Z]', line):
                    story.append(Paragraph(line, section_style))
                elif line.startswith('-') or line.startswith('\xe2\x80\x94'):
                    clean_line = line.lstrip('-\xe2\x80\x94').strip()
                    story.append(Paragraph('• ' + clean_line, bullet_style))
                else:
                    highlighted = re.sub(r'\b(\d[\d,\.]+)\b', r'<font color="#3182ce"><b>\1</b></font>', line)
                    try:
                        story.append(Paragraph(highlighted, normal_style))
                    except Exception:
                        story.append(Paragraph(line, normal_style))

        story = []
        story.append(Paragraph("Universal DataFlow System", title_style))
        story.append(Paragraph("Automated Data Processing Report", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#667eea'), spaceAfter=15))

        story.append(Paragraph("Processing Summary", heading_style))
        summary_data = [
            ['Metric', 'Value'],
            ['Initial Rows', str(processing_summary.get('initial_rows', 'N/A'))],
            ['Final Rows', str(processing_summary.get('final_rows', 'N/A'))],
            ['Initial Columns', str(processing_summary.get('initial_cols', 'N/A'))],
            ['Final Columns', str(processing_summary.get('final_cols', 'N/A'))],
            ['Duplicates Removed', str(processing_summary.get('duplicates', 0))],
            ['Imbalance Fixed', str(len(processing_summary.get('imbalance_fixed', [])))],
            ['High Correlation Pairs', str(len(processing_summary.get('high_corr_pairs', [])))],
        ]
        summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0fff4')]),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ROWHEIGHT', (0, 0), (-1, -1), 28),
            ('TEXTCOLOR', (0, 1), (0, -1), colors.HexColor('#4a5568')),
            ('TEXTCOLOR', (1, 1), (1, -1), colors.HexColor('#38a169')),
            ('FONTNAME', (1, 1), (1, -1), 'Helvetica-Bold'),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 20))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=10))
        story.append(Paragraph("Data Quality Improvement Scores", heading_style))

        if quality_scores:
            overall = quality_scores.get('overall_score', 0)
            grade = quality_scores.get('grade', 'N/A')
            grade_label = quality_scores.get('grade_label', '')

            overall_text = str(overall) + '%  |  Grade: ' + str(grade) + '  |  ' + str(grade_label)
            overall_data = [
                ['Overall Data Quality Score', overall_text],
            ]
            overall_table = Table(overall_data, colWidths=[2.5*inch, 4*inch])
            overall_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, 0), colors.HexColor('#667eea')),
                ('BACKGROUND', (1, 0), (1, 0), colors.HexColor('#38a169')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 12),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('ROWHEIGHT', (0, 0), (-1, -1), 35),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.white),
            ]))
            story.append(overall_table)
            story.append(Spacer(1, 15))

            scores_data = [
                ['Quality Metric', 'Score', 'Status', 'Details'],
                ['Missing Values', str(quality_scores.get('missing_score', 0)) + '%', 'Fixed', str(quality_scores.get('missing_pct', 0)) + '% were missing'],
                ['Duplicates', str(quality_scores.get('duplicate_score', 0)) + '%', 'Fixed', str(quality_scores.get('duplicate_removed_pct', 0)) + '% removed'],
                ['Class Imbalance', str(quality_scores.get('imbalance_score', 0)) + '%', 'Balanced', quality_scores.get('imbalance_label', '')],
                ['Correlation', str(quality_scores.get('correlation_score', 0)) + '%', 'Checked', quality_scores.get('correlation_label', '')],
                ['Data Volume', str(quality_scores.get('data_volume_pct', 100)) + '%', 'Processed', quality_scores.get('data_reduction_label', '')],
            ]
            scores_table = Table(scores_data, colWidths=[1.8*inch, 1*inch, 1.2*inch, 2.5*inch])
            scores_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d3748')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7fafc')]),
                ('ALIGN', (1, 0), (2, -1), 'CENTER'),
                ('ALIGN', (0, 0), (0, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('ROWHEIGHT', (0, 0), (-1, -1), 25),
                ('TEXTCOLOR', (1, 1), (1, -1), colors.HexColor('#38a169')),
                ('FONTNAME', (1, 1), (1, -1), 'Helvetica-Bold'),
                ('TEXTCOLOR', (2, 1), (2, -1), colors.HexColor('#38a169')),
            ]))
            story.append(scores_table)
        story.append(Spacer(1, 20))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=10))
        story.append(Paragraph("Processing Steps Applied", heading_style))
        log = processing_summary.get('log', [])
        if log:
            for i, step in enumerate(log, 1):
                if 'duplicate' in step.lower():
                    step_color = '#e53e3e'
                elif 'imbalance' in step.lower() or 'sampling' in step.lower():
                    step_color = '#d69e2e'
                elif 'correlation' in step.lower() or 'variance' in step.lower():
                    step_color = '#3182ce'
                elif 'missing' in step.lower() or 'filled' in step.lower():
                    step_color = '#667eea'
                else:
                    step_color = '#38a169'
                step_style = ParagraphStyle('Step' + str(i), parent=styles['Normal'], fontSize=9.5, spaceAfter=5, leading=14, textColor=colors.HexColor(step_color), leftIndent=15)
                story.append(Paragraph(str(i) + '. ' + step, step_style))
        else:
            story.append(Paragraph("No issues found. Data was already clean.", log_style))
        story.append(Spacer(1, 15))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=10))
        story.append(Paragraph("AI Preprocessing Analysis", heading_style))
        clean_ai = re.sub(r'<[^>]+>', '', latest_ai_report)
        add_report_to_story(story, clean_ai)
        story.append(Spacer(1, 15))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=10))
        story.append(Paragraph("AI Visualization Analysis", heading_style))
        clean_viz = re.sub(r'<[^>]+>', '', latest_viz_report)
        add_report_to_story(story, clean_viz)
        story.append(Spacer(1, 15))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=10))
        story.append(Paragraph("Data Statistics After Cleaning", heading_style))
        stats_df = df_cleaned.describe(include='all').reset_index()
        max_cols = min(len(stats_df.columns), 7)
        stats_df = stats_df.iloc[:, :max_cols]
        table_data = [[str(c) for c in stats_df.columns]]
        for _, row in stats_df.iterrows():
            table_data.append([str(round(v, 2)) if isinstance(v, float) else str(v) for v in row])
        col_width = 6.5 * inch / max_cols
        t = Table(table_data, colWidths=[col_width] * max_cols)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 7.5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7fafc')]),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ROWHEIGHT', (0, 0), (-1, -1), 18),
            ('TEXTCOLOR', (0, 1), (0, -1), colors.HexColor('#667eea')),
            ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ]))
        story.append(t)
        story.append(Spacer(1, 20))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=8))
        footer_style = ParagraphStyle('Footer', parent=styles['Normal'], fontSize=8, textColor=colors.HexColor('#a0aec0'), alignment=1)
        story.append(Paragraph("Universal DataFlow System 2026 — Powered by AI and Flask — Aiman Esmail", footer_style))

        doc.build(story)
        output.seek(0)
        return send_file(output, mimetype='application/pdf', as_attachment=True, download_name='DataFlow_Full_Report.pdf')

    except Exception as e:
        return "PDF Error: " + str(e)


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)
