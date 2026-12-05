# Universal DataFlow System

**Upload any CSV file and get a cleaned dataset, a quality report, charts and an AI-written analysis in one step. The interface is available in English, German and Arabic.**

🔗 **Live demo:** https://universal-dataflow-system.onrender.com
*(Free hosting: the first request after a break can take about 50 seconds while the server wakes up.)*

---

## What it does

| Step | What happens |
|---|---|
| **Cleaning** | Removes empty columns, constant columns and duplicate rows. Converts numeric text to numbers. Fills missing values with the median (numbers) or the most frequent value (text). |
| **Class balancing** *(optional)* | You name a binary target column. If the classes are imbalanced (ratio below 0.5), the minority class is oversampled for datasets up to 50,000 rows. For larger datasets, the majority class is undersampled to twice the size of the minority class. Without a target column, the class distributions are left unchanged. |
| **Quality score** | Scores missing values, duplicates, balancing, correlation and data volume. Each score is shown with the real numbers behind it, e.g. *"105,291 rows (from 253,680), 24,206 duplicates removed, 124,183 removed by undersampling"*. |
| **Visualizations** | Distributions, correlation heatmap, boxplots, outlier counts, class distribution, missing values, data types, scatter plot, skewness. |
| **AI reports** | An LLM (Groq) writes a preprocessing report and a chart report. It works only from the real statistics of the dataset, so it does not invent numbers. |
| **AI Assistant** | A chat that answers questions about the uploaded dataset in English, German or Arabic. |
| **Downloads** | Cleaned CSV, ML-ready CSV (label-encoded and standardized), Excel and a PDF report. |

## Example: BRFSS 2015 Diabetes dataset (253,680 rows, 22 columns)

| Setting | Result |
|---|---|
| No target column | 24,206 duplicates removed → **229,474 rows** (90.5% of the data kept), distributions unchanged |
| Target `Diabetes_binary` + balancing | Undersampling → **105,291 rows** with a 1:2 class ratio (diabetes : no diabetes) |

> **Note on balancing:** If you plan to train a model on the result, balance only the training split. Balancing the whole dataset before splitting lets duplicated or removed rows affect the test set, which makes the evaluation unreliable (data leakage). The app shows this note in its processing log.

## Tech stack

- **Backend:** Python, Flask, Gunicorn
- **Data:** pandas, NumPy, scikit-learn
- **Charts:** Matplotlib, Seaborn
- **AI:** Groq API (default model `openai/gpt-oss-20b`)
- **Reports:** ReportLab (PDF), XlsxWriter (Excel)
- **Frontend:** HTML, Bootstrap 5, JavaScript, trilingual UI (EN / DE / AR, with right-to-left layout for Arabic)
- **Deployment:** Render (free tier, 512 MB RAM)

## Engineering notes

- **Memory:** The CSV is read in chunks of 50,000 rows and numeric columns are downcast (e.g. float64 → float32). The previous upload is freed before a new one is loaded. This lowered peak memory for a 250k-row file from about 513 MB to about 360 MB, so it fits into the 512 MB free tier.
- **Configurable model:** The LLM is set with the `GROQ_MODEL` environment variable. If a model is retired, you can switch to another one without changing the code.
- **Honest numbers:** Every percentage in the UI and in the PDF is calculated from the actual data. The AI reports get the real statistics as input.

## Run locally

```bash
git clone https://github.com/Aiman-Esmail/-Universal_DataFlow_System.git
cd -Universal_DataFlow_System
pip install -r requirements.txt
export GROQ_API_KEY=your_groq_api_key     # Windows: set GROQ_API_KEY=...
python app.py
```

Open http://localhost:10000. You can get a free Groq API key at https://console.groq.com/keys.

## Kurzbeschreibung (Deutsch)

Dreisprachige Web-App (Deutsch, Englisch, Arabisch). Sie bereinigt beliebige CSV-Datensätze automatisch, gleicht eine gewählte Zielspalte optional aus, bewertet die Datenqualität mit nachvollziehbaren Kennzahlen und visualisiert die Daten. Ein Sprachmodell (Groq) erstellt Analyseberichte und beantwortet Fragen zu den Daten.

## Author

**Aiman Esmail**, Reinbek / Hamburg
GitHub: [Aiman-Esmail](https://github.com/Aiman-Esmail) · Hugging Face: [Aiman72](https://huggingface.co/Aiman72)
