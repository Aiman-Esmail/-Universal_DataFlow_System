import pandas as pd

def process_data(file_path):
    try:
        df = pd.read_csv(file_path)
        
        
        initial_rows = len(df)
        df_cleaned = df.drop_duplicates()
        final_rows = len(df_cleaned)
        columns = list(df.columns)
        
        return {
            'initial_rows': initial_rows,
            'final_rows': final_rows,
            'columns': columns,
            'duplicates_removed': initial_rows - final_rows
        }
    except Exception as e:
        return {'error': str(e)}