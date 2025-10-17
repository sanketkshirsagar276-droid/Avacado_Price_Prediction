from flask import Flask, render_template, request
import pickle
import joblib
import numpy as np
import pandas as pd
import os # Added for path checks (optional but helpful)

app = Flask(__name__)

# --- Helper function to check for files ---
def check_files():
    files = ['best_model.pkl', 'scaler.pkl', 'model_columns.pkl']
    for file in files:
        if not os.path.exists(file):
            print(f"ERROR: Required file not found: {file}")
            print("Please ensure your model files are in the same directory.")
            # Exiting or raising an error here is recommended in a real app
    print("All model files found.")

# ---------------------------
# LOAD SAVED FILES
# ---------------------------
try:
    check_files()
    model = pickle.load(open('best_model.pkl', 'rb'))      # Best ML model
    scaler = joblib.load('scaler.pkl')                     # Scaler saved with joblib
    model_columns = pickle.load(open('model_columns.pkl', 'rb')) # Columns used during training
except FileNotFoundError as e:
    print(f"CRITICAL ERROR: Failed to load model files. {e}")
    # You might want to handle this more gracefully or exit the application
except Exception as e:
    print(f"CRITICAL ERROR: An unexpected error occurred during model loading. {e}")


# ---------------------------
# HOME PAGE
# ---------------------------
@app.route('/')
def home():
    # Pass input names to the template for easy form generation
    input_fields = [
        ('total_volume', 'Total Volume'), 
        ('4046', 'Small/Type 1 Avocados'), 
        ('4225', 'Medium/Type 2 Avocados'), 
        ('4770', 'Large/Type 3 Avocados'), 
        ('total_bags', 'Total Bags'), 
        ('small_bags', 'Small Bags'), 
        ('large_bags', 'Large Bags'), 
        ('xlarge_bags', 'XLarge Bags')
    ]
    return render_template('index.html', input_fields=input_fields)

# ---------------------------
# ABOUT PAGE
# ---------------------------
@app.route('/about')
def about():
    return render_template('about.html')

# ---------------------------
# PREDICTION
# ---------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect inputs from form
        # NOTE: Keys MUST match the 'name' attributes in the HTML form
        total_volume = float(request.form['total_volume'])
        total_4046 = float(request.form['4046'])
        total_4225 = float(request.form['4225'])
        total_4770 = float(request.form['4770'])
        total_bags = float(request.form['total_bags'])
        small_bags = float(request.form['small_bags'])
        large_bags = float(request.form['large_bags'])
        xlarge_bags = float(request.form['xlarge_bags'])
        
        # NOTE: Region and Type are dropdown selections (encoded as integers)
        year = int(request.form['year'])
        region = int(request.form['region'])
        avocado_type = int(request.form['type'])

        # Create dataframe with proper columns
        input_dict = {
            'Total Volume': total_volume,
            '4046': total_4046,
            '4225': total_4225,
            '4770': total_4770,
            'Total Bags': total_bags,
            'Small Bags': small_bags,
            'Large Bags': large_bags,
            'XLarge Bags': xlarge_bags,
            'type': avocado_type,
            'year': year,
            'region': region
        }

        input_df = pd.DataFrame([input_dict])

        # Add missing dummy columns with 0
        # This handles One-Hot Encoding for 'region' and 'type' if they are in 'model_columns'
        for col in model_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reorder columns as per training
        input_df = input_df[model_columns]

        # Scale numeric features
        numeric_cols = ['Total Volume','4046','4225','4770','Total Bags','Small Bags','Large Bags','XLarge Bags']
        # Ensure scaling is only done if the columns exist (important for robust scaling)
        cols_to_scale = [col for col in numeric_cols if col in input_df.columns]
        if cols_to_scale:
            input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])

        # Make prediction
        prediction = model.predict(input_df)[0]
        prediction = round(prediction, 2)

        return render_template('result.html', prediction=prediction)

    except KeyError as e:
        # This often happens with a 400 Bad Request error if a required form field is missing
        error_msg = f"Missing form field: {e}. Please ensure all fields are filled and the request method is POST."
        return render_template('result.html', prediction=f"Error: {error_msg}")
    except ValueError as e:
        # Happens if input is not a valid number (e.g., trying to float a string)
        error_msg = f"Invalid input value. Please enter numbers only. Details: {e}"
        return render_template('result.html', prediction=f"Error: {error_msg}")
    except Exception as e:
        # General catch-all for other errors
        error_msg = f"An unexpected error occurred during prediction. Details: {str(e)}"
        return render_template('result.html', prediction=f"Error: {error_msg}")

# ---------------------------
# RUN APP
# ---------------------------
if __name__ == '__main__':
    # Set host='0.0.0.0' to be accessible externally, or stick to default for local development
    app.run(debug=True)