from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import numpy as np 
import pandas as pd 
import pickle 
import os
import json
from datetime import datetime
from functools import wraps
 
app = Flask(__name__) 
app.secret_key = 'parkinson_prediction_secret_key_2024'  # Change this to a random secret key

USERS_FILE = 'users.json'

# Load users from JSON file
def load_users():
    """Load users from users.json file"""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

# Save users to JSON file
def save_users(users):
    """Save users to users.json file"""
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=4)

# Load .ed model and preprocessors 
with open("parkinson_best_model.pkl", "rb") as f: 
    best_model = pickle.load(f) 
with open("scalar.pkl", "rb") as f: 
    scaler = pickle.load(f)
    with open("feature_selector.pkl", "rb") as f: 
        selector = pickle.load(f) 
 
# Load 195 samples for dynamic loading 
sample_inputs = pd.read_csv('sample_inputs.csv', header=None).values.tolist() 

# Feature names for reference
FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)", 
    "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP", 
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", 
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", 
    "spread1", "spread2", "D2", "PPE"
]

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    # Check if payment modal should be shown
    show_payment = request.args.get('payment') == 'required'
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        users = load_users()
        
        if email in users and users[email]['password'] == password:
            session['logged_in'] = True
            session['user_email'] = email
            session['user_name'] = users[email].get('name', 'User')
            return redirect(url_for('home'))
        else:
            return render_template('login.html', error='Invalid email or password', show_payment=show_payment)
    
    return render_template('login.html', show_payment=show_payment)

# Signup route
@app.route('/signup', methods=['POST'])
def signup():
    name = request.form.get('name')
    email = request.form.get('email')
    password = request.form.get('password')
    confirm_password = request.form.get('confirm_password')
    
    # Validation
    if not name or not email or not password:
        return render_template('login.html', error='All fields are required')
    
    if password != confirm_password:
        return render_template('login.html', error='Passwords do not match')
    
    if len(password) < 6:
        return render_template('login.html', error='Password must be at least 6 characters long')
    
    # Load existing users
    users = load_users()
    
    # Check if user already exists
    if email in users:
        return render_template('login.html', error='Email already registered')
    
    # Create new user (not paid yet)
    users[email] = {
        'password': password,
        'name': name,
        'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'paid': False
    }
    
    # Save users to file
    save_users(users)
    
    # Set session but don't mark as logged in yet
    session['pending_user_email'] = email
    session['pending_user_name'] = name
    
    print(f"DEBUG: New user created: {email}, redirecting to payment modal")
    
    # Redirect to login page with payment modal
    return redirect(url_for('login', payment='required'))

# Payment confirmation route
@app.route('/confirm_payment', methods=['POST'])
def confirm_payment():
    pending_email = session.get('pending_user_email')
    
    if not pending_email:
        return redirect(url_for('login'))
    
    # Load users and mark as paid
    users = load_users()
    if pending_email in users:
        users[pending_email]['paid'] = True
        users[pending_email]['payment_date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_users(users)
    
    # Log the user in
    session['logged_in'] = True
    session['user_email'] = pending_email
    session['user_name'] = session.get('pending_user_name', 'User')
    
    # Clear pending session data
    session.pop('pending_user_email', None)
    session.pop('pending_user_name', None)
    
    return redirect(url_for('home'))

# Logout route
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))
 
# Home route 
@app.route('/') 
@login_required
def home(): 
    return render_template('index.html') 
 
# Predict route 
@app.route('/predict', methods=['POST']) 
@login_required
def predict(): 
    try: 
        input_features = [float(request.form[f'feature{i}']) for i in range(1, 23)] 
        
        # Save manual inputs to CSV
        save_manual_input(input_features)
        
        input_data = np.asarray(input_features).reshape(1, -1) 
        standardized_data = scaler.transform(input_data) 
        selected_features = selector.transform(standardized_data) 
        probability = best_model.predict_proba(selected_features)[0][1] 
        confidence = probability * 100 
 
        if probability >= 0.70: 
            severity = "Severe" 
            prediction = "Parkinson's Disease" 
            recommendations = ( 
                "Increase fluid intake and eat small, frequent meals. " 
        "Engage in seated and bed-based exercises to maintain mobility. " 
        "Practice gentle motion exercises and seek professional care as needed." 
            ) 
        elif probability >= 0.45: 
            severity = "Moderate" 
            prediction = "Parkinson's Disease" 
            recommendations = ( 
                 "Consume soft, easy-to-chew foods with added Vitamin D and calcium. " 
        "Do low-impact strength training regularly. " 
        "Attend speech therapy sessions to support communication." 
            ) 
        elif probability >= 0.30: 
            severity = "Mild" 
            prediction = "Parkinson's Disease" 
            recommendations = ( 
                 "Eat fiber-rich foods and increase Omega-3 fatty acids in your diet. " 
                    "Perform aerobic exercises and focus on balance and coordination activities. " 
        "Stay active and monitor your symptoms regularly." 
            ) 
        else: 
            prediction = "No Parkinson's Disease" 
            severity = "None" 
            recommendations = "You appear to be healthy. Maintain a healthy lifestyle and go for routine check-ups." 
 
        result = { 
            "Prediction": prediction, 
            "Severity": severity, 
            "Confidence": f"{confidence:.2f}%" if prediction != "No Parkinson's Disease" else 
"N/A" 
, 
            "Recommendations": recommendations  
        } 
 
    except Exception as e: 
        result = {"Prediction": f"Error: {str(e)}"} 
 
    return render_template('index.html', prediction=result) 
 
# API route to get sample by ID 
@app.route('/get_sample/<int:sample_id>', methods=['GET']) 
@login_required
def get_sample(sample_id): 
    if 1 <= sample_id <= len(sample_inputs): 
        return jsonify({"sample": sample_inputs[sample_id - 1]}) 
    else: 
        return jsonify({"error": "Sample ID out of range"}), 400 

# Function to save manual inputs to CSV
def save_manual_input(input_features):
    """Save manual inputs to manual_inputs.csv with timestamp"""
    try:
        csv_file = 'manual_inputs.csv'
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        user_email = session.get('user_email', 'unknown')
        
        # Create row with timestamp, user, and features
        row_data = [timestamp, user_email] + input_features
        
        # Check if file exists
        file_exists = os.path.isfile(csv_file)
        
        # Create DataFrame with proper column names
        columns = ['Timestamp', 'User'] + FEATURE_NAMES
        df = pd.DataFrame([row_data], columns=columns)
        
        # Append to CSV
        if file_exists:
            df.to_csv(csv_file, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_file, mode='w', header=True, index=False)
            
    except Exception as e:
        print(f"Error saving manual input: {str(e)}")
 
if __name__ == '__main__': 
    app.run(debug=True,use_reloader=False) 