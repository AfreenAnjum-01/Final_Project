from flask import Flask, render_template, request, jsonify 
import numpy as np 
import pandas as pd 
import pickle 
 
app = Flask(__name__) 
# Load trained model and preprocessors 
with open("parkinson_best_model.pkl", "rb") as f: 
    best_model = pickle.load(f) 
with open("scalar.pkl", "rb") as f: 
    scaler = pickle.load(f)
    with open("feature_selector.pkl", "rb") as f: 
        selector = pickle.load(f) 
 
# Load 195 samples for dynamic loading 
sample_inputs = pd.read_csv('sample_inputs.csv', header=None).values.tolist() 
 
# Home route 
@app.route('/') 
def home(): 
    return render_template('index.html') 
 
# Predict route 
@app.route('/predict', methods=['POST']) 
def predict(): 
    try: 
        input_features = [float(request.form[f'feature{i}']) for i in range(1, 23)] 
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
def get_sample(sample_id): 
    if 1 <= sample_id <= len(sample_inputs): 
        return jsonify({"sample": sample_inputs[sample_id - 1]}) 
    else: 
        return jsonify({"error": "Sample ID out of range"}), 400 
 
if __name__ == '__main__': 
    app.run(debug=True,use_reloader=False) 