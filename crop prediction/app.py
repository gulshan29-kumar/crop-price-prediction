from flask import Flask, request, render_template
import numpy as np
import pickle
import os
#this is a app to predict the best crop to be cultivated based on the given conditions. It uses a machine learning model that has been trained on various features such as Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH, and Rainfall. The app takes user input from a form, processes it, scales the features, and then makes a prediction using the loaded model. The result is displayed on the web page along with an image of the predicted crop.
app = Flask(__name__)

# Load models
model = pickle.load(open('model.pkl', 'rb'))
sc = pickle.load(open('standscaler.pkl', 'rb'))
ms = pickle.load(open('minmaxscaler.pkl', 'rb'))

# Crop dictionary with image names
crop_dict = {
    1: ("Rice", "rice"),
    2: ("Maize", "maize"),
    3: ("Jute", "jute"),
    4: ("Cotton", "cotton"),
    5: ("Coconut", "coconut"),
    6: ("Papaya", "papaya"),
    7: ("Orange", "orange"),
    8: ("Apple", "apple"),
    9: ("Muskmelon", "muskmelon"),
    10: ("Watermelon", "watermelon"),
    11: ("Grapes", "grapes"),
    12: ("Mango", "mango"),
    13: ("Banana", "banana"),
    14: ("Pomegranate", "pomegranate"),
    15: ("Lentil", "lentil"),
    16: ("Blackgram", "blackgram"),
    17: ("Mungbean", "mungbean"),
    18: ("Mothbeans", "mothbeans"),
    19: ("Pigeonpeas", "pigeonpeas"),
    20: ("Kidneybeans", "kidneybeans"),
    21: ("Chickpea", "chickpea"),
    22: ("Coffee", "coffee")
}

@app.route('/')
def index():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def predict():
    try:
        # Get form data
        N = request.form['Nitrogen']
        P = request.form['Phosporus']
        K = request.form['Potassium']
        temp = request.form['Temperature']
        humidity = request.form['Humidity']
        ph = request.form['Ph']
        rainfall = request.form['Rainfall']

        feature_list = [N, P, K, temp, humidity, ph, rainfall]
        single_pred = np.array(feature_list).reshape(1, -1)

        # Scale features
        scaled_features = ms.transform(single_pred)
        final_features = sc.transform(scaled_features)
        
        # Make prediction
        prediction = model.predict(final_features)
        crop_id = prediction[0]

        if crop_id in crop_dict:
            crop_name, crop_img = crop_dict[crop_id]
            result = f"{crop_name} is the best crop to be cultivated with these conditions."
            
            # Check if image exists
            img_path = os.path.join('static', 'crops', f"{crop_img}.jpg")
            if not os.path.exists(img_path):
                crop_img = "default"  # fallback image
            
            return render_template('index.html', 
                                 result=result, 
                                 crop_name=crop_img)
        else:
            return render_template('index.html', 
                                 result="Sorry, we could not determine the best crop for these conditions.")
    
    except Exception as e:
        return render_template('index.html', 
                             result=f"An error occurred: {str(e)}")

if __name__ == "__main__":
    app.run(debug=False)