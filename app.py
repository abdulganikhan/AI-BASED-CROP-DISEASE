"""
app.py
Step 6-8: Flask app to upload image, predict disease using trained model, and display result.
"""
import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model and class labels
MODEL_PATH = 'model.h5'
DATASET_DIR = 'dataset'
IMG_SIZE = 224

app = Flask(__name__)
model = load_model(MODEL_PATH)

# Get class labels from dataset folder names
class_labels = sorted(os.listdir(DATASET_DIR))

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    suggestion = None
    filename = None
    # Suggestions for each class
    suggestions = {
        # Potato
        'Potato___Early_blight': 'Remove infected leaves. Use fungicides like Mancozeb or Chlorothalonil. Practice crop rotation.',
        'Potato___Late_blight': 'Apply fungicides such as Metalaxyl or Mancozeb immediately. Remove and destroy infected plants. Avoid overhead irrigation.',
        'Potato___healthy': 'No disease detected. Maintain good agricultural practices.',
        # Tomato
        'Tomato___Early_blight': 'Remove affected leaves. Apply fungicides like Chlorothalonil or Copper-based sprays. Ensure good air circulation.',
        'Tomato___Late_blight': 'Use fungicides such as Metalaxyl or Copper oxychloride. Remove infected plants and avoid wetting leaves.',
        'Tomato___Leaf_Mold': 'Increase ventilation and avoid overhead watering. Use fungicides like Chlorothalonil or Mancozeb.',
        'Tomato___Septoria_leaf_spot': 'Remove infected leaves. Apply fungicides such as Chlorothalonil or Copper-based products.',
        'Tomato___Spider_mites': 'Use miticides or insecticidal soap. Keep plants well-watered and dust-free.',
        'Tomato___Target_Spot': 'Remove affected leaves. Apply fungicides like Azoxystrobin or Chlorothalonil.',
        'Tomato___Tomato_mosaic_virus': 'Remove and destroy infected plants. Disinfect tools. No chemical cure available.',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Control whiteflies with insecticides. Remove infected plants. Use resistant varieties.',
        'Tomato___healthy': 'No disease detected. Maintain good agricultural practices.'
    }
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = file.filename
            filepath = os.path.join('static', filename)
            file.save(filepath)
            # Preprocess image
            img = Image.open(filepath).convert('RGB')
            img = img.resize((IMG_SIZE, IMG_SIZE))
            x = image.img_to_array(img)
            x = x / 255.0
            x = np.expand_dims(x, axis=0)
            # Predict
            preds = model.predict(x)
            pred_idx = np.argmax(preds)
            pred_label = class_labels[pred_idx]
            confidence = float(preds[0][pred_idx])
            # Normalize label for tomato dataset (handle both ___ and _)
            suggestion = suggestions.get(pred_label, None)
            if suggestion is None:
                # Try to match with alternate label format (e.g., Tomato_Early_blight)
                alt_label = pred_label.replace('_', '___', 1) if 'Tomato_' in pred_label and '___' not in pred_label else pred_label.replace('___', '_', 1)
                suggestion = suggestions.get(alt_label, "No suggestion available.")
            prediction = f"Prediction: {pred_label.replace('Potato___', '').replace('Tomato___', '').replace('Tomato_', '').replace('_', ' ')}"
    return render_template('index.html', prediction=prediction, confidence=confidence, suggestion=suggestion, filename=filename)

if __name__ == '__main__':
    app.run(debug=True)
