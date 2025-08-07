# README.md

## AI-Based Crop Disease Detection using Image Classification

This project uses Python, TensorFlow, and Flask to classify crop diseases from images using transfer learning (MobileNetV2).

### Steps
1. **Dataset**: Place the PlantVillage dataset in the `dataset/` folder (one subfolder per class).
2. **Train Model**: Run `train_model.py` to train and save the model as `model.h5`.
3. **Flask App**: Start the web app with `python app.py` and upload an image to get a prediction.

### Requirements
- TensorFlow
- Keras
- Flask
- Pillow
- NumPy
- matplotlib

Install dependencies:
```
pip install -r requirements.txt
```

### File Structure
- `train_model.py`: Model training script
- `app.py`: Flask web app
- `templates/index.html`: HTML template
- `static/`: Uploaded images
- `dataset/`: PlantVillage dataset (not included)

### Notes
- Download PlantVillage from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) and extract to `dataset/`.
- The model uses MobileNetV2 for transfer learning.
- The app predicts the disease class and displays the uploaded image.
