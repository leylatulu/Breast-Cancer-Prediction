import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

try:
    model = joblib.load("winner_model.pkl")
    scaler = joblib.load("winner_scaler.pkl")
    print("Model ve Scaler başarıyla yüklendi.")
except FileNotFoundError:
    print("Hata: 'winner_model.pkl' veya 'winner_scaler.pkl' bulunamadı.")
    model = None
    scaler = None


app = FastAPI(title="Breast Cancer API", description="Logistic Regression Modeli")

class CancerFeatures(BaseModel):
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float


FEATURE_ORDER = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 
    'smoothness_mean', 'compactness_mean', 'concavity_mean', 
    'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se',
    'fractal_dimension_se', 'radius_worst', 'texture_worst',
    'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave_points_worst',
    'symmetry_worst', 'fractal_dimension_worst'
]


@app.get("/")
def read_root():
    """ API'nin çalışıp çalışmadığını test etmek için kök endpoint. """
    return {"message": "Breast Cancer Model API'sine hoş geldiniz. /docs adresine gidin."}

@app.post("/predict")
def predict_cancer(features: CancerFeatures):
    """
    Kanser tahmini yapar. Girdi olarak 30 özelliği JSON formatında alır.
    Çıktı olarak 0 (İyi Huylu) veya 1 (Kötü Huylu) tahmini döndürür.
    """
    if not model or not scaler:
        return {"error": "Model veya Scaler yüklenemedi."}

    # 1. Gelen Pydantic objesini sözlüğe (dict) çevir
    data_dict = features.dict()
    
    # 2. Sözlüğü, modelin beklediği doğru sırayla bir DataFrame'e dönüştür
    #    (Pandas 1.5+ için 'features.dict().values()' yeterli olmayabilir)
    data_df = pd.DataFrame([data_dict])
    data_df = data_df[FEATURE_ORDER] # Sütun sırasını GARANTİLE

    # 3. VERİYİ ÖLÇEKLE (transform)
    #    Modelimiz ölçekli veri ile eğitildiği için,
    #    gelen ham veriyi de AYNI scaler ile dönüştürmeliyiz.
    try:
        scaled_data = scaler.transform(data_df)
    except Exception as e:
        return {"error": f"Veri dönüştürme hatası: {e}"}

    # 4. TAHMİNİ YAP
    try:
        prediction = model.predict(scaled_data)
        probability = model.predict_proba(scaled_data)
        
        # Olasılıkları ve tahmini okunabilir formata getir
        prediction_label = int(prediction[0]) # 0 veya 1
        confidence = float(probability[0][prediction_label]) # Kazanan sınıfın olasılığı

        return {
            "prediction_label": prediction_label, # 0 (B) veya 1 (M)
            "prediction_text": "Kotu Huylu (Malignant)" if prediction_label == 1 else "Iyi Huylu (Benign)",
            "confidence": confidence
        }
    except Exception as e:
        return {"error": f"Tahmin hatası: {e}"}