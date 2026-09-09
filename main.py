
import io
import joblib
import torch
import torchvision
import json
import pandas as pd
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

from PIL import Image
from torchvision import transforms

from model import effnet_b0_qml_v0

#holds loaded files
ml_artifacts = {}
device = torch.device('cpu')

class_names = ['Benign','Malignant']

@asynccontextmanager
async def lifespan(app:FastAPI):

    model = effnet_b0_qml_v0()
    model.load_state_dict(torch.load('effnet_b0_qml_v0.pth',map_location='cpu',weights_only=True))
    model.eval()
    ml_artifacts['model'] = model

    with open('metadata_columns.pkl','rb') as f1:
        ml_artifacts['columns'] = joblib.load(f1)

    with open('metadata_scaler.pkl','rb') as f2:
        ml_artifacts['scaler'] = joblib.load(f2)

    yield

    ml_artifacts.clear()

app = FastAPI(lifespan=lifespan) 

transform = torchvision.models.EfficientNet_B0_Weights.DEFAULT.transforms()

with open ('description.json','r') as f:
    description_text = json.load(f)


@app.post('/predict')
async def predict(
    image:UploadFile = File(...),
    age: int = Form(...),
    sex: str = Form(...),
    localization:str = Form(...)):

    try:
        model = ml_artifacts['model']
        scaler = ml_artifacts['scaler']
        metadata_columns = ml_artifacts['columns']

        image_bytes = await image.read()
        image_b = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_T = transform(image_b).unsqueeze(dim=0).to(device)

        sex = sex.lower()
        loc = localization.lower()

        valid_sex = [c.replace('sex_', '') for c in metadata_columns if c.startswith('sex_')]
        valid_loc = [c.replace('localization_', '') for c in metadata_columns if c.startswith('localization_')]

        if sex not in valid_sex:
            sex = 'unknown'
        if loc not in valid_loc:
            loc = 'unknown'

        if not (0 <= age <= 120):
            # Using HTTPException for bad client input so the API returns a 400 error cleanly
            raise HTTPException(status_code=400, detail=f'Invalid age {age}. Must be between 0 and 120.')

        raw = pd.DataFrame([{'age': age, 'sex': sex, 'localization': loc}])
        raw_encoded = pd.get_dummies(raw, columns=['sex', 'localization'], drop_first=False)
        raw_encoded = raw_encoded.reindex(columns=metadata_columns, fill_value=0)
        meta_t = torch.tensor(scaler.transform(raw_encoded.astype(float).values), dtype=torch.float32).to(device)

        with torch.inference_mode():
            logit = model(image_T,meta_t)
            prob = torch.sigmoid(logit).item()
            pred_label = int(round(prob))

        return {
            'prediction': class_names[pred_label],
            'confidence': round((prob if pred_label == 1 else 1 - prob) * 100, 2),
            'sex_used': sex,
            'loc_used': loc,
            'info': description_text[class_names[pred_label]],
        }   

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))
    
#uvincorn main:app --reload

#/docs