from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar tu modelo y diccionarios
with open('modelo_veterinario.pkl', 'rb') as f:
    paquete = pickle.load(f)

modelo = paquete['modelo']
mlb_sintomas = paquete['mlb_sintomas']
mlb_tags = paquete['mlb_tags']
# AQUÍ EXTRAEMOS TU DICCIONARIO EN ESPAÑOL
INFO_DIAGNOSTICOS = paquete['INFO_DIAGNOSTICOS'] 

class Paciente(BaseModel):
    especie: str
    sintomas: list[str]
    umbral: float

@app.post("/predecir")
def hacer_prediccion(datos: Paciente):
    X_nuevo = mlb_sintomas.transform([datos.sintomas])
    
    probas = np.array([
        est.predict_proba(X_nuevo)[0][1] 
        for est in modelo.estimators_
    ])
    
    resultados = []
    for tag, prob in zip(mlb_tags.classes_, probas):
        if prob >= datos.umbral:
            pct = float(prob * 100)
            
            # Buscar en tu diccionario
            info = INFO_DIAGNOSTICOS.get(tag, {})
            nombre_espanol = info.get('nombre', tag.upper())
            descripcion = info.get('descripcion', 'Sin descripción disponible.')
            
            # Decidir la severidad según la probabilidad para dar el tratamiento correcto
            if pct >= 70:
                nivel = 'grave'
            elif pct >= 40:
                nivel = 'moderado'
            else:
                nivel = 'leve'
                
            tratamiento = info.get('tratamiento', {}).get(nivel, 'Evaluación clínica requerida.')
            
            resultados.append({
                "enfermedad": nombre_espanol,
                "probabilidad": pct,
                "descripcion": descripcion,
                "tratamiento": tratamiento,
                "severidad": nivel.upper()
            })
            
    resultados = sorted(resultados, key=lambda x: x["probabilidad"], reverse=True)
    return {"resultados": resultados}
