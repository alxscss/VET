from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np

# Inicializar API
app = FastAPI()

# PERMITIR QUE GITHUB PAGES SE COMUNIQUE CON ESTE SERVIDOR (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Cambia el "*" por la URL de tu GitHub Pages en producción
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar tu modelo y binarizadores
with open('modelo_veterinario.pkl', 'rb') as f:
    paquete = pickle.load(f)

modelo = paquete['modelo']
mlb_sintomas = paquete['mlb_sintomas']
mlb_tags = paquete['mlb_tags']

# Definir la estructura de los datos que enviará el JS
class Paciente(BaseModel):
    especie: str
    sintomas: list[str]
    umbral: float

@app.post("/predecir")
def hacer_prediccion(datos: Paciente):
    # Vectorizar los síntomas
    X_nuevo = mlb_sintomas.transform([datos.sintomas])
    
    # Extraer probabilidades
    probas = np.array([
        est.predict_proba(X_nuevo)[0][1] 
        for est in modelo.estimators_
    ])
    
    # Filtrar por el umbral del usuario
    resultados = []
    for tag, prob in zip(mlb_tags.classes_, probas):
        if prob >= datos.umbral:
            resultados.append({
                "enfermedad": tag,
                "probabilidad": float(prob * 100)
            })
            
    # Ordenar de mayor a menor probabilidad
    resultados = sorted(resultados, key=lambda x: x["probabilidad"], reverse=True)
    
    return {"resultados": resultados}
