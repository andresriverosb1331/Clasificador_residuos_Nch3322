from ultralytics import YOLO
from ultralytics.utils.plotting import colors
from pathlib import Path

# Configuracion de rutas relativas para ejecucion local
BASE_DIR = Path(r"DIRECCION_BASE_DEL_PROYECTO") 
DATASET_YAML = BASE_DIR / "Yolo_dataset" / "dataset.yaml"

# Ruta del archivo de hiperparametros generado por Hiperparametros_yolo.py
HYPER_YAML = BASE_DIR / "runs" / "tune_yolov8s_nch3322" / "best_hyperparameters.yaml"

def aplicar_colores_nch3322():
    # Inyectar colores de la norma chilena NCh3322
    hex_colors = ['FFD700', '1E90FF', 'D2B48C', '8B4513', 'C0C0C0', '228B22', 'FF8C00', 'C71585']
    rgb_colors = [tuple(int(h[i:i+2], 16) for i in (0, 2, 4)) for h in hex_colors]
    colors.palette = rgb_colors
    colors.n = len(rgb_colors)

def entrenar_modelo():
    print("=========================================================")
    print(" Iniciando Entrenamiento Final YOLOv8s para NCh3322")
    print("=========================================================")
    
    aplicar_colores_nch3322()
    
    # Cargar el modelo preentrenado base
    modelo = YOLO("yolov8s.pt") 
    
    print(f"\nDataset objetivo: {DATASET_YAML}")
    
    # Diccionario con los argumentos base del entrenamiento
    train_args = {
        "data": str(DATASET_YAML),
        "epochs": 188,                  # Epocas definitivas del entrenamiento final
        "batch": 16,                    # Tamaño del batch
        "imgsz": 640,                   # Resolucion de entrada
        "project": str(BASE_DIR / "runs"), 
        "name": "yolov8s_Entrenamiento_FINAL",
        "device": 0,                    # Usar GPU
        "plots": True                   # Generar todos los graficos (Confusion Matrix, F1, PR, etc)
    }
    
    # Incorporar los hiperparametros geneticos si existen
    if HYPER_YAML.exists():
        print(f"-> [OK] Cargando hiperparametros optimizados desde: {HYPER_YAML}")
        # Al pasar el parametro 'cfg', YOLO sobreescribe las tasas de aprendizaje, 
        # momentums y optimizadores base con los hallados por el algoritmo genetico.
        train_args["cfg"] = str(HYPER_YAML)
    else:
        print("-> [AVISO] No se encontro best_hyperparameters.yaml.")
        print("-> Usando hiperparametros base (con AdamW sugerido).")
        train_args["optimizer"] = "AdamW"
        train_args["mixup"] = 0.1
        train_args["mosaic"] = 1.0

    print("\nComenzando el proceso de entrenamiento...")
    # Ejecutar el entrenamiento con los argumentos dinamicos
    resultados = modelo.train(**train_args)
    
    print("\n=========================================================")
    print(" Entrenamiento finalizado con exito! ")
    print(" Los mejores pesos (best.pt) estan en: ")
    print(" runs/yolov8s_Entrenamiento_FINAL/weights/best.pt ")
    print("=========================================================")

if __name__ == '__main__':
    entrenar_modelo()
