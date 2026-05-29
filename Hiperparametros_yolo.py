from ultralytics import YOLO
from ultralytics.utils.plotting import colors
from pathlib import Path


BASE_DIR = Path(r"DIRECCION_BASE_DEL_PROYECTO") 
DATASET_YAML = BASE_DIR / "Yolo_dataset" / "dataset.yaml"

def aplicar_colores_nch3322():

    hex_colors = ['FFD700', '1E90FF', 'D2B48C', '8B4513', 'C0C0C0', '228B22', 'FF8C00', 'C71585']
    rgb_colors = [tuple(int(h[i:i+2], 16) for i in (0, 2, 4)) for h in hex_colors]
    colors.palette = rgb_colors
    colors.n = len(rgb_colors)

def buscar_hiperparametros():
    print("=========================================================")
    print(" Iniciando Busqueda de Hiperparametros (Tuning) YOLOv8s  ")
    print("=========================================================")
    
    aplicar_colores_nch3322()
    
    modelo = YOLO("yolov8s.pt") 
    
    print(f"\nIniciando optimizacion genetica con dataset: {DATASET_YAML}")
    

    modelo.tune(
        data=str(DATASET_YAML),
        epochs=50,                      # Epocas por cada iteracion de busqueda
        iterations=20,                  # Numero de mutaciones/generaciones del algoritmo genetico
        optimizer='AdamW',              # Optimizador base
        plots=False,                    # No generar graficos exhaustivos por cada intento
        save=False,                     # No guardar los pesos de los intentos suboptimos
        val=False,                      # Validacion reducida durante la busqueda para agilizar
        project=str(BASE_DIR / "runs"), # Directorio de resultados
        name="tune_yolov8s_nch3322",    # Nombre de la carpeta del experimento
        device=0                        # Ejecutar en GPU local
    )
    
    print("\n=========================================================")
    print(" Busqueda de hiperparametros finalizada con exito. ")
    print(" Los parametros optimos se guardaron en:")
    print(" runs/tune_yolov8s_nch3322/best_hyperparameters.yaml ")
    print(" Utiliza este archivo YAML para el entrenamiento final.")
    print("=========================================================")

if __name__ == '__main__':
    buscar_hiperparametros()
