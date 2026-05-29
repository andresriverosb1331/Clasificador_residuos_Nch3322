# Instrucciones de Ejecución

**Autor:** Andrés Riveros Bueno

Esta guía detalla el orden lógico y los pasos necesarios para ejecutar los programas de este repositorio, desde la configuración del entorno hasta el uso del visualizador interactivo.

## Paso 1: Configuración del Entorno Virtual

Antes de ejecutar cualquier código de Python, es fundamental instalar todas las dependencias necesarias. Esto garantiza que bibliotecas como `ultralytics` (YOLO), `opencv`, etc., estén en las versiones correctas.

1.  Abre una terminal o consola de comandos (Anaconda Prompt es recomendado).
2.  Navega hasta la carpeta raíz del proyecto y luego ingresa a `Modelo_entrenamiento`.
3.  Ejecuta el script de inicio para crear y activar el entorno (o sigue los pasos dentro del archivo `environment.yml`):
    ```bash
    cd Modelo_entrenamiento
    iniciar_entorno.bat
    ```

## Paso 2: Preparación del Dataset

El modelo de YOLO requiere que las imágenes y etiquetas estén organizadas en una estructura de carpetas específica (típicamente particiones `train`, `val`, y `test`).

1.  Asegúrate de tener tus imágenes originales y anotaciones listas.
2.  Ejecuta el script de preparación de datos:
    ```bash
    python preparar_dataset.py
    ```
    *Nota: Si necesitas generar pre-anotaciones para un software de etiquetado externo, puedes ejecutar `python generar_preanotaciones.py` previamente.*

## Paso 3: Optimización de Hiperparámetros (Opcional)

Si deseas encontrar la mejor configuración de entrenamiento para el modelo y mejorar su precisión (mAP), puedes ejecutar la búsqueda de hiperparámetros. Ten en cuenta que este paso puede demorar varias horas dependiendo del hardware.

1.  Ejecuta el script de hiperparámetros:
    ```bash
    python Hiperparametros_yolo.py
    ```

## Paso 4: Entrenamiento del Modelo YOLO

Una vez que el dataset está listo, puedes proceder a entrenar la red neuronal.

1.  Ejecuta el script principal de entrenamiento:
    ```bash
    python entrenar_yolo.py
    ```
2.  El proceso guardará diferentes métricas y los pesos del modelo en la subcarpeta `runs/train/...`. El modelo con mejor rendimiento se guardará como `best.pt`.
    *Nota: Si por alguna razón el entrenamiento se corta o detiene, puedes reanudarlo ejecutando `python continuar_entrenamiento.py`.*

## Paso 5: Ejecución del Visualizador Pedagógico

Una vez que tengas un modelo entrenado (`best.pt`), puedes utilizar la herramienta interactiva para evaluar imágenes nuevas y visualizar las recomendaciones de la norma NCh3322.

1.  Asegúrate de que los pesos de tu modelo entrenado (`best.pt`) estén en la ruta correcta a la que apunta el visualizador.
2.  Navega a la carpeta del visualizador:
    ```bash
    cd ../visualizador
    ```
3.  Ejecuta el script del visualizador:
    ```bash
    python visualizador.py
    ```
4.  El script generará el análisis sobre una imagen de prueba, creará un dashboard interactivo en formato HTML y, típicamente, abrirá tu navegador web por defecto para mostrar los resultados y las recomendaciones de reciclaje.
