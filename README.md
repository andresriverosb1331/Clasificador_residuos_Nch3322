# Repositorio de Código - Memoria de Título

**Autor:** Andrés Riveros Bueno

Este repositorio contiene los archivos y scripts desarrollados como parte del trabajo de memoria para la clasificación y separación de residuos según la norma chilena NCh3322 utilizando visión por computadora (YOLOv8).

El proyecto se divide principalmente en dos componentes: el entrenamiento del modelo de detección de objetos y la herramienta interactiva de visualización pedagógica.

## Estructura del Repositorio

### 1. Carpeta `Modelo_entrenamiento`
Esta carpeta contiene todos los scripts y recursos necesarios para la preparación de los datos y el entrenamiento del modelo YOLOv8.

**Archivos principales `.py`:**
*   **`preparar_dataset.py`**: Script encargado de estructurar y formatear las imágenes y etiquetas originales para que sean compatibles con el formato requerido por YOLOv8.
*   **`generar_preanotaciones.py`**: Utilidad para generar pre-anotaciones (posiblemente para ser importadas en Label Studio u otra herramienta de etiquetado) a partir de los datos existentes.
*   **`Hiperparametros_yolo.py`**: Script diseñado para la búsqueda y optimización de hiperparámetros de YOLOv8, permitiendo encontrar la configuración que maximiza el rendimiento del modelo en este dataset específico.
*   **`entrenar_yolo.py`**: El script principal de entrenamiento. Carga el dataset preparado y entrena el modelo YOLOv8 (por ejemplo, `yolov8s.pt`), guardando los pesos resultantes (`best.pt`) para su uso posterior.
*   **`continuar_entrenamiento.py`**: Script auxiliar para reanudar un entrenamiento interrumpido desde el último punto de control guardado.

**Otros archivos importantes:**
*   `environment.yml` / `iniciar_entorno.bat`: Archivos para la creación y configuración del entorno virtual de Conda con todas las dependencias necesarias.

### 2. Carpeta `visualizador`
Esta carpeta contiene la herramienta interactiva diseñada con fines pedagógicos, la cual utiliza el modelo entrenado para clasificar residuos en imágenes y mostrar la información de forma amigable al usuario.

**Archivos principales `.py`:**
*   **`visualizador.py`**: Script de la aplicación. Carga el modelo entrenado (`best.pt`), realiza la inferencia sobre una imagen, dibuja las cajas delimitadoras utilizando los colores de la norma NCh3322 y genera un dashboard interactivo en HTML con recomendaciones de reciclaje (warnings y excepciones como los potes PP y bolsas PEBD).

---
*Este repositorio es entregado como aporte al desarrollo y validación de la solución propuesta en el trabajo de título de Andrés Riveros Bueno.*
