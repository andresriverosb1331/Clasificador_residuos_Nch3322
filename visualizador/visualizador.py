import os
import sys
import glob
import shutil
import webbrowser
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# 1. Definición de rutas del proyecto
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_WEIGHTS = PROJECT_DIR / "Modelo_entrenamiento" / "runs" / "yolov8s_Entrenamiento_FINAL" / "weights" / "best.pt"
TEST_IMAGES_DIR = PROJECT_DIR / "Modelo_entrenamiento" / "Yolo_dataset" / "images" / "test"

# Colores de la norma NCh3322 en formato BGR (OpenCV) y Hexadecimal (CSS)
COLORES_NCH3322 = {
    "amarillo": {
        "bgr": (0, 215, 255),      # Gold / Amarillo (#FFD700)
        "hex": "#FFD700",
        "nombre": "Amarillo",
        "instruccion": '<div class="action-badges"><span class="action-badge">🧴 Quitar Tapa</span><span class="action-badge">🏷️ Quitar Etiqueta</span><span class="action-badge">🧽 Lavar y Secar</span><span class="action-badge">📦 Aplastar</span></div>'
    },
    "azul": {
        "bgr": (255, 144, 30),     # DodgerBlue / Azul (#1E90FF)
        "hex": "#1E90FF",
        "nombre": "Azul",
        "instruccion": '<div class="action-badges"><span class="action-badge">🧽 Seco y Limpio</span><span class="action-badge">🏷️ Quitar Cintas</span><span class="action-badge">📦 Aplanar</span></div>'
    },
    "beige": {
        "bgr": (140, 180, 210),    # Tan / Beige (#D2B48C)
        "hex": "#D2B48C",
        "nombre": "Beige",
        "instruccion": '<div class="action-badges"><span class="action-badge">🧽 Enjuagar</span><span class="action-badge">📦 Aplastar</span><span class="action-badge">🧴 Quitar Tapa</span></div>'
    },
    "cafe": {
        "bgr": (19, 69, 139),      # SaddleBrown / Café (#8B4513)
        "hex": "#8B4513",
        "nombre": "Café",
        "instruccion": '<div class="action-badges"><span class="action-badge">🌱 Solo Orgánicos</span><span class="action-badge">🚫 Sin Bolsas</span></div>'
    },
    "gris_claro": {
        "bgr": (192, 192, 192),    # Silver / Gris Claro (#C0C0C0)
        "hex": "#C0C0C0",
        "nombre": "Gris Claro",
        "instruccion": '<div class="action-badges"><span class="action-badge">🧽 Enjuagar</span><span class="action-badge">📦 Aplastar Latas</span></div>'
    },
    "gris_oscuro": {
        "bgr": (79, 79, 79),       # Charcoal / Gris Oscuro (#4F4F4F)
        "hex": "#4F4F4F",
        "nombre": "Gris Oscuro",
        "instruccion": '<div class="action-badges"><span class="action-badge">🗑️ Basura General</span></div>'
    },
    "verde": {
        "bgr": (34, 139, 34),      # ForestGreen / Verde (#228B22)
        "hex": "#228B22",
        "nombre": "Verde",
        "instruccion": '<div class="action-badges"><span class="action-badge">🧴 Quitar Tapa</span><span class="action-badge">🧽 Enjuagar</span><span class="action-badge">🚫 Sin Romper</span></div>'
    }
}

# Mapeo de índices de clases del modelo a la categoría NCh3322
MAPEO_CLASES = {
    0: "gris_oscuro",   # PEBD (Plásticos flexibles) -> Por defecto a Gris Oscuro (Basura)
    1: "gris_oscuro",   # PP (Plásticos rígidos) -> Por defecto a Gris Oscuro (Basura)
    2: "amarillo",      # amarillo (Plásticos / PET) -> Amarillo
    3: "azul",          # azul (Papel/Cartón)
    4: "beige",         # beige (Tetra Pak)
    5: "cafe",          # cafe (Orgánico)
    6: "gris_claro",    # gris_claro (Metales)
    7: "gris_oscuro",   # gris_oscuro (Desechables)
    8: "verde"          # verde (Vidrio)
}

def inicializar_carpeta():
    """
    Verifica si existen imágenes de prueba en la carpeta visualizador.
    Si no existen, copia un par de imágenes del set de prueba (test) de YOLO
    para que la ejecución inmediata sea exitosa.
    """
    imagenes_locales = glob.glob(str(SCRIPT_DIR / "*.jpg")) + \
                       glob.glob(str(SCRIPT_DIR / "*.jpeg")) + \
                       glob.glob(str(SCRIPT_DIR / "*.png"))
    
    if not imagenes_locales:
        print("[AVISO] No se encontraron imágenes en la carpeta 'visualizador'.")
        if TEST_IMAGES_DIR.exists():
            print("Copiando imágenes reales de prueba desde el dataset...")
            test_files = list(TEST_IMAGES_DIR.glob("*.jpg"))
            if test_files:
                # Copiar un par de ejemplos ilustrativos
                for f in test_files[:3]:
                    shutil.copy2(f, SCRIPT_DIR / f.name)
                print(f"[OK] Se han copiado {min(3, len(test_files))} imágenes de prueba reales a: {SCRIPT_DIR}")
            else:
                print("[ERROR] No se encontraron archivos .jpg en el dataset de prueba.")
        else:
            print("[AVISO] No se encontró el dataset en la ruta predeterminada.")
            print("Por favor, sube una imagen de prueba (ej. 'foto_prueba.jpg') en esta carpeta.")

def seleccionar_imagen():
    """
    Retorna la primera imagen válida en la carpeta visualizador para procesar.
    Prioriza las que tengan 'plastic' o 'bottle' si las hay para mostrar la instrucción de la botella.
    """
    extensiones = ("*.jpg", "*.jpeg", "*.png")
    archivos = []
    for ext in extensiones:
        archivos.extend(glob.glob(str(SCRIPT_DIR / ext)))
    
    # Filtrar archivos autogenerados para no reprocesarlos
    archivos = [a for a in archivos if "resultado_anotado" not in a]
    
    if not archivos:
        return None
    
    # Intentar buscar una que contenga 'plastic' para una demostración pedagógica ideal
    for a in archivos:
        if "plastic" in a.lower() or "botella" in a.lower():
            return Path(a)
            
    return Path(archivos[0])

def procesar_y_anotar(imagen_path, modelo_path):
    """
    Carga el modelo YOLO, realiza la inferencia sobre la imagen y dibuja
    cajas con numeración secuencial (1, 2, ...) y colores de la NCh3322.
    """
    print(f"\n=========================================================")
    print(f" Procesando imagen: {imagen_path.name}")
    print(f" Usando modelo: {modelo_path.name}")
    print(f"=========================================================")

    # Cargar modelo YOLO
    try:
        model = YOLO(str(modelo_path))
    except Exception as e:
        print(f"[ERROR] No se pudo cargar el modelo YOLO desde {modelo_path}.")
        print(f"Detalle: {e}")
        sys.exit(1)

    # Inferencia
    # Confianza mínima para considerarlo un objeto detectado
    conf_minima = 0.25
    # Confianza alta para catalogarlo con seguridad en su contenedor asignado
    conf_segura = 0.45 
    
    results = model(str(imagen_path), conf=conf_minima)[0]
    
    # Cargar la imagen original en OpenCV
    img = cv2.imread(str(imagen_path))
    if img is None:
        print(f"[ERROR] No se pudo leer la imagen en {imagen_path}")
        sys.exit(1)
        
    img_anotada = img.copy()
    
    detecciones = []
    contador = 1
    
    # Extraer cajas y puntuaciones
    boxes = results.boxes
    for box in boxes:
        # Coordenadas
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        clase_id = int(box.cls[0])
        
        # Lógica de categorización y Fallback
        # Si la confianza es menor al umbral seguro, cae automáticamente en gris_oscuro (Desechable)
        if conf < conf_segura:
            categoria_nch = "gris_oscuro"
            motivo_fallback = True
        else:
            categoria_nch = MAPEO_CLASES.get(clase_id, "gris_oscuro")
            motivo_fallback = False
            
        color_info = COLORES_NCH3322[categoria_nch]
        color_bgr = color_info["bgr"]
        color_hex = color_info["hex"]
        nombre_tarro = color_info["nombre"]
        
        # Asignar insignias personalizadas por tipo de residuo para evitar confusiones
        if clase_id == 0 and not motivo_fallback:    # PEBD
            instruccion = '<div class="action-badges"><span class="action-badge">🗑️ Basura General</span><span class="action-badge">⚠️ Especial PEBD</span></div>'
        elif clase_id == 1 and not motivo_fallback:  # PP
            instruccion = '<div class="action-badges"><span class="action-badge">🗑️ Basura General</span><span class="action-badge">⚠️ Especial PP</span></div>'
        else:
            instruccion = color_info["instruccion"]
        
        if motivo_fallback:
            instruccion = (f'<div class="action-badges">'
                           f'<span class="action-badge">⚠️ Duda ({conf:.0%})</span>'
                           f'<span class="action-badge">🗑️ Basura General</span>'
                           f'</div>')
        
        # 1. Dibujar el rectángulo con borde grueso
        cv2.rectangle(img_anotada, (x1, y1), (x2, y2), color_bgr, 3)
        
        # 2. Dibujar el badge circular con el número correlativo
        # Dibujamos un círculo sólido como fondo
        badge_radius = 16
        center_x = x1 + badge_radius + 5
        center_y = y1 + badge_radius + 5
        
        # Asegurarse de que el badge no se dibuje fuera de la imagen
        center_x = max(badge_radius + 5, min(img_anotada.shape[1] - badge_radius - 5, center_x))
        center_y = max(badge_radius + 5, min(img_anotada.shape[0] - badge_radius - 5, center_y))
        
        cv2.circle(img_anotada, (center_x, center_y), badge_radius, color_bgr, -1)
        # Dibujamos un contorno blanco muy fino para el badge
        cv2.circle(img_anotada, (center_x, center_y), badge_radius, (255, 255, 255), 1)
        
        # Escribir el número correlativo en blanco y centrado
        texto = str(contador)
        text_size = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, 0.6, 2)[0]
        text_x = center_x - text_size[0] // 2
        text_y = center_y + text_size[1] // 2
        cv2.putText(img_anotada, texto, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
        
        # Guardar metadatos para el reporte HTML
        detecciones.append({
            "id": contador,
            "clase_detectada": results.names[clase_id],
            "confianza": conf,
            "categoria_nch": categoria_nch,
            "nombre_tarro": nombre_tarro,
            "color_hex": color_hex,
            "instruccion": instruccion,
            "is_fallback": motivo_fallback
        })
        
        print(f" -> Detectado {contador}: {results.names[clase_id]} (Conf: {conf:.2%}) ->{nombre_tarro}")
        contador += 1
        
    # Guardar imagen resultante
    output_img_path = SCRIPT_DIR / "resultado_anotado.jpg"
    cv2.imwrite(str(output_img_path), img_anotada)
    print(f"\n[OK] Imagen anotada guardada en: {output_img_path.name}")
    
    return detecciones, output_img_path

def generar_html_dashboard(original_img_path, anotada_img_path, detecciones):
    """
    Crea un dashboard HTML premium interactivo (Glassmorphism, Outfit/Inter fonts, transitions)
    con la guía pedagógica y los consejos detallados de reciclaje, optimizado para tablets,
    dispositivos móviles y pantallas táctiles pequeñas.
    """
    html_path = SCRIPT_DIR / "resultado_dashboard.html"
    
    # Crear filas de la tabla
    filas_html = ""
    if not detecciones:
        filas_html = """
        <tr>
            <td colspan="3" class="no-detect text-center py-5">
                <span class="fs-4">🔍 No se detectaron materiales en esta imagen.</span><br>
                <small class="text-muted">Intenta subiendo una imagen más clara o con mejor iluminación.</small>
            </td>
        </tr>
        """
    else:
        for det in detecciones:
            alert_class = "fallback-row" if det["is_fallback"] else ""
            badge_style = f"background-color: {det['color_hex']}; color: {'#000' if det['categoria_nch'] == 'amarillo' or det['categoria_nch'] == 'beige' or det['categoria_nch'] == 'gris_claro' else '#fff'};"
            
            filas_html += f"""
            <tr class="item-row {alert_class}" data-id="{det['id']}">
                <td class="td-num text-center">
                    <span class="badge-num" style="{badge_style}">{det['id']}</span>
                </td>
                <td class="td-contenedor font-weight-bold">
                    <span class="tarro-pill" style="border-left: 5px solid {det['color_hex']};">
                        Contenedor {det['nombre_tarro']}
                    </span>
                    <span class="conf-badge">{det['confianza']:.0%}</span>
                </td>
                <td class="instruccion-td">
                    {det['instruccion']}
                </td>
            </tr>
            """

    # Generar advertencias dinámicas (Warnings) para niños según las detecciones de la IA
    alertas_html = ""
    hay_pp_o_pebd = any(d["clase_detectada"].upper() in ["PP", "PEBD"] for d in detecciones)
    
    if hay_pp_o_pebd:
        alertas_html = """
        <div class="alert-premium warning-box shadow-lg mt-4">
            <div class="alert-icon">⚠️</div>
            <div class="alert-content">
                <h5>¿Potes de Yogur o Bolsas de Snack? (Plásticos PP/PEBD)</h5>
                <p>¡Atención! Los potes de yogur o las bolsas de papas fritas y galletas son plásticos especiales. <strong>¡Pregunta en tu colegio si los reciclan!</strong> Si no cuentan con un contenedor especial para estos plásticos, debes arrojarlos al contenedor <strong>Gris Oscuro (Basura General)</strong></p>
            </div>
        </div>
        """
    else:
        alertas_html = """
        <div class="alert-premium shadow-lg mt-4">
            <div class="alert-icon">💡</div>
            <div class="alert-content">
                <h5>¡Regla de Oro del Reciclaje! 🌟</h5>
                <p>Recuerda que para poder reciclar cualquier envase, este debe estar siempre <strong>limpio, seco y aplastado</strong>. Si un envase reciclable está muy sucio con restos de comida o grasa, es mejor tirarlo al tarro <strong>Gris Oscuro (Basura General)</strong> para no dañar los demás residuos que sí están limpios.</p>
            </div>
        </div>
        """

    # Diseño HTML estructurado optimizado para pantallas pequeñas
    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-dark: #0f172a;
            --bg-card: rgba(30, 41, 59, 0.7);
            --border-card: rgba(255, 255, 255, 0.08);
            --text-light: #f8fafc;
            --text-muted: #94a3b8;
            --primary-glow: rgba(59, 130, 246, 0.5);
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            -webkit-tap-highlight-color: transparent;
        }}

        body {{
            background: linear-gradient(135deg, #090d16 0%, #0f172a 50%, #1e1b4b 100%);
            color: var(--text-light);
            font-family: 'Inter', sans-serif;
            min-height: 100vh;
            padding: 1.5rem 0.75rem;
            line-height: 1.5;
        }}

        header {{
            text-align: center;
            margin-bottom: 2rem;
            padding: 0 0.5rem;
        }}

        h1 {{
            font-family: 'Outfit', sans-serif;
            font-size: clamp(1.8rem, 6vw, 2.6rem);
            font-weight: 800;
            background: linear-gradient(to right, #60a5fa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.35rem;
            letter-spacing: -0.03em;
        }}

        .subtitle {{
            color: var(--text-muted);
            font-size: clamp(0.9rem, 3.5vw, 1.1rem);
            font-weight: 400;
        }}

        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(52, 211, 153, 0.1);
            border: 1px solid rgba(52, 211, 153, 0.3);
            color: #34d399;
            padding: 5px 14px;
            border-radius: 100px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-top: 0.75rem;
        }}

        .status-dot {{
            width: 7px;
            height: 7px;
            background-color: #10b981;
            border-radius: 50%;
            box-shadow: 0 0 10px #10b981;
            animation: pulse 1.8s infinite;
        }}

        @keyframes pulse {{
            0% {{ transform: scale(0.95); opacity: 0.5; }}
            50% {{ transform: scale(1.1); opacity: 1; }}
            100% {{ transform: scale(0.95); opacity: 0.5; }}
        }}

        .main-container {{
            max-width: 1200px;
            margin: 0 auto;
            display: grid;
            grid-template-columns: 1.15fr 1.25fr;
            gap: 1.5rem;
        }}

        @media (max-width: 900px) {{
            .main-container {{
                grid-template-columns: 1fr;
                gap: 1.25rem;
            }}
            body {{
                padding: 1rem 0.5rem;
            }}
        }}

        .panel {{
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: 20px;
            padding: 1.25rem;
            backdrop-filter: blur(16px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
            display: flex;
            flex-direction: column;
        }}

        .panel-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 1.25rem;
            color: #f1f5f9;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            padding-bottom: 0.6rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}

        /* Panel izquierdo - Imágenes */
        .image-viewer {{
            position: relative;
            background: #020617;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.05);
            display: flex;
            justify-content: center;
            align-items: center;
            margin-bottom: 1rem;
            flex-grow: 1;
        }}

        .image-viewer img {{
            width: 100%;
            height: auto;
            max-height: clamp(280px, 50vh, 480px);
            object-fit: contain;
            display: block;
            transition: transform 0.3s ease;
        }}

        .toggle-btn {{
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #fff;
            padding: 8px 14px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.85rem;
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            transition: all 0.2s ease;
        }}

        .toggle-btn:hover, .toggle-btn:active {{
            background: rgba(255, 255, 255, 0.2);
            transform: translateY(-1px);
        }}

        /* Panel derecho - Leyenda y Recomendaciones */
        .table-container {{
            overflow-x: auto;
            flex-grow: 1;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
        }}

        th {{
            font-family: 'Outfit', sans-serif;
            font-size: 0.9rem;
            color: var(--text-muted);
            padding: 0.75rem;
            border-bottom: 2px solid rgba(255, 255, 255, 0.08);
            font-weight: 600;
        }}

        td {{
            padding: 0.85rem 0.75rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 0.9rem;
            vertical-align: middle;
        }}

        .item-row {{
            transition: all 0.25s ease;
        }}

        .item-row:hover {{
            background: rgba(255, 255, 255, 0.03);
        }}

        .fallback-row {{
            background: rgba(239, 68, 68, 0.02);
        }}

        .badge-num {{
            display: inline-flex;
            justify-content: center;
            align-items: center;
            width: 28px;
            height: 28px;
            border-radius: 50%;
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 0.95rem;
            box-shadow: 0 3px 8px rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.3);
        }}

        .conf-badge {{
            display: inline-block;
            font-size: 0.7rem;
            padding: 1px 5px;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-muted);
            margin-left: 5px;
            font-weight: 500;
        }}

        .tarro-pill {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 6px;
            background: rgba(255, 255, 255, 0.04);
            font-weight: 600;
            font-size: 0.8rem;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
            white-space: nowrap;
        }}

        .instruccion-td {{
            color: #cbd5e1;
            font-size: 0.85rem;
            max-width: 380px;
            line-height: 1.45;
        }}

        /* Badge de acción rápida (íconos) para niños */
        .action-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 2px;
        }}

        .action-badge {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.12);
            padding: 5px 10px;
            border-radius: 8px;
            font-size: 0.82rem;
            font-weight: 700;
            color: #f1f5f9;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.15);
            transition: all 0.2s ease;
        }}

        /* Banners de Alerta */
        .alert-premium {{
            background: linear-gradient(135deg, rgba(234, 179, 8, 0.1) 0%, rgba(202, 138, 4, 0.03) 100%);
            border: 1px solid rgba(234, 179, 8, 0.28);
            border-radius: 16px;
            padding: 1rem 1.25rem;
            display: flex;
            gap: 0.75rem;
            align-items: flex-start;
        }}

        /* Caja de Advertencias Especiales */
        .alert-premium.warning-box {{
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(220, 38, 38, 0.03) 100%);
            border: 1px solid rgba(239, 68, 68, 0.35);
        }}

        .alert-premium.warning-box h5 {{
            color: #fca5a5;
        }}

        .alert-icon {{
            font-size: 1.5rem;
            background: rgba(234, 179, 8, 0.12);
            border-radius: 10px;
            width: 38px;
            height: 38px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}

        .alert-premium.warning-box .alert-icon {{
            background: rgba(239, 68, 68, 0.15);
        }}

        .alert-content h5 {{
            font-family: 'Outfit', sans-serif;
            color: #fef08a;
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }}

        .alert-content p {{
            color: #e2e8f0;
            font-size: 0.85rem;
            line-height: 1.5;
        }}

        .footer-text {{
            text-align: center;
            color: var(--text-muted);
            font-size: 0.8rem;
            margin-top: 2rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            padding-top: 1rem;
        }}

        /* 📱 RESPONSIVIDAD EXTREMA */
        @media (max-width: 768px) {{
            table, thead, tbody, th, td, tr {{
                display: block;
            }}
            
            thead {{
                display: none;
            }}
            
            tr.item-row {{
                background: rgba(30, 41, 59, 0.4);
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 16px;
                padding: 1rem;
                margin-bottom: 0.75rem;
            }}
            
            td {{
                padding: 0.35rem 0 !important;
                border: none !important;
                display: flex;
                align-items: center;
                gap: 8px;
            }}
            
            td.td-num {{
                float: left;
                width: auto !important;
                padding-right: 4px !important;
            }}
            
            td.td-contenedor {{
                float: left;
                width: auto !important;
            }}
            
            td.instruccion-td {{
                clear: both;
                display: block !important;
                width: 100% !important;
                color: #cbd5e1;
                margin-top: 0.6rem;
                border-top: 1px solid rgba(255, 255, 255, 0.06) !important;
                padding-top: 0.6rem !important;
            }}
        }}
    </style>
</head>
<body>

    <main class="main-container">
        <section class="panel">
            <div class="panel-title">
                <span>Resultado de Detección</span>
                <button class="toggle-btn" id="toggleImage">Ver Original</button>
            </div>
            <div class="image-viewer">
                <img src="{anotada_img_path.name}" id="displayImg" alt="Resultados del Modelo">
            </div>
        </section>

        <section class="panel">
            <div class="panel-title">
                <span>Guía Educativa de Reciclaje</span>
            </div>
            
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th class="text-center" style="width: 60px;">N°</th>
                            <th>Contenedor Asignado</th>
                            <th>¿Qué debes hacer? (Tareas Rápidas)</th>
                        </tr>
                    </thead>
                    <tbody>
                        {filas_html}
                    </tbody>
                </table>
            </div>

            {alertas_html}
        </section>
    </main>

    <script>
        const btn = document.getElementById('toggleImage');
        const img = document.getElementById('displayImg');
        const anotadaSrc = "{anotada_img_path.name}";
        const originalSrc = "{original_img_path.name}";
        let showingOriginal = false;

        btn.addEventListener('click', () => {{
            if (showingOriginal) {{
                img.src = anotadaSrc;
                btn.textContent = "Ver Original";
                showingOriginal = false;
            }} else {{
                img.src = originalSrc;
                btn.textContent = "Ver Detecciones";
                showingOriginal = true;
            }}
        }});
    </script>
</body>
</html>
"""
    
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"[OK] Reporte interactivo HTML guardado en: {html_path.name}")
    return html_path

def main():
    # Asegurar que existan imágenes en el directorio de trabajo
    inicializar_carpeta()
    
    # Seleccionar la imagen a analizar
    img_path = seleccionar_imagen()
    if img_path is None:
        print("[ERROR] No hay imágenes de prueba en la carpeta 'visualizador'.")
        print("Sube un archivo .jpg o .png y vuelve a ejecutar el programa.")
        sys.exit(1)
        
    # Verificar existencia de pesos
    if not MODEL_WEIGHTS.exists():
        print(f"[ERROR] No se encontraron los pesos en: {MODEL_WEIGHTS}")
        print("Por favor, asegúrate de que el modelo haya finalizado su entrenamiento")
        print("y que la ruta del proyecto esté correctamente configurada.")
        sys.exit(1)
        
    # Procesar la imagen
    detecciones, output_img = procesar_y_anotar(img_path, MODEL_WEIGHTS)
    
    # Generar el dashboard HTML interactivo
    html_report = generar_html_dashboard(img_path, output_img, detecciones)
    
    # Abrir el navegador con el dashboard automáticamente
    print("\nAbriendo el reporte interactivo en el navegador de Internet...")
    webbrowser.open(str(html_report))
    
    print("\n=========================================================")
    print(" ¡Visualización Completada con Éxito! ")
    print("=========================================================")

if __name__ == "__main__":
    main()
