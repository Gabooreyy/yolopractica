"""
Interfaz Web para detectar águilas
Carga una imagen y el modelo te dice si hay águilas
"""

import gradio as gr
from ultralytics import YOLO
import os
from PIL import Image

# Buscar el modelo entrenado
def buscar_modelo():
    posibles = [
        'runs/detect/aguila_detector_mejorado/weights/best.pt',
        'runs/detect/aguila_detector/weights/best.pt',
        'runs/detect/aguila_detector2/weights/best.pt',
        'runs/detect/aguila_detector3/weights/best.pt',
    ]
    
    for ruta in posibles:
        if os.path.exists(ruta):
            return ruta
    
    if os.path.exists('runs/detect'):
        for carpeta in os.listdir('runs/detect'):
            ruta_modelo = os.path.join('runs/detect', carpeta, 'weights', 'best.pt')
            if os.path.exists(ruta_modelo):
                return ruta_modelo
    
    return None

# Cargar modelo
print("🔍 Buscando modelo...")
ruta_modelo = buscar_modelo()

if ruta_modelo is None:
    print("❌ ERROR: No se encontró el modelo entrenado")
    print("   Ejecuta primero: python 02_entrenar.py")
    exit(1)

print(f"✅ Cargando modelo: {ruta_modelo}")
modelo = YOLO(ruta_modelo)
print("✅ Modelo cargado exitosamente!\n")

# Función para predecir
def detectar_aguila(imagen):
    """
    Detecta águilas en la imagen cargada
    """
    if imagen is None:
        return None, "❌ No se cargó ninguna imagen"
    
    # Hacer predicción
    resultados = modelo.predict(
        source=imagen,
        conf=0.40,
        iou=0.5,
        save=False,
        verbose=False
    )
    
    resultado = resultados[0]
    boxes = resultado.boxes
    n_aguilas = len(boxes)
    
    # Crear imagen con detecciones
    img_con_boxes = resultado.plot()
    img_con_boxes = Image.fromarray(img_con_boxes)
    
    # Crear mensaje de resultado
    if n_aguilas == 0:
        mensaje = "❌ NO SE DETECTARON ÁGUILAS"
        color = "red"
    elif n_aguilas == 1:
        confianza = boxes[0].conf[0].item()
        mensaje = f"✅ ¡SÍ ES UN ÁGUILA!\n\nConfianza: {confianza:.1%}"
        color = "green"
    else:
        mensaje = f"✅ ¡SE DETECTARON {n_aguilas} ÁGUILAS!\n\n"
        for i, box in enumerate(boxes):
            confianza = box.conf[0].item()
            mensaje += f"Águila {i+1}: {confianza:.1%}\n"
        color = "green"
    
    # Formato HTML para el mensaje
    html_mensaje = f"""
    <div style="padding: 20px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; background-color: {color}; color: white;">
        {mensaje.replace(chr(10), '<br>')}
    </div>
    """
    
    return img_con_boxes, html_mensaje

# Crear interfaz web
with gr.Blocks(title="🦅 Detector de Águilas", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🦅 DETECTOR DE ÁGUILAS CON YOLO
    
    **Instrucciones:**
    1. Arrastra una imagen o haz clic para cargar
    2. El modelo analizará la imagen
    3. Te dirá si hay águilas y dónde están
    """)
    
    with gr.Row():
        with gr.Column():
            imagen_entrada = gr.Image(
                label="📷 Carga tu imagen aquí",
                type="pil",
                height=400
            )
            
            boton_analizar = gr.Button(
                "🔍 ANALIZAR IMAGEN",
                variant="primary",
                size="lg"
            )
        
        with gr.Column():
            imagen_salida = gr.Image(
                label="🎯 Resultado de la detección",
                height=400
            )
            
            resultado_texto = gr.HTML(
                label="📊 Resultado"
            )
    
    # Ejemplos
    gr.Markdown("### 📋 O prueba con estas imágenes de ejemplo:")
    gr.Examples(
        examples=[
            "images/Aguila_Mexicana.jpg",
            "images/aguila_real.jpg",
            "images/Aguila_calva_5.jpg",
        ],
        inputs=imagen_entrada,
        label="Ejemplos"
    )
    
    # Conectar el botón con la función
    boton_analizar.click(
        fn=detectar_aguila,
        inputs=imagen_entrada,
        outputs=[imagen_salida, resultado_texto]
    )
    
    gr.Markdown("""
    ---
    **Modelo:** YOLOv8n entrenado con 36 imágenes de águilas
    """)

# Lanzar la aplicación
if __name__ == "__main__":
    print("=" * 70)
    print("🚀 Iniciando aplicación web...")
    print("=" * 70)
    print("\n📱 La aplicación se abrirá en tu navegador")
    print("🌐 URL: http://localhost:7860")
    print("\n⚠️  Para detener la aplicación: Ctrl + C")
    print("=" * 70)
    
    demo.launch(
        server_name="localhost",
        server_port=7860,
        share=False,
        show_error=True
    )

