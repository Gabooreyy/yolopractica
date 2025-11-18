"""
Hace predicciones con el modelo entrenado
"""

from ultralytics import YOLO
import os
from pathlib import Path

def buscar_modelo():
    """Busca el modelo entrenado"""
    posibles = [
        'runs/detect/aguila_detector/weights/best.pt',
        'runs/detect/aguila_detector2/weights/best.pt',
        'runs/detect/aguila_detector3/weights/best.pt',
    ]
    
    for ruta in posibles:
        if os.path.exists(ruta):
            return ruta
    
    # Buscar en runs/detect/
    if os.path.exists('runs/detect'):
        for carpeta in os.listdir('runs/detect'):
            ruta_modelo = os.path.join('runs/detect', carpeta, 'weights', 'best.pt')
            if os.path.exists(ruta_modelo):
                return ruta_modelo
    
    return None

def predecir(ruta_modelo, origen='images', confianza=0.25):
    """Hace predicciones"""
    
    print("=" * 70)
    print("🔮 DETECCIÓN DE ÁGUILAS")
    print("=" * 70)
    
    print(f"\n📥 Cargando modelo: {ruta_modelo}")
    modelo = YOLO(ruta_modelo)
    print("   ✅ Modelo cargado\n")
    
    # Crear carpeta de resultados
    carpeta_salida = 'predictions'
    Path(carpeta_salida).mkdir(exist_ok=True)
    
    print(f"🔍 Analizando imágenes desde: {origen}")
    print(f"   Confianza mínima: {confianza}")
    print(f"   Guardando en: {carpeta_salida}/\n")
    
    # Hacer predicciones
    resultados = modelo.predict(
        source=origen,
        conf=confianza,
        save=True,
        project=carpeta_salida,
        name='detecciones',
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=2
    )
    
    # Analizar resultados
    print("\n📊 RESULTADOS:")
    print("-" * 70)
    
    total_detecciones = 0
    imagenes_con_aguilas = 0
    
    for resultado in resultados:
        boxes = resultado.boxes
        n_aguilas = len(boxes)
        
        if n_aguilas > 0:
            imagenes_con_aguilas += 1
            total_detecciones += n_aguilas
            
            nombre_img = os.path.basename(resultado.path)
            print(f"   🦅 {nombre_img}: {n_aguilas} águila(s)")
            
            for j, box in enumerate(boxes):
                conf = box.conf[0].item()
                print(f"      - Detección {j+1}: {conf:.2%} confianza")
    
    print("-" * 70)
    print(f"\n✅ RESUMEN:")
    print(f"   - Imágenes procesadas: {len(resultados)}")
    print(f"   - Imágenes con águilas: {imagenes_con_aguilas}")
    print(f"   - Total águilas detectadas: {total_detecciones}")
    if len(resultados) > 0:
        print(f"   - Promedio: {total_detecciones/len(resultados):.2f} águilas/imagen")
    
    print(f"\n📁 Resultados guardados en: {os.path.abspath(carpeta_salida)}/detecciones/")
    
    return resultados

def menu_interactivo(ruta_modelo):
    """Menú para elegir qué analizar"""
    print("\n🎮 MODO INTERACTIVO")
    print("=" * 70)
    print("Opciones:")
    print("  1. Analizar todas las imágenes de 'images/'")
    print("  2. Analizar una imagen específica")
    print("  3. Analizar imágenes de validación")
    print("  4. Salir")
    print()
    
    while True:
        opcion = input("Elige una opción (1-4): ").strip()
        
        if opcion == '1':
            predecir(ruta_modelo, origen='images')
            break
        elif opcion == '2':
            ruta = input("Ruta de la imagen: ").strip()
            if os.path.exists(ruta):
                predecir(ruta_modelo, origen=ruta)
            else:
                print(f"❌ No existe: {ruta}")
                continue
            break
        elif opcion == '3':
            if os.path.exists('dataset/images/val'):
                predecir(ruta_modelo, origen='dataset/images/val')
            else:
                print("❌ No existe dataset/images/val")
                continue
            break
        elif opcion == '4':
            print("👋 ¡Hasta luego!")
            return
        else:
            print("❌ Opción inválida")

def main():
    # Buscar modelo
    ruta_modelo = buscar_modelo()
    
    if ruta_modelo is None:
        print("=" * 70)
        print("❌ NO SE ENCONTRÓ EL MODELO ENTRENADO")
        print("=" * 70)
        print("\nAsegúrate de haber entrenado el modelo:")
        print("   python 02_entrenar.py")
        print("\nEl modelo debe estar en: runs/detect/aguila_detector/weights/best.pt")
        return
    
    print(f"✅ Modelo encontrado: {ruta_modelo}\n")
    
    menu_interactivo(ruta_modelo)
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()

