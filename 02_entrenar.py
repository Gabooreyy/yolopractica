"""
Entrena el modelo YOLO con las imágenes de águilas
"""

from ultralytics import YOLO
import os
import torch

def verificar_requisitos():
    """Verifica que todo esté listo"""
    print("🔍 Verificando requisitos...")
    
    errores = []
    
    if not os.path.exists('dataset.yaml'):
        errores.append("❌ No existe 'dataset.yaml'. Ejecuta: python 01_convertir_yolo.py")
    
    carpetas = ['dataset/images/train', 'dataset/images/val', 
                'dataset/labels/train', 'dataset/labels/val']
    
    for carpeta in carpetas:
        if not os.path.exists(carpeta):
            errores.append(f"❌ No existe la carpeta: {carpeta}")
    
    if os.path.exists('dataset/images/train'):
        n_imgs = len([f for f in os.listdir('dataset/images/train') 
                      if f.endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        if n_imgs == 0:
            errores.append("❌ No hay imágenes en dataset/images/train")
        else:
            print(f"   ✅ {n_imgs} imágenes de entrenamiento")
    
    if os.path.exists('dataset/images/val'):
        n_imgs = len([f for f in os.listdir('dataset/images/val') 
                      if f.endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        if n_imgs == 0:
            errores.append("❌ No hay imágenes en dataset/images/val")
        else:
            print(f"   ✅ {n_imgs} imágenes de validación")
    
    if torch.cuda.is_available():
        print(f"   ✅ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"   ℹ️  CPU (será más lento)")
    
    if errores:
        print("\n❌ ERRORES:")
        for error in errores:
            print(f"   {error}")
        return False
    
    print("   ✅ Todo listo\n")
    return True

def entrenar_modelo(epochs=50, img_size=640, batch=8):
    """Entrena el modelo YOLO"""
    
    print("=" * 70)
    print("🦅 ENTRENAMIENTO DEL MODELO YOLO - ÁGUILAS")
    print("=" * 70)
    
    if not verificar_requisitos():
        return
    
    print("📋 CONFIGURACIÓN:")
    print(f"   - Modelo: YOLOv8n (nano)")
    print(f"   - Épocas: {epochs}")
    print(f"   - Tamaño de imagen: {img_size}x{img_size}")
    print(f"   - Batch size: {batch}")
    print()
    
    # Cargar modelo
    print("📥 Descargando modelo YOLOv8n...")
    modelo = YOLO('yolov8n.pt')
    print("   ✅ Modelo cargado\n")
    
    # Entrenar
    print("🚀 INICIANDO ENTRENAMIENTO...")
    print("   (Esto puede tomar varios minutos)")
    print("-" * 70)
    
    try:
        resultados = modelo.train(
            data='dataset.yaml',
            epochs=epochs,
            imgsz=img_size,
            batch=batch,
            name='aguila_detector',
            patience=20,
            save=True,
            plots=True,
            verbose=True,
            device=0 if torch.cuda.is_available() else 'cpu'
        )
        
        print("-" * 70)
        print("\n✅ ¡ENTRENAMIENTO COMPLETADO!")
        print(f"\n📁 Resultados guardados en: runs/detect/aguila_detector")
        print(f"   🎯 Modelo: runs/detect/aguila_detector/weights/best.pt")
        print(f"   📈 Gráficos: runs/detect/aguila_detector/*.png")
        
        # Validar
        print("\n🔍 Validando modelo...")
        metricas = modelo.val()
        
        print("\n📊 MÉTRICAS:")
        print(f"   - mAP50: {metricas.box.map50:.3f}")
        print(f"   - mAP50-95: {metricas.box.map:.3f}")
        print(f"   - Precisión: {metricas.box.mp:.3f}")
        print(f"   - Recall: {metricas.box.mr:.3f}")
        
        print("\n📌 SIGUIENTE PASO:")
        print("   Ejecuta: python 03_predecir.py")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        return
    
    print("\n" + "=" * 70)

def main():
    # Configuración (puedes cambiar estos valores)
    EPOCHS = 50       # Número de épocas
    IMG_SIZE = 640    # Tamaño de imagen
    BATCH_SIZE = 8    # Batch size
    
    print("\n⚙️  CONFIGURACIÓN:")
    print(f"   EPOCHS = {EPOCHS}")
    print(f"   IMG_SIZE = {IMG_SIZE}")
    print(f"   BATCH_SIZE = {BATCH_SIZE}")
    print()
    
    respuesta = input("¿Iniciar entrenamiento? (Enter para continuar / 'n' para cancelar): ")
    
    if respuesta.lower() == 'n':
        print("❌ Entrenamiento cancelado")
        return
    
    entrenar_modelo(epochs=EPOCHS, img_size=IMG_SIZE, batch=BATCH_SIZE)

if __name__ == "__main__":
    main()

