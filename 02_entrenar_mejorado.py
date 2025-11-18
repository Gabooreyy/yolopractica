"""
RE-ENTRENAMIENTO mejorado del modelo YOLO
"""

from ultralytics import YOLO
import torch

def entrenar_mejorado():
    print("=" * 70)
    print("🦅 RE-ENTRENAMIENTO MEJORADO")
    print("=" * 70)
    
    print("\n📥 Cargando modelo YOLOv8n...")
    modelo = YOLO('yolov8n.pt')
    print("   ✅ Modelo cargado\n")
    
    print("🚀 INICIANDO ENTRENAMIENTO MEJORADO...")
    print("   Configuración optimizada para mejor precisión")
    print("-" * 70)
    
    try:
        resultados = modelo.train(
            data='dataset.yaml',
            epochs=100,           # Más épocas
            imgsz=640,
            batch=4,              # Batch más pequeño para mejor aprendizaje
            patience=50,          # Más paciencia (sin early stopping tan rápido)
            name='aguila_detector_mejorado',
            save=True,
            plots=True,
            verbose=True,
            device=0 if torch.cuda.is_available() else 'cpu',
            lr0=0.001,           # Learning rate más bajo
            augment=True         # Más augmentación de datos
        )
        
        print("-" * 70)
        print("\n✅ ¡RE-ENTRENAMIENTO COMPLETADO!")
        print(f"\n📁 Modelo mejorado: runs/detect/aguila_detector_mejorado/weights/best.pt")
        
        # Validar
        print("\n🔍 Validando modelo mejorado...")
        metricas = modelo.val()
        
        print("\n📊 NUEVAS MÉTRICAS:")
        print(f"   - mAP50: {metricas.box.map50:.3f}")
        print(f"   - Precisión: {metricas.box.mp:.3f}")
        print(f"   - Recall: {metricas.box.mr:.3f}")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        return
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    entrenar_mejorado()

