"""
Convierte las anotaciones de Label Studio a formato YOLO
"""

import json
import os
import shutil
from pathlib import Path
from PIL import Image

def crear_carpetas():
    """Crea la estructura de carpetas para YOLO"""
    carpetas = [
        'dataset/images/train',
        'dataset/images/val',
        'dataset/labels/train',
        'dataset/labels/val'
    ]
    
    for carpeta in carpetas:
        Path(carpeta).mkdir(parents=True, exist_ok=True)
    
    print("✅ Carpetas creadas")

def convertir_a_yolo():
    """Convierte las anotaciones al formato YOLO"""
    
    if not os.path.exists('annotations.json'):
        print("❌ ERROR: No se encontró 'annotations.json'")
        return False
    
    print("\n📖 Leyendo annotations.json...")
    
    with open('annotations.json', 'r', encoding='utf-8') as f:
        anotaciones = json.load(f)
    
    print(f"   Total de imágenes etiquetadas: {len(anotaciones)}")
    
    procesadas = 0
    saltadas = 0
    
    for idx, item in enumerate(anotaciones):
        try:
            # Obtener nombre del archivo
            if 'file_upload' in item:
                nombre_imagen = item['file_upload']
                # Quitar el ID que Label Studio agrega al inicio
                if '-' in nombre_imagen:
                    nombre_imagen = '-'.join(nombre_imagen.split('-')[1:])
            else:
                print(f"   ⚠️ Imagen {idx} sin nombre, saltando...")
                saltadas += 1
                continue
            
            # Buscar la imagen en la carpeta images
            imagen_origen = os.path.join('images', nombre_imagen)
            if not os.path.exists(imagen_origen):
                print(f"   ⚠️ No se encontró: {nombre_imagen}")
                saltadas += 1
                continue
            
            # Obtener dimensiones de la imagen
            img = Image.open(imagen_origen)
            ancho_img, alto_img = img.size
            
            # Determinar si va a train o val (80% train, 20% val)
            carpeta = 'train' if idx % 5 != 0 else 'val'
            
            # Copiar imagen
            destino_imagen = os.path.join('dataset', 'images', carpeta, nombre_imagen)
            shutil.copy(imagen_origen, destino_imagen)
            
            # Crear archivo de etiquetas
            nombre_label = os.path.splitext(nombre_imagen)[0] + '.txt'
            ruta_label = os.path.join('dataset', 'labels', carpeta, nombre_label)
            
            # Procesar anotaciones
            lineas_yolo = []
            
            if 'annotations' in item and len(item['annotations']) > 0:
                for anotacion in item['annotations']:
                    if 'result' in anotacion:
                        for resultado in anotacion['result']:
                            if resultado['type'] == 'rectanglelabels':
                                value = resultado['value']
                                
                                # Coordenadas en porcentaje
                                x = value['x']
                                y = value['y']
                                ancho = value['width']
                                alto = value['height']
                                
                                # Convertir a formato YOLO (centro normalizado)
                                x_centro = (x + ancho / 2) / 100
                                y_centro = (y + alto / 2) / 100
                                ancho_norm = ancho / 100
                                alto_norm = alto / 100
                                
                                # Formato YOLO: <clase> <x_centro> <y_centro> <ancho> <alto>
                                # Clase 0 = aguila
                                linea_yolo = f"0 {x_centro:.6f} {y_centro:.6f} {ancho_norm:.6f} {alto_norm:.6f}"
                                lineas_yolo.append(linea_yolo)
            
            # Guardar archivo de etiquetas
            with open(ruta_label, 'w') as f:
                f.write('\n'.join(lineas_yolo))
            
            procesadas += 1
            
            if procesadas % 10 == 0:
                print(f"   ✅ Procesadas {procesadas} imágenes...")
        
        except Exception as e:
            print(f"   ❌ Error en imagen {idx}: {str(e)}")
            saltadas += 1
            continue
    
    print(f"\n✅ Conversión completada:")
    print(f"   - Imágenes procesadas: {procesadas}")
    print(f"   - Imágenes saltadas: {saltadas}")
    
    return procesadas > 0

def crear_dataset_yaml():
    """Crea el archivo de configuración del dataset para YOLO"""
    
    yaml_contenido = f"""# Dataset de Águilas para YOLO
path: {os.path.abspath('dataset')}
train: images/train
val: images/val

# Clases
names:
  0: aguila
"""
    
    with open('dataset.yaml', 'w', encoding='utf-8') as f:
        f.write(yaml_contenido)
    
    print(f"\n✅ Archivo 'dataset.yaml' creado")

def mostrar_estadisticas():
    """Muestra estadísticas del dataset"""
    train_imgs = len(list(Path('dataset/images/train').glob('*')))
    val_imgs = len(list(Path('dataset/images/val').glob('*')))
    train_labels = len(list(Path('dataset/labels/train').glob('*.txt')))
    val_labels = len(list(Path('dataset/labels/val').glob('*.txt')))
    
    print("\n📊 ESTADÍSTICAS DEL DATASET:")
    print("=" * 50)
    print(f"  🚂 Entrenamiento (Train):")
    print(f"     - Imágenes: {train_imgs}")
    print(f"     - Etiquetas: {train_labels}")
    print(f"  ✅ Validación (Val):")
    print(f"     - Imágenes: {val_imgs}")
    print(f"     - Etiquetas: {val_labels}")
    print(f"  📦 Total: {train_imgs + val_imgs} imágenes")
    print("=" * 50)

def main():
    print("=" * 70)
    print("🔄 CONVERSIÓN: LABEL STUDIO → YOLO")
    print("=" * 70)
    
    crear_carpetas()
    
    if not convertir_a_yolo():
        return
    
    crear_dataset_yaml()
    mostrar_estadisticas()
    
    print("\n✅ ¡Listo! Ahora ejecuta: python 02_entrenar.py")
    print("=" * 70)

if __name__ == "__main__":
    main()

