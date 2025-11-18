# 🦅 Detector de Águilas con YOLO

Proyecto para entrenar un modelo YOLOv8 que detecta águilas en imágenes.

## 📋 Pasos

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Convertir anotaciones a formato YOLO
```bash
python 01_convertir_yolo.py
```

### 3. Entrenar el modelo
```bash
python 02_entrenar.py
```

### 4. Hacer predicciones
```bash
python 03_predecir.py
```

## 📁 Estructura

```
Aguilas/
├── images/              # Imágenes originales
├── annotations.json     # Anotaciones de Label Studio
├── dataset/             # Dataset en formato YOLO (generado)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── runs/                # Resultados del entrenamiento
└── predictions/         # Predicciones del modelo
```

## 🎯 Resultados

- El modelo entrenado se guarda en: `runs/detect/aguila_detector/weights/best.pt`
- Las predicciones se guardan en: `predictions/detecciones/`

## ⚙️ Configuración

Puedes ajustar en `02_entrenar.py`:
- `EPOCHS`: Número de épocas (default: 50)
- `IMG_SIZE`: Tamaño de imagen (default: 640)
- `BATCH_SIZE`: Tamaño del batch (default: 8)

