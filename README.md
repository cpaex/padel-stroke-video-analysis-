# 🎾 Padel Stroke Video Analysis

> **AI-Powered Padel Performance Analytics System**

Un sistema completo de inteligencia artificial para el análisis de jugabilidad de pádel mediante visión por computadora, con seguimiento de jugadores, detección de pelota, estimación de poses e insights científico-deportivos.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![YOLO](https://img.shields.io/badge/YOLO-v11-yellow.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 **Descripción General**

Este proyecto proporciona una solución completa para el análisis de videos de pádel utilizando modelos de deep learning de vanguardia:

### 🚀 **Capacidades Principales**
- 🏃‍♂️ **Detección y Seguimiento de Jugadores**: YOLOv11 con estimación de poses y seguimiento multi-objeto
- 🎾 **Detección de Pelota**: Modelos YOLO optimizados para detección de pelota en movimiento rápido
- 🏟️ **Análisis de Pista**: Detección de puntos clave de la pista mediante CNN para comprensión espacial
- 📊 **Analíticas Deportivas**: Análisis de movimiento, detección de golpes y métricas de rendimiento
- 📹 **Tiempo Real**: Procesamiento de video en vivo con soporte para webcam
- 🎨 **Visualizaciones**: Mini-pista con overlay de posiciones y estadísticas

---

## 📁 **Estructura del Proyecto**

```
📦 padel-stroke-video-analysis/
├── 📂 data/                          # Datasets y videos crudos
│   ├── 📂 raw_videos/                # Videos de entrada
│   └── 📂 datasets/                  # Datasets de entrenamiento
│       └── 📂 padel_pose_dataset/    # Dataset de poses de pádel
├── 📂 models/                        # Modelos entrenados
│   ├── 📂 pretrained/                # Modelos pre-entrenados
│   └── 📂 custom_trained/            # Modelos personalizados
├── 📂 scripts/                       # Código principal
│   ├── 📂 data_preparation/          # Preparación de datasets
│   ├── 📂 training/                  # Entrenamiento de modelos
│   ├── 📂 inference/                 # Procesamiento de video
│   ├── 📂 analysis/                  # Análisis y métricas
│   ├── 📂 utils/                     # Funciones auxiliares
│   ├── 📂 deployment/                # Exportación de modelos
│   └── 📄 main.py                    # Pipeline principal
├── 📂 outputs/                       # Resultados y visualizaciones
│   ├── 📂 processed_videos/          # Videos procesados
│   ├── 📂 analysis_results/          # Resultados de análisis
│   └── 📂 final_results/             # Resultados finales
├── 📂 configs/                       # Archivos de configuración
│   ├── 📄 config.py                  # Configuración principal
│   └── 📄 data.yaml                  # Configuración de dataset
├── 📂 docs/                          # Documentación
│   ├── 📄 README.md                  # Esta documentación
│   └── 📄 ethical_considerations.md  # Consideraciones éticas
├── 📂 environment/                   # Configuración de entorno
│   ├── 📄 requirements.txt           # Dependencias pip
│   └── 📄 conda_environment.yml      # Entorno conda
└── 📄 .gitignore                     # Archivos ignorados por git
```

---

## 🚀 **Inicio Rápido**

### 📋 **Prerequisitos**

| Componente | Mínimo | Recomendado |
|------------|--------|-------------|
| Python | 3.8+ | 3.9+ |
| GPU | GTX 1060 | RTX 3080+ |
| RAM | 8GB | 16GB+ |
| Almacenamiento | 10GB | 50GB+ SSD |
| CUDA | 11.8+ | 12.1+ |

### 🔧 **Instalación**

1. **Clonar el repositorio**
```bash
git clone https://github.com/tu-usuario/padel-stroke-video-analysis.git
cd padel-stroke-video-analysis
```

2. **Crear entorno virtual (recomendado)**

**Opción A: Con pip**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
pip install -r environment/requirements.txt
```

**Opción B: Con conda**
```bash
conda env create -f environment/conda_environment.yml
conda activate padel-analysis
```

3. **Configurar el proyecto**
```bash
python configs/config.py  # Crea directorios necesarios
```

4. **Verificar instalación**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import ultralytics; print('YOLO instalado correctamente')"
```

### 🎬 **Uso Básico**

#### **Análisis Completo de Video**
```bash
# Procesar un video completo
python scripts/main.py mi_video_padel.mp4

# Ver resultados
ls outputs/processed_videos/    # Videos con anotaciones
ls outputs/analysis_results/    # Análisis JSON
ls outputs/final_results/       # Estadísticas finales
```

#### **Análisis en Tiempo Real**
```bash
# Análisis con webcam
python scripts/inference/real_time_inference.py

# Controles durante ejecución:
# 'q' - Salir
# 't' - Alternar trayectorias
# 's' - Alternar estadísticas
```

---

## 🎮 **Ejemplos de Código**

### **Procesamiento de Video Simple**
```python
from scripts.main import PadelAnalysisPipeline

# Crear pipeline de análisis
pipeline = PadelAnalysisPipeline("mi_video.mp4")

# Ejecutar análisis completo
results = pipeline.run_complete_pipeline()

# Ver estadísticas
print(f"Jugadores detectados: {results['summary']['total_players']}")
print(f"Golpes detectados: {results['summary']['total_shots']}")
```

### **Análisis Personalizado**
```python
from scripts.inference.batch_inference_and_tracking import VideoProcessor

# Procesamiento personalizado
processor = VideoProcessor()
results = processor.process_video(
    video_path="mi_video.mp4",
    save_stubs=True  # Guardar detecciones para reutilizar
)

# Acceder a datos específicos
player_positions = results['player_detections']
ball_trajectory = results['ball_positions']
```

### **Análisis en Tiempo Real**
```python
from scripts.inference.real_time_inference import RealTimePadelAnalyzer

# Análisis en vivo
analyzer = RealTimePadelAnalyzer(webcam_index=0)
analyzer.run(
    source=0,  # Webcam
    save_output="analisis_en_vivo.mp4"  # Opcional: guardar
)
```

---

## 🏋️‍♂️ **Entrenamiento de Modelos**

### **1. Preparar Dataset**
```bash
# Descargar y preparar dataset
python scripts/data_preparation/01_download_and_unzip_dataset.py
python scripts/data_preparation/02_create_yolo_dataset_config.py

# Dividir dataset (opcional)
python scripts/data_preparation/03_split_dataset.py
```

### **2. Entrenar Modelos**

**Modelo de Poses de Jugadores**
```bash
python scripts/training/train_player_pose_model.py

# Configuración recomendada:
# - Épocas: 100-200
# - Batch size: 16 (ajustar según GPU)
# - Imagen: 640x640
# - Dataset: Mínimo 1000 imágenes anotadas
```

**Modelo de Detección de Pelota**
```bash
python scripts/training/train_ball_detector_model.py

# Optimizaciones para pelota:
# - Resolución alta: 640x640+
# - Confianza baja: 0.1-0.3
# - Epochs: 150+
# - Augmentación conservadora
```

**Modelo de Puntos de Pista**
```bash
python scripts/training/train_court_keypoints_model.py

# Requiere:
# - Imágenes con 14 puntos clave anotados
# - Diferentes ángulos de cámara
# - Condiciones variadas de pista
```

---

## ⚙️ **Configuración**

### **Configuración Principal (`configs/config.py`)**

```python
# Parámetros de entrenamiento
TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 16,
    "image_size": 640,
    "device": "auto"  # "cuda", "cpu", o "auto"
}

# Parámetros de inferencia
INFERENCE_CONFIG = {
    "conf_threshold": 0.5,    # Umbral de confianza
    "iou_threshold": 0.45,    # Umbral IoU
    "max_det": 1000          # Detecciones máximas
}

# Análisis de pelota
BALL_CONFIG = {
    "min_ball_confidence": 0.3,
    "ball_interpolation_max_gap": 10,  # frames
    "ball_speed_threshold": 5.0        # m/s
}
```

---

## 📊 **Resultados y Analíticas**

### **Métricas de Jugadores**
- **Velocidad promedio**: Calculada en píxeles/segundo y m/s
- **Área de cobertura**: Zona de movimiento en la pista
- **Nivel de actividad**: Clasificación automática (Muy Activo, Activo, Moderado, Baja)
- **Patrones de movimiento**: Trayectorias y mapas de calor

### **Análisis de Golpes**
- **Detección de impactos**: Basada en cambios de velocidad de pelota
- **Velocidad de pelota**: Cálculo en tiempo real
- **Identificación de jugador**: Quién golpeó la pelota
- **Patrones de juego**: Frecuencia y distribución de golpes

---

## 🎨 **Visualizaciones**

### **Video con Anotaciones**
- ✅ Cajas delimitadoras de jugadores con IDs
- ✅ Esqueletos de poses en tiempo real
- ✅ Trayectoria de pelota con interpolación
- ✅ Mini-pista con posiciones de jugadores
- ✅ Estadísticas en tiempo real

---

## 🔧 **Solución de Problemas**

### **Problemas Comunes**

#### **1. Error de CUDA Out of Memory**
```bash
# Solución 1: Reducir batch size
# En configs/config.py
TRAINING_CONFIG["batch_size"] = 4

# Solución 2: Limpiar caché CUDA
import torch
torch.cuda.empty_cache()
```

#### **2. Video no se puede cargar**
```bash
# Instalar codecs adicionales
pip install opencv-python-headless
sudo apt-get install ffmpeg  # Linux
brew install ffmpeg          # Mac
```

#### **3. Modelos no encontrados**
```bash
# Verificar rutas en config.py
python -c "from configs.config import CUSTOM_MODELS; print(CUSTOM_MODELS)"

# Descargar modelos pre-entrenados
python scripts/training/train_player_pose_model.py --download-only
```

---

## 📈 **Especificaciones de Modelos**

### **YOLOv11 Pose (Jugadores)**
| Parámetro | Valor |
|-----------|-------|
| Entrada | 640×640 RGB |
| Salida | Cajas + 20 keypoints |
| Clases | 1 (person) |
| FPS | ~30 (RTX 3080) |
| Tamaño | ~50MB |

### **YOLOv8n (Pelota)**
| Parámetro | Valor |
|-----------|-------|
| Entrada | 640×640 RGB |
| Salida | Cajas de pelota |
| Clases | 1 (ball) |
| FPS | ~45 (RTX 3080) |
| Tamaño | ~6MB |

### **ResNet50 (Pista)**
| Parámetro | Valor |
|-----------|-------|
| Entrada | 224×224 RGB |
| Salida | 14 puntos clave |
| Formato | Coordenadas (x,y) |
| Procesamiento | Frame único |
| Tamaño | ~100MB |

---

## 🚢 **Despliegue y Exportación**

### **Exportar Modelos**
```bash
# Exportar a múltiples formatos
python scripts/deployment/export_models.py

# Formatos disponibles:
# - ONNX (multiplataforma)
# - TensorRT (NVIDIA GPU)
# - CoreML (Apple)
# - TorchScript (C++)
```

---

## 🤝 **Contribuir**

¡Las contribuciones son bienvenidas! Sigue estos pasos:

### **Configuración de Desarrollo**
```bash
# Fork el repositorio
git clone https://github.com/tu-usuario/padel-stroke-video-analysis.git

# Crear rama de funcionalidad
git checkout -b nueva-funcionalidad

# Instalar dependencias de desarrollo
pip install -r environment/requirements-dev.txt
pre-commit install

# Hacer cambios y commit
git add .
git commit -m "Agregar nueva funcionalidad"

# Enviar PR
git push origin nueva-funcionalidad
```

---

## 🗺️ **Roadmap**

### **Versión 1.1** (Q1 2024)
- [ ] 🎾 Clasificación de golpes (derecha, revés, volea)
- [ ] 📊 Comparación de estadísticas de jugadores
- [ ] 🔥 Visualizaciones de mapa de calor
- [ ] 📤 Exportación a plataformas de análisis deportivo

### **Versión 1.2** (Q2 2024)
- [ ] 📐 Análisis de trayectoria 3D
- [ ] 🎓 Retroalimentación de entrenamiento en tiempo real
- [ ] 📱 Integración con aplicación móvil
- [ ] ☁️ Soporte de procesamiento en la nube

---

## 🏆 **Casos de Uso**

### **Para Entrenadores**
- 📊 Análisis detallado de rendimiento de jugadores
- 🎯 Identificación de áreas de mejora
- 📈 Seguimiento de progreso a largo plazo
- 🎥 Retroalimentación visual para jugadores

### **Para Jugadores**
- 🏃‍♂️ Análisis de movimiento y posicionamiento
- ⚡ Estadísticas de velocidad y actividad
- 🎾 Análisis de técnica de golpe
- 📱 Informes de rendimiento personalizados

---

## 📄 **Licencia**

Este proyecto está licenciado bajo la Licencia MIT. Ver el archivo [LICENSE](LICENSE) para más detalles.

## 🙏 **Agradecimientos**

- **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)**: Detección de objetos de vanguardia
- **[PyTorch](https://pytorch.org/)**: Framework de deep learning
- **[OpenCV](https://opencv.org/)**: Biblioteca de visión por computadora
- **Comunidad de Pádel**: Dataset y experiencia en el dominio

---

## 📞 **Soporte y Contacto**

- 🐛 **Issues**: [GitHub Issues](https://github.com/tu-usuario/padel-stroke-video-analysis/issues)
- 📖 **Documentación**: Directorio `docs/`
- 💬 **Discusiones**: [GitHub Discussions](https://github.com/tu-usuario/padel-stroke-video-analysis/discussions)
- 📧 **Email**: tu-email@dominio.com

---

## 🌟 **¡Dale una estrella si te gusta el proyecto!**

Si este proyecto te ha sido útil, ¡considera darle una ⭐ en GitHub! Esto nos ayuda a llegar a más desarrolladores y continuar mejorando el proyecto.

---

<div align="center">

**¡Feliz análisis! 🎾🚀**

*Hecho con ❤️ para la comunidad de pádel*

[⬆ Volver arriba](#-padel-stroke-video-analysis)

</div>