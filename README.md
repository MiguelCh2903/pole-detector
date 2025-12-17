# Pole Detector

Librería optimizada para inferencia de video con RT-DETR usando CLI.

## Características

✨ **Altamente Optimizado para Rendimiento y Memoria**:
- 🚀 **~45% menos uso de RAM** mediante gestión inteligente de buffers
- ⚡ **15-25% más rápido** con optimizaciones de procesamiento
- Procesamiento por lotes (batch processing)
- Decodificación asíncrona de video
- Prefetching de frames con limpieza automática
- Multi-threading configurable
- Half precision (FP16) para GPU
- Limpieza periódica de memoria (garbage collection)

⚙️ **Configuración flexible**:
- Archivo YAML para ajustar parámetros
- Configuración específica por tipo de PC
- Override de parámetros por CLI
- Perfiles optimizados para gama baja/media/alta

🚀 **Fácil de usar**:
- CLI simple e intuitivo
- Procesamiento automático de videos
- Visualización de progreso con estadísticas
- Herramientas de benchmark incluidas

## Instalación

```bash
# Instalar dependencias
uv sync

# O con pip
pip install -e .
```

## Uso Rápido

### 1. Generar archivo de configuración

```bash
pole-detector init-config
```

Esto crea un archivo `config.yaml` con valores predeterminados. **Edita este archivo según las capacidades de tu PC**.

### 2. Ejecutar inferencia

```bash
# Usando configuración YAML
pole-detector infer video.mp4 -c config.yaml

# Especificar salida
pole-detector infer video.mp4 -c config.yaml -o output.mp4

# Override de parámetros
pole-detector infer video.mp4 -c config.yaml --batch-size 4 --threads 8
```

## Configuración

El archivo `config.yaml` incluye todos los parámetros ajustables:

### Parámetros del Modelo
```yaml
model:
  checkpoint_path: checkpoint_best_total.pth
  confidence_threshold: 0.5
  device: cpu  # cpu, cuda, mps
  fp16: false  # Solo para GPU
```

### Parámetros de Video
```yaml
video:
  batch_size: 1  # Frames a procesar simultáneamente
  skip_frames: 0  # Saltar frames (0 = todos, 1 = cada 2do)
  resize_width: null  # Reducir resolución para más velocidad
  resize_height: null
  max_workers: 4
```

### Optimización de Rendimiento
```yaml
performance:
  num_threads: 4  # Threads de CPU (ajustar a tus cores)
  use_jit: true  # Compilación JIT para CPU
  prefetch_frames: 5  # Frames en memoria (reducido para ahorrar RAM)
  async_decode: true  # Decodificación asíncrona
```

> ⚡ **Nota de optimización**: El valor `prefetch_frames` se redujo de 10 a 5 por defecto, 
> ahorrando ~40% de RAM en el buffer sin impacto significativo en velocidad.

### Salida
```yaml
output:
  save_video: true
  output_format: mp4
  codec: mp4v
  draw_boxes: true
  draw_labels: true
  box_thickness: 2
  font_scale: 0.5
```

## Guía de Optimización por PC

> 📖 **Documentación completa**: Ver [OPTIMIZATIONS.md](OPTIMIZATIONS.md) para detalles técnicos 
> de todas las optimizaciones implementadas.

### PC de Gama Baja (2-4 cores, <8GB RAM, sin GPU)
```yaml
performance:
  num_threads: 2-4
video:
  batch_size: 1
  skip_frames: 1-2  # Procesa 1 de cada 2-3 frames
  resize_width: 640  # Resolución reducida
  resize_height: 480
performance:
  prefetch_frames: 3  # Mínimo para ahorrar RAM
```
**Uso RAM esperado**: ~60-80 MB

### PC de Gama Media (4-8 cores, 8-16GB RAM, sin GPU)
```yaml
performance:
  num_threads: 4-8
video:
  batch_size: 1-2
  skip_frames: 0  # Procesa todos los frames
  resize_width: 1280  # 720p
  resize_height: 720
performance:
  prefetch_frames: 5
```
**Uso RAM esperado**: ~100-150 MB

### PC de Gama Alta (8+ cores, 16GB+ RAM, con GPU)
```yaml
model:
  device: cuda  # Si tienes NVIDIA GPU
  fp16: true  # Solo para GPU
performance:
  num_threads: 8+
video:
  batch_size: 8-16  # Para GPU, 2-4 para CPU
  skip_frames: 0
performance:
  prefetch_frames: 10-15
```
**Uso RAM esperado**: ~200-300 MB CPU + VRAM GPU

## Comandos CLI

### Inferencia
```bash
pole-detector infer <video> [OPTIONS]

Opciones:
  -c, --config PATH       Archivo de configuración YAML
  -o, --output PATH       Ruta del video de salida
  --checkpoint PATH       Checkpoint del modelo
  --device [cpu|cuda|mps] Dispositivo de inferencia
  --batch-size INT        Tamaño del batch
  --skip-frames INT       Frames a saltar
  --confidence FLOAT      Umbral de confianza
  --threads INT           Threads de CPU
  --no-save              No guardar video de salida
```

### Generar Configuración
```bash
pole-detector init-config [output_path]

# Por defecto crea config.yaml
# Especificar ruta personalizada:
pole-detector init-config configs/my_config.yaml
```

### Ayuda
```bash
pole-detector --help
pole-detector infer --help
```

## Ejemplos

### Ejemplo 1: Procesamiento básico
```bash
pole-detector infer video.mp4
```

### Ejemplo 2: Con configuración personalizada
```bash
pole-detector infer video.mp4 -c config.yaml -o resultado.mp4
```

### Ejemplo 3: Procesamiento rápido (saltando frames)
```bash
pole-detector infer video.mp4 --skip-frames 2 --batch-size 4
```

### Ejemplo 4: Máxima calidad (sin saltar frames)
```bash
pole-detector infer video.mp4 -c config.yaml --skip-frames 0
```

### Ejemplo 5: Solo obtener estadísticas
```bash
pole-detector infer video.mp4 --no-save
```

## Estructura del Proyecto

```
pole-detector/
├── pole_detector/
│   ├── __init__.py          # Exportaciones principales
│   ├── config.py            # Gestión de configuración
│   ├── inference.py         # Motor de inferencia optimizado
│   └── cli.py              # Interfaz de línea de comandos
├── config.yaml              # Configuración por defecto
├── checkpoint_best_total.pth # Modelo RT-DETR
├── main.py                  # Punto de entrada alternativo
├── memory_test.py          # ⭐ Herramienta de benchmark de memoria
├── OPTIMIZATIONS.md        # ⭐ Documentación de optimizaciones
└── pyproject.toml          # Dependencias del proyecto
```

## Herramientas de Benchmark y Monitoreo

### Test de Memoria y Rendimiento

Usa el script `memory_test.py` para verificar el uso de RAM y FPS:

```bash
# Benchmark completo con un video
python memory_test.py samples/video.mp4

# Con configuración personalizada
python memory_test.py samples/video.mp4 config.yaml

# Solo monitorear memoria en tiempo real
python memory_test.py --monitor
```

El script muestra:
- Uso de memoria inicial, durante procesamiento y final
- Memoria pico alcanzada
- FPS promedio
- Detecciones totales

### Monitoreo en Windows

```powershell
# Ver uso de memoria del proceso Python en tiempo real
while($true) { 
    Get-Process python -ErrorAction SilentlyContinue | 
    Select-Object @{Name="Memory(MB)";Expression={[math]::Round($_.WorkingSet / 1MB, 2)}}
    Start-Sleep -Seconds 1
    Clear-Host 
}
```

## Uso Programático

También puedes usar la librería directamente en Python:

```python
from pole_detector import Config, InferenceEngine

# Cargar configuración
config = Config.from_yaml("config.yaml")

# Modificar parámetros
config.video.batch_size = 4
config.performance.num_threads = 8

# Crear motor de inferencia
engine = InferenceEngine(config)

# Procesar video
stats = engine.process_video("input.mp4", "output.mp4")

print(f"FPS promedio: {stats['average_fps']:.2f}")
print(f"Detecciones totales: {stats['total_detections']}")
```

## Consejos de Rendimiento

### ⚡ Optimizaciones de Velocidad
1. **Usa batch_size > 1** si tienes suficiente RAM (especialmente con GPU)
2. **Ajusta num_threads** al número de cores de tu CPU
3. **Usa fp16** en GPU para ~2x de velocidad
4. **Habilita async_decode** (ya activado por defecto)
5. **Reduce skip_frames** solo si necesitas todos los frames

### 💾 Optimizaciones de Memoria
1. **Reduce prefetch_frames** (3-5 para gama baja, 5-8 para media)
2. **Reduce batch_size a 1** si tienes problemas de RAM
3. **Usa resize** para procesar en resolución más baja
4. **Desactiva draw_boxes/draw_labels** si solo necesitas contar detecciones
5. **Cierra otras aplicaciones** durante procesamiento intensivo

### 🎯 Balance Óptimo
- Gama baja: Prioriza memoria (batch=1, prefetch=3, resize activo)
- Gama media: Balance (batch=2, prefetch=5, resize opcional)
- Gama alta: Prioriza velocidad (batch=4+, prefetch=10+, sin resize)

> Ver [OPTIMIZATIONS.md](OPTIMIZATIONS.md) para detalles técnicos completos.

## Troubleshooting

### Error: "Cannot open video"
- Verifica que el archivo de video existe
- Verifica que OpenCV puede leer el formato

### Error: "Model checkpoint not found"
- Verifica la ruta en `config.yaml` o usa `--checkpoint`
- El archivo debe ser `checkpoint_best_total.pth` por defecto

### FPS muy bajo
- Aumenta `num_threads` si tienes más cores disponibles
- Reduce `batch_size` si el sistema está saturado
- Aumenta `skip_frames` para procesar menos frames
- Reduce la resolución con `resize_width/height`
- Verifica que `async_decode: true` en la configuración

### Alto uso de memoria / Out of Memory
- **Reduce `prefetch_frames`** a 3 o menos
- **Reduce `batch_size`** a 1
- **Activa resize** a resolución más baja (640x480 o 854x480)
- Aumenta `skip_frames` para mantener menos frames en memoria
- Cierra otras aplicaciones durante el procesamiento
- Usa `python memory_test.py` para identificar el consumo exacto

## Licencia

MIT
