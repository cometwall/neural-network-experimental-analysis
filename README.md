# Neural Network Experimental Analysis

Herramienta para análisis experimental de redes neuronales feed-forward con validación cruzada K-Fold y visualización de topologías.

## Descripción

Este proyecto entrena y evalua redes neuronales con diferentes configuraciones experimentales.

- Construcción automática de redes neuronales
- Validación cruzada K-Fold para evaluación robusta
- Comparación de diferentes configuraciones (capas, activaciones, normalización)
- Métricas de rendimiento detalladas por fold y promedio

## Características

- **Arquitecturas flexibles**: Define redes con cualquier número de capas ocultas
- **Funciones de activación**: Soporte para ReLU, tanh, sigmoid, etc.
- **Normalización**: Opción de normalización StandardScaler
- **Validación cruzada**: K-Fold cross-validation configurable
- **Visualización**: Gráficos de topología de red usando NetworkX
- **Métricas**: Loss, MAE, y otras métricas personalizables

## Requisitos

```
numpy
pandas
matplotlib
scikit-learn
tensorflow
networkx
```

## Instalación

1. Clona el repositorio:
```bash
git clone https://github.com/tu-usuario/neural-network-experimental-analysis.git
cd neural-network-experimental-analysis
```

2. Instala las dependencias:
```bash
pip install -r requirements.txt
```

## Uso

### Estructura de datos

El script espera un archivo de datos en formato CSV/TXT con:
- Columnas separadas por comas
- Última columna como variable objetivo (target)
- Resto de columnas como características (features)

### Configuración experimental

Define configuraciones en el código principal:

```python
configurations = [
    {
        "name": "Mi configuración",
        "layers": [16, 8],           # Capas ocultas
        "activation": "relu",         # Función de activación
        "normalize": True,            # Normalización de datos
        "epochs": 100,                # Épocas de entrenamiento
        "batch_size": 16,             # Tamaño del batch
        "loss": "mean_squared_error", # Función de pérdida
        "optimizer": "adam",          # Optimizador
        "metrics": ["mae"],           # Métricas adicionales
        "output_dim": 1               # Dimensión de salida
    }
]
```

### Ejecución

```bash
python Red.py
```

Modifica la variable `data_file` en el código para apuntar a tu archivo de datos.

## Ejemplo de salida

```
===== Configuración: Config 1: 2 capas ocultas (16, 8) con ReLU y normalización =====
Fold 1: Loss = 0.1234, Métrica = 0.2345
Fold 2: Loss = 0.1345, Métrica = 0.2456
...
=== Resultados Promedio ===
Promedio de Loss: 0.1289
Promedio de Métrica: 0.2401
```

Además, se genera un gráfico mostrando la topología de la red neuronal.

## Estructura del proyecto

```
.
├── Red.py          # Script principal
├── sint1.txt       # Datos de ejemplo
├── Aust.txt        # Datos adicionales
├── Dt1.txt         # Datos adicionales
├── README.md       # Este archivo
└── .gitignore      # Archivos ignorados por Git
```

## Funciones principales

### `build_model(input_dim, layers_config, activation, output_dim=1)`
Construye una red neuronal secuencial con la configuración especificada.

### `plot_network_topology(layers, activation)`
Visualiza la topología de la red neuronal usando NetworkX.

### `experimental_analysis(data_file, configurations, k=5)`
Ejecuta el análisis experimental completo con validación cruzada.

## Notas

- El proyecto está configurado por defecto para problemas de regresión
- Para clasificación, ajusta la función de activación de salida y la función de pérdida
- Los datos se dividen automáticamente en k folds para validación cruzada
- La normalización se aplica independientemente en cada fold para evitar data leakage

## Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## Autor

Jose Martin Escobar Robles

