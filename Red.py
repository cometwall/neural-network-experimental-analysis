import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer 
import networkx as nx

# =======================
# Función para construir la red
# =======================
# 
def build_model(input_dim, layers_config, activation, output_dim=1):
    """
    Construye una red neuronal feed forward con:
      - Una capa de entrada (definida por input_dim)
      - Varias capas ocultas de acuerdo a 'layers_config'
      - Una capa de salida de tamaño 'output_dim'
    """
    model = Sequential() # Inicializa el modelo secuencial de Keras
    model.add(InputLayer(input_shape=(input_dim,))) # Capa de entrada
    
    # Agregar capas ocultas según la configuración
    for units in layers_config: # Se asume que layers_config es una lista de enteros
        model.add(Dense(units, activation=activation)) # Capa oculta con activación especificada
    
    # Capa de salida. Se asume un único nodo para un problema de regresión.
    # Para clasificación, se deberá ajustar la función de activación y la función de pérdida.
    model.add(Dense(output_dim)) # Capa de salida sin activación (o con softmax para clasificación)
    return model # Fin de la función build_model

# =======================
# Función para graficar la topología de la red
# =======================
def plot_network_topology(layers, activation):
    """
    Dibuja la topología de la red neuronal. 
    La variable 'layers' es una lista en la que:
      - layers[0] es el número de nodos de entrada,
      - layers[1:-1] son las capas ocultas,
      - layers[-1] es la capa de salida.
    Se utiliza networkx para construir un grafo simple conectando nodos adyacentes.
    """
    G = nx.Graph() # Crear un grafo vacío
    pos = {} # Diccionario para almacenar las posiciones de los nodos
    layer_nodes = [] # Lista para almacenar los nodos de cada capa
    
    # Crear nodos para cada capa
    for i, num_neurons in enumerate(layers):
        nodes = []
        # Agregar nodos a la capa i
        for j in range(num_neurons): # Se asume que los nodos se numeran de 0 a num_neurons-1
            node_name = f"L{i}_N{j}" # Nombre del nodo
            G.add_node(node_name) # Agregar nodo al grafo
            # Ubicar cada nodo: la coordenada x representa la capa y los nodos se distribuyen verticalmente.
            pos[node_name] = (i, -j) 
            nodes.append(node_name) # Almacenar los nodos de la capa
        layer_nodes.append(nodes) # Almacenar la lista de nodos de la capa
    
    # Conectar nodos entre capas adyacentes
    for i in range(len(layer_nodes) - 1): # Conectar capas adyacentes
        for src in layer_nodes[i]: # Nodos de la capa i
            for dst in layer_nodes[i + 1]: # Nodos de la capa i+1
                G.add_edge(src, dst) # Conectar nodo de capa i con nodo de capa i+1
    
    plt.figure(figsize=(8, 6)) # Crear figura
    nx.draw(G, pos, with_labels=True, node_size=500, node_color="skyblue", font_size=8) # Dibujar el grafo
    plt.title(f"Topología de la Red Neuronal (Activación: {activation})") # Título del gráfico
    plt.show() # Fin de la función plot_network_topology

# =======================
# Función principal para el análisis experimental
# =======================
def experimental_analysis(data_file, configurations, k=5):
    """
    Realiza el análisis experimental del entrenamiento de la red neuronal:
      - Carga los datos desde un archivo TXT en el que las columnas están separadas por comas.
      - Para cada configuración experimental:
          - Decide si normalizar (o no) los datos.
          - Realiza k-fold cross validation.
          - Muestra el error (o la métrica escogida) en cada pliegue y el promedio.
          - Grafica la topología de la red según la configuración.
    """
    # Cargar datos desde un archivo TXT con columnas separadas por comas.
    data = pd.read_csv(data_file, delimiter=",", header=None)
    
    # Se asume que la última columna es la etiqueta (y)
    X = data.iloc[:, :-1].values # Datos de entrada (características)
    y = data.iloc[:, -1].values # Etiquetas (target)
    input_dim = X.shape[1] # Número de características
    
    for config in configurations:
        print(f"\n===== Configuración: {config['name']} =====")
        
        # Preparar k-fold cross validation
        kf = KFold(n_splits=k, shuffle=True, random_state=42)
        fold_errors = []  # Almacenará la función de pérdida (error)
        fold_metrics = [] # Por ejemplo, MAE o exactitud
        
        fold_index = 1 # Contador de pliegues
        for train_index, test_index in kf.split(X): # Dividir los datos en pliegues
            X_train, X_test = X[train_index], X[test_index] # Datos de entrenamiento y prueba
            y_train, y_test = y[train_index], y[test_index] # Etiquetas de entrenamiento y prueba
            
            # Normalizar los datos si se especifica en la configuración
            if config.get("normalize", False): 
                scaler = StandardScaler() # Inicializar el escalador
                X_train = scaler.fit_transform(X_train) 
                X_test  = scaler.transform(X_test)
            
            # Construir el modelo utilizando la función build_model
            model = build_model(
                input_dim=input_dim, # Número de características
                layers_config=config["layers"], # Capas ocultas
                activation=config["activation"], # Función de activación
                output_dim=config.get("output_dim", 1) # Capa de salida (por defecto 1 para regresión)
            )
            
            # Compilar el modelo: en este ejemplo se usa MSE y MAE para problemas de regresión
            model.compile(loss=config.get("loss", "mean_squared_error"), ## Función de pérdida
                          optimizer=config.get("optimizer", "adam"),  # Optimizador
                          metrics=config.get("metrics", ["mae"])) # Métricas a evaluar
            
            # Entrenar el modelo
            history = model.fit(X_train, y_train, epochs=config.get("epochs", 50), # Número de épocas
                                batch_size=config.get("batch_size", 16), verbose=0) # Tamaño del batch
            
            # Evaluar el modelo en el conjunto de prueba
            scores = model.evaluate(X_test, y_test, verbose=0) # Evaluar el modelo
            loss = scores[0] # Pérdida (error)
            metric = scores[1] # Métrica (ej. MAE)
            print(f"Fold {fold_index}: Loss = {loss:.4f}, Métrica = {metric:.4f}") # Mostrar resultados del pliegue
            
            fold_errors.append(loss) # Almacenar la pérdida
            fold_metrics.append(metric) # Almacenar la métrica
            fold_index += 1 # Incrementar el índice del pliegue
        
        # Mostrar promedios
        avg_loss = np.mean(fold_errors) # Promedio de la pérdida
        avg_metric = np.mean(fold_metrics) # Promedio de la métrica
        print("=== Resultados Promedio ===") # Mostrar resultados promedio
        print(f"Promedio de Loss: {avg_loss:.4f}") # Promedio de la pérdida
        print(f"Promedio de Métrica: {avg_metric:.4f}") # Promedio de la métrica
        
        # Graficar la topología de la red.
        topology = [input_dim] + config["layers"] + [config.get("output_dim", 1)] # Topología de la red
        plot_network_topology(topology, config["activation"]) # Graficar la topología

# =======================
# Ejecución principal
# =======================
if __name__ == "__main__":
    # Definir las configuraciones experimentales para variar topologías, activaciones, normalización, etc.
    configurations = [
        {
            "name": "Config 1: 2 capas ocultas (16, 8) con ReLU y normalización",
            "layers": [16, 8],
            "activation": "relu",
            "normalize": True,
            "epochs": 100,
            "batch_size": 16,
            "loss": "mean_squared_error",
            "optimizer": "adam",
            "metrics": ["mae"],
            "output_dim": 1
        },
        {
            "name": "Config 2: 1 capa oculta (32) con tanh sin normalización",
            "layers": [32],
            "activation": "tanh",
            "normalize": False,
            "epochs": 50,
            "batch_size": 16,
            "loss": "mean_squared_error",
            "optimizer": "adam",
            "metrics": ["mae"],
            "output_dim": 1
        }
    ]
    
    # Especificar el nombre del archivo de datos
    data_file = r"sint1.txt"
    
    # Ejecutar el análisis experimental con 5 folds
    experimental_analysis(data_file, configurations, k=10)