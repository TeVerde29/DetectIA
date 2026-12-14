import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from time import time
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib  # Para guardar el modelo y llevarlo a tu API

# ---------------------------------------------------------------------------------------------
# 1. Carga de datos
# ---------------------------------------------------------------------------------------------
ruta_base = os.path.dirname(os.path.abspath(__file__))
ruta_csv = os.path.join(ruta_base, 'digitos.csv')

df = pd.read_csv(ruta_csv)
print(f"Total de registros: {df.shape[0]} | Columnas: {df.shape[1]}")

# ---------------------------------------------------------------------------------------------
# 2. Preprocesamiento y división Train/Test
# ---------------------------------------------------------------------------------------------
X = df.iloc[:, 1:785] / 255.0   # Píxeles normalizados [0, 1]
y = df.iloc[:, 0]               # Etiqueta del dígito (0 al 9)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ---------------------------------------------------------------------------------------------
# 3. Creación y entrenamiento del modelo SVM
# ---------------------------------------------------------------------------------------------
modelo = SVC(kernel='rbf', C=5)

inicio = time()
modelo.fit(X_train.values, y_train.values)
print(f"Tiempo de entrenamiento: {time() - inicio:.2f} segundos")

# ---------------------------------------------------------------------------------------------
# 4. Guardar el modelo en carpeta predeterminada (ANTES de mostrar gráficos)
# ---------------------------------------------------------------------------------------------
carpeta_destino = os.path.join(ruta_base, 'modelos_guardados_rbf')
os.makedirs(carpeta_destino, exist_ok=True)

ruta_modelo = os.path.join(carpeta_destino, 'modelo_digitos.pkl')
joblib.dump(modelo, ruta_modelo)
print(f"Modelo guardado exitosamente en: {ruta_modelo}")

# ---------------------------------------------------------------------------------------------
# 5. Evaluación (Precisión y Matriz de Confusión detallada)
# ---------------------------------------------------------------------------------------------
y_pred_train = modelo.predict(X_train.values)
y_pred_test  = modelo.predict(X_test.values)

acc_train = accuracy_score(y_train, y_pred_train)
acc_test  = accuracy_score(y_test, y_pred_test)

print(f"Precisión en Entrenamiento: {acc_train:.4f}")
print(f"Precisión en Prueba (datos nuevos): {acc_test:.4f}")

# Función de matriz de confusión idéntica al modelo base
conf = confusion_matrix(y_test, y_pred_test)

def plot_cm(cm, classes):
    """Genera un gráfico con la matriz de confusión y sus valores numéricos."""
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title('Matriz de confusión')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2.
    for indice_fila, fila in enumerate(cm):
        for indice_columna, columna in enumerate(fila):
            color = "white" if cm[indice_fila, indice_columna] > thresh else "black"
            plt.text(
                indice_columna,
                indice_fila,
                cm[indice_fila, indice_columna],
                color=color,
                horizontalalignment="center",
                verticalalignment="center"
            )
            
    plt.ylabel("Valores reales")
    plt.xlabel("Valores calculados")
    plt.tight_layout()
    plt.show()

plot_cm(conf, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])