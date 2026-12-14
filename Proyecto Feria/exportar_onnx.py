import os
import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# 1. Ubicar la carpeta y cargar el modelo .pkl que ya entrenaste
ruta_base = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(ruta_base, 'modelos_guardados_rbf')

ruta_pkl = os.path.join(carpeta, 'modelo_digitos.pkl')
modelo = joblib.load(ruta_pkl)

# 2. Definir la forma de entrada: 1 imagen de 784 píxeles en decimales (float)
tipo_inicial = [('float_input', FloatTensorType([1, 784]))]

# 3. Convertir a ONNX
# zipmap=False evita que devuelva diccionarios complejos en Android; devuelve directo la clase y probabilidades
modelo_onnx = convert_sklearn(
    modelo, 
    initial_types=tipo_inicial, 
    options={id(modelo): {'zipmap': False}}
)

# 4. Guardar el archivo .onnx en la misma carpeta
ruta_onnx = os.path.join(carpeta, 'modelo_digitos.onnx')
with open(ruta_onnx, "wb") as f:
    f.write(modelo_onnx.SerializeToString())

print(f"¡Conversión exitosa! Archivo listo para Android en:\n{ruta_onnx}")