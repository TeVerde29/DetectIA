# UNIVERSIDAD NACIONAL DE UCAYALI
*(Completar/ajustar según corresponda: Facultad, Escuela Profesional y Curso)*

---

**TRABAJO MONOGRÁFICO**

# Implementación de DetectIA: Aplicación Móvil Android para el Reconocimiento de Dígitos Manuscritos mediante SVM con Kernel RBF y ONNX Runtime

**Autor(es):** [Nombre(s) y Apellido(s)]  
**Docente:** [Nombre del Docente]  
**Asignatura:** [Nombre de la Asignatura]  
**Ciudad — País:** Pucallpa, Perú  
**Año:** 2026  

*(Página i)*

---

## DEDICATORIA *(Opcional)*

*[Espacio reservado para la dedicatoria personal del autor.]*

*(Página ii)*

---

## AGRADECIMIENTOS *(Opcional)*

*[Espacio reservado para los agradecimientos institucionales y personales.]*

*(Página iii)*

---

## ÍNDICE GENERAL

- **Portada** ............................................................... i
- **Dedicatoria** *(opcional)* ............................................. ii
- **Agradecimientos** *(opcional)* ......................................... iii
- **Índice general** ....................................................... iv
- **Índice de tablas y figuras** ........................................... v
- **Resumen / Abstract** ................................................... vi
- **INTRODUCCIÓN** ......................................................... 1
  - Planteamiento y delimitación del tema .................................. 1
  - Justificación .......................................................... 1
  - Objetivos (general y específicos) ...................................... 2
  - Metodología de trabajo ................................................. 2
- **CAPÍTULO I: FUNDAMENTOS TÉCNICOS DEL PROYECTO** ........................ 3
  - 1.1. Conceptos clave del modelo predictivo ............................. 3
  - 1.2. Tecnologías y herramientas utilizadas ............................. 4
- **CAPÍTULO II: DESARROLLO DEL MODELO Y APLICACIÓN MÓVIL** ................ 5
  - 2.1. Preparación de datos y entrenamiento en Python (SVM-RBF) .......... 5
  - 2.2. Conversión del modelo al formato ONNX ............................. 6
  - 2.3. Desarrollo e integración de la aplicación Android (DetectIA) ...... 6
  - 2.4. Comparación práctica: SVM Lineal frente a SVM con Kernel RBF ...... 7
- **CAPÍTULO III: RESULTADOS Y VALIDACIÓN** ................................ 8
  - 3.1. Pruebas de equivalencia ONNX y tiempo de inferencia ............... 8
  - 3.2. Resultados obtenidos y análisis de errores ........................ 8
- **CONCLUSIONES** ......................................................... 10
- **RECOMENDACIONES** ...................................................... 10
- **REFERENCIAS BIBLIOGRÁFICAS** ........................................... 11
- **ANEXOS** ............................................................... 12
  - Anexo 1. Flujo principal de entrenamiento y exportación en Python ...... 12
  - Anexo 2. Ficha técnica de archivos del proyecto DetectIA ............... 13

*(Página iv)*

---

## ÍNDICE DE TABLAS Y FIGURAS

**Tablas**
- **Tabla 1.** Distribución de registros por dígito en `digitos.csv` (42,000 muestras).
- **Tabla 2.** Comparativa práctica entre SVM Lineal y SVM RBF (`C = 5`) en el proyecto.
- **Tabla 3.** Métricas de evaluación por dígito del modelo SVM-RBF sobre 10,500 muestras de prueba.
- **Tabla 4.** Inventario técnico de componentes del proyecto DetectIA.

**Figuras**
- **Figura 1.** Muestras representativas de los dígitos del 0 al 9 en formato 28×28 píxeles extraídas de `digitos.csv`.
- **Figura 2.** Comparación de exactitud y errores en prueba entre SVM Lineal y SVM RBF (`C = 5`).
- **Figura 3.** Matriz de confusión del modelo SVM RBF (`C = 5`) sobre 10,500 muestras de prueba.

*(Página v)*

---

## RESUMEN

El presente trabajo documenta el proceso completo de creación e integración de **DetectIA**, una aplicación móvil para Android que reconoce en tiempo real dígitos manuscritos del 0 al 9 dibujados por el usuario sobre la pantalla táctil, sin necesidad de conexión a internet. Para construir el sistema predictivo se entrenó en Python (`scikit-learn`) un modelo de Máquinas de Vectores de Soporte (SVM) con kernel de Función de Base Radial (RBF) y parámetro `C = 5` utilizando el conjunto `digitos.csv` (42,000 imágenes en escala de grises de 28×28 píxeles), dividido en 75 % para entrenamiento (31,500 muestras) y 25 % para prueba (10,500 muestras). Posteriormente, el modelo entrenado se convirtió al formato portable ONNX mediante `skl2onnx` y se integró en una aplicación nativa escrita en Kotlin usando `onnxruntime-android`. En la interfaz móvil se construyó un lienzo de dibujo y un preprocesador que recorta el trazo, lo escala a 20×20 píxeles, lo centra por su centro de masa en una matriz de 28×28 y normaliza la intensidad al rango `[0.0, 1.0]`. Como resultado, el modelo SVM-RBF alcanzó una exactitud de **97.95 %** (10,285 aciertos y 215 errores), superando a la versión preliminar lineal (93.11 %), manteniendo una coincidencia del 100 % tras la exportación a ONNX y un tiempo promedio de inferencia de 5.13 ms por dígito.

**Palabras clave:** DetectIA, reconocimiento de dígitos, SVM, kernel RBF, ONNX Runtime, Android, Kotlin.

## ABSTRACT

This document details the complete construction and integration process of **DetectIA**, an Android mobile application that recognizes handwritten digits from 0 to 9 drawn by the user on a touch screen, operating entirely offline. The predictive model was trained in Python (`scikit-learn`) using a Support Vector Machine (SVM) with a Radial Basis Function (RBF) kernel and regularization parameter `C = 5` on the `digitos.csv` dataset (42,000 grayscale 28×28 images), split into 75% training (31,500 samples) and 25% testing (10,500 samples). The trained classifier was converted to the portable ONNX format via `skl2onnx` and integrated into a native Kotlin application using `onnxruntime-android`. On the mobile side, a custom drawing canvas and an MNIST-style preprocessing pipeline were built to crop the stroke, scale it to 20×20 pixels, center it by center of mass into a 28×28 grid, and normalize pixel intensities to `[0.0, 1.0]`. The SVM-RBF model achieved **97.95%** test accuracy (10,285 correct predictions and 215 errors), outperforming the previous linear baseline (93.11%), while preserving 100% prediction equivalence after ONNX conversion with an average inference latency of 5.13 ms per digit.

**Keywords:** DetectIA, digit recognition, SVM, RBF kernel, ONNX Runtime, Android, Kotlin.

*(Página vi)*

---

# INTRODUCCIÓN

## Planteamiento y delimitación del tema

Al desarrollar una aplicación móvil capaz de reconocer números dibujados a mano en la pantalla, el principal reto técnico es lograr que el modelo entienda trazos hechos libremente por cualquier persona (con distinto grosor, tamaño o posición dentro del recuadro) y que la predicción ocurra de manera rápida y directa dentro del propio teléfono.

El proyecto **DetectIA** se delimita al reconocimiento de **dígitos manuscritos individuales del 0 al 9** dibujados con el dedo sobre un lienzo táctil en teléfonos Android. El trabajo abarca todo el flujo realizado: la preparación de las 42,000 imágenes de 28×28 píxeles del archivo `digitos.csv`, el entrenamiento del modelo SVM con kernel RBF en Python, su exportación al formato ONNX y la programación de la aplicación en Kotlin que preprocesa el dibujo y ejecuta la predicción localmente. No forma parte del proyecto el reconocimiento de números de varias cifras juntas ni la lectura mediante cámara.

## Justificación

Este proyecto se realizó buscando resolver tres necesidades concretas durante su construcción:

1. **Funcionamiento sin internet y respuesta inmediata:** Al incluir el modelo dentro de la propia aplicación Android, el usuario no depende de servidores externos ni conexión de datos; la predicción se calcula directamente en el teléfono en pocos milisegundos.
2. **Mejor precisión frente al primer intento lineal:** En una etapa inicial se probó un modelo SVM lineal que cometía 723 errores sobre las muestras de prueba porque no lograba separar bien dígitos con curvas parecidas. Al cambiar al algoritmo de kernel RBF, se buscó mejorar de forma real la tasa de aciertos en trazos cotidianos.
3. **Integración real entre Python y Android:** El proyecto demuestra cómo llevar un modelo entrenado en Python (`scikit-learn`) a un entorno móvil nativo (Kotlin) garantizando que ambos procesen los píxeles bajo exactamente las mismas reglas.

## Objetivos

### Objetivo general
**Implementar** una aplicación móvil Android (*DetectIA*) con un modelo predictivo basado en Máquinas de Vectores de Soporte (SVM) y kernel RBF para el reconocimiento local de dígitos manuscritos del 0 al 9.

### Objetivos específicos
1. **Entrenar** el modelo predictivo SVM con kernel RBF en Python utilizando el conjunto de datos normalizado `digitos.csv` (42,000 muestras).
2. **Convertir** el modelo entrenado al formato portable ONNX mediante `skl2onnx` verificando que mantenga exactamente las mismas predicciones que en Python.
3. **Construir** la aplicación móvil en Android (Kotlin) integrando el lienzo táctil, el preprocesamiento de imagen a 28×28 píxeles y el motor de inferencia local ONNX Runtime.
4. **Evaluar** el rendimiento del modelo RBF frente a la versión base lineal mediante la exactitud global, métricas por dígito, matriz de confusión y tiempo de inferencia.

## Metodología de trabajo

El trabajo se ejecutó bajo una metodología aplicada y experimental dividida en cuatro etapas prácticas:

1. **Preparación de datos:** Carga de `digitos.csv`, escalado de los 784 píxeles por imagen al rango `[0.0, 1.0]` y separación en 75 % entrenamiento y 25 % prueba (`random_state=42`).
2. **Entrenamiento y comparación:** Ajuste de `SVC(kernel='rbf', C=5)` en Python y contraste con el modelo `SVC(kernel='linear')` entrenado previamente sobre los mismos datos.
3. **Exportación e integración móvil:** Conversión de `.pkl` a `.onnx` (`FloatTensorType([1, 784])`), copia del modelo a los recursos internos de Android (`res/raw/`) y programación de la captura táctil, preprocesamiento y lectura de salida Softmax en Kotlin.
4. **Validación:** Comprobación numérica de 200 muestras entre Python y ONNX Runtime, medición de tiempo por predicción y cálculo de la matriz de confusión sobre las 10,500 muestras de prueba.

---

# CAPÍTULO I: FUNDAMENTOS TÉCNICOS DEL PROYECTO

En este capítulo se explican únicamente los conceptos y herramientas clave utilizados durante la construcción de **DetectIA**, con el fin de comprender cómo opera el modelo y cómo se comunica con la aplicación Android.

## 1.1. Conceptos clave del modelo predictivo

### Representación de dígitos en 28×28 píxeles (estándar MNIST)
Para que un algoritmo matemático pueda interpretar un número dibujado, la imagen se convierte en una cuadrícula fija de **28×28 píxeles** en escala de grises, lo que genera exactamente **784 valores numéricos** por dígito. En este formato, `0.0` representa el fondo vacío y `1.0` representa la máxima intensidad de tinta del trazo. Además, para evitar fallos cuando una persona dibuja muy grande, muy pequeño o pegado a una esquina, el dígito debe recortarse, escalarse a una caja de 20×20 píxeles y centrarse según su centro de masa dentro de la matriz de 28×28.

### Máquina de Vectores de Soporte (SVM)
Una Máquina de Vectores de Soporte (*Support Vector Machine*, SVM) es un algoritmo de aprendizaje supervisado que aprende a separar categorías buscando la frontera que deja el mayor margen posible entre ejemplos de clases distintas. Los puntos más cercanos a esa frontera se denominan **vectores de soporte**, y son los que definen la decisión del modelo. El parámetro **`C`** controla qué tanto penaliza el modelo los errores durante el entrenamiento: un valor como `C = 5` busca ajustar mejor los casos difíciles sin perder capacidad de generalización.

### Kernel RBF y clasificación multiclase (*One-vs-One*)
Cuando los datos son imágenes de 784 dimensiones, una línea o plano recto (kernel lineal) no basta para separar trazos curvos similares (como un `4` y un `9`, o un `3` y un `8`). El **kernel RBF** (*Radial Basis Function*) mide la similitud entre una imagen nueva y los vectores de soporte guardados aplicando una función gaussiana:

$$K(x_i, x_j) = \exp\left(-\gamma \, \|x_i - x_j\|^2\right)$$

De este modo, el modelo logra trazar fronteras curvas y flexibles alrededor de cada dígito. Como SVM originalmente distingue solo dos clases a la vez, `scikit-learn` aplica la estrategia **Uno contra Uno (*One-vs-One*)**: para los 10 dígitos del 0 al 9 entrena $\frac{10 \times 9}{2} = 45$ clasificadores binarios por pares y elige el dígito ganador por votación mayoritaria.

## 1.2. Tecnologías y herramientas utilizadas

- **Python y `scikit-learn`:** Lenguaje y librería principal donde se cargó `digitos.csv`, se dividieron los datos, se entrenó el modelo `SVC(kernel='rbf', C=5)` y se calcularon las métricas de evaluación.
- **`joblib` y `skl2onnx`:** `joblib` guarda el modelo entrenado en disco (`.pkl`) para reutilizarlo en Python, mientras que **`skl2onnx`** traduce ese modelo matemático al formato estándar **ONNX** (*Open Neural Network Exchange*), un archivo `.onnx` independiente de Python que puede leerse desde otros lenguajes.
- **ONNX Runtime en Android (`onnxruntime-android`):** Es el motor ligero encargado de abrir el archivo `modelo_digitos.onnx` directamente dentro del celular Android y ejecutar los cálculos de inferencia en milisegundos sin usar internet.
- **Android Studio y Kotlin:** Entorno y lenguaje nativo utilizados para programar la interfaz de **DetectIA**, el lienzo táctil (`LienzoDibujo`), el centrado automático del trazo (`PreprocesadorDigito`) y la visualización de porcentajes de confianza (`ClasificadorOnnx` y `ActividadPrincipal`).

---

# CAPÍTULO II: DESARROLLO DEL MODELO Y APLICACIÓN MÓVIL

## 2.1. Preparación de datos y entrenamiento en Python (SVM-RBF)

El entrenamiento del modelo se programó en el archivo `modeloDigitosRbf.py`. Como fuente de aprendizaje se utilizó `digitos.csv` (73.22 MB), un archivo con **42,000 filas y 785 columnas**: la primera columna indica el dígito real (`0` al `9`) y las 784 columnas restantes contienen la intensidad de cada píxel (de `0` a `255`). Como muestra la Tabla 1, las diez clases están bien balanceadas.

| Dígito | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | **Total** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Muestras** | 4,132 | 4,684 | 4,177 | 4,351 | 4,072 | 3,795 | 4,137 | 4,401 | 4,063 | 4,188 | **42,000** |
| **Proporción** | 9.84% | 11.15% | 9.95% | 10.36% | 9.70% | 9.04% | 9.85% | 10.48% | 9.67% | 9.97% | **100%** |

*Tabla 1. Distribución de registros por dígito en `digitos.csv`.*

![Muestras representativas del conjunto de datos](figuras/muestras_dataset.png)  
*Figura 1. Muestras representativas de los dígitos del 0 al 9 en formato 28×28 píxeles extraídas de `digitos.csv`.*

Durante la ejecución del script se realizaron los siguientes pasos:
1. **Normalización:** Se dividieron las 784 columnas de píxeles entre `255.0` para dejar todos los valores en el rango `[0.0, 1.0]`.
2. **División Entrenamiento/Prueba:** Con `train_test_split(..., test_size=0.25, random_state=42)` se separaron **31,500 imágenes para entrenar** y **10,500 imágenes para probar**.
3. **Entrenamiento SVM-RBF:** Se configuró `SVC(kernel='rbf', C=5)` (manteniendo `gamma='scale'`, cuyo valor calculado fue $\gamma \approx 0.013394$). Al terminar el ajuste sobre las 31,500 muestras, el modelo guardó **7,715 vectores de soporte** (`[527, 342, 876, 883, 806, 965, 598, 682, 1032, 1004]` por clase) para sus 45 clasificadores binarios.
4. **Respaldo:** El modelo entrenado se guardó inicialmente en `modelos_guardados_rbf/modelo_digitos.pkl` (47.24 MB).

## 2.2. Conversión del modelo al formato ONNX

Dado que Android no ejecuta archivos `.pkl` de Python de forma nativa, se creó el script `exportar_onnx.py` para convertir el clasificador usando `skl2onnx`:
- Se definió la entrada del modelo como `FloatTensorType([1, 784])` con el nombre `'float_input'`, indicando que recibirá 1 imagen aplanada de 784 números decimales por cada predicción.
- Se activó la opción `options={id(modelo): {'zipmap': False}}` para evitar que la salida devolviera diccionarios difíciles de leer en Kotlin; en su lugar, el modelo ONNX devuelve directamente dos tensores simples: la etiqueta del dígito ganador y el arreglo con los 10 puntajes por clase.
- El archivo generado `modelo_digitos.onnx` pesó **29.19 MB** (más compacto que el `.pkl` original) y se copió directamente a la carpeta `DetectIA/app/src/main/res/raw/modelo_digitos.onnx`.

## 2.3. Desarrollo e integración de la aplicación Android (DetectIA)

La aplicación móvil (`unu.edu.detectia`) fue construida en **Kotlin** para Android (`minSdk = 24`, `targetSdk = 37`, arquitectura `arm64-v8a`) usando Material Design 3 y la librería `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`. Su funcionamiento se organizó en cuatro módulos:

1. **`LienzoDibujo.kt` (Captura del trazo):** Crea un recuadro cuadrado de dibujo donde el usuario traza con el dedo. Usa curvas cuadráticas (`Path.quadTo`) y un pincel grueso de puntas redondeadas (`56 px`) para que el número salga continuo y sin cortes. Además, cambia automáticamente el color de fondo y trazo según el modo claro u oscuro de la app.
2. **`PreprocesadorDigito.kt` (Adaptación a 28×28 tipo MNIST):** Es una de las piezas más importantes del proyecto, porque un trazo dibujado en pantalla gigante (300×300 dp) no coincide directamente con las imágenes de `digitos.csv`. Al pulsar *Predecir Número*, este módulo:
   - Detecta dónde hay tinta real (usando un umbral de intensidad `> 15`) e invierte los colores si la app está en modo claro (fondo blanco / trazo negro) para garantizar siempre **fondo `0.0` y trazo `1.0`**.
   - Recorta únicamente la caja rectangular que envuelve al dígito.
   - Escala ese recorte proporcionalmente para que su lado mayor mida **20 píxeles**.
   - Calcula el **centro de masa** de los píxeles de tinta y coloca el número centrado dentro de un nuevo mapa de bits de **28×28 píxeles**.
   - Genera tanto el `FloatBuffer` de 784 valores que entra al modelo ONNX como la miniatura **Vista 28×28** que se muestra en pantalla.
3. **`ClasificadorOnnx.kt` (Ejecución del modelo en el teléfono):** Al abrir la aplicación, copia `modelo_digitos.onnx` al caché interno una sola vez y mantiene abierta una sesión `OrtSession`. Cuando recibe el `FloatBuffer` de 784 elementos, construye un tensor `[1, 784]`, ejecuta `sesionOnnx.run(...)`, mide el tiempo en milisegundos y aplica la función **Softmax** sobre los 10 puntajes de salida para convertirlos en porcentajes de confianza del `0 %` al `100 %`.
4. **`ActividadPrincipal.kt` (Interfaz y flujo de usuario):** Carga el modelo en un hilo en segundo plano para no congelar la pantalla, habilita el botón *Predecir Número* cuando está listo y muestra en la tarjeta de resultados el dígito ganador, el porcentaje de seguridad, el tiempo de inferencia, la miniatura 28×28 y las barras del **Top 3 de probabilidades**, junto con el botón *Limpiar* y el selector de tema claro/oscuro.

## 2.4. Comparación práctica: SVM Lineal frente a SVM con Kernel RBF

Antes de llegar a esta versión final, se probó en el proyecto un modelo base con kernel lineal (`modeloDigitosLinear.py`), exportando sus pesos a un archivo JSON (`modelo_linear_android.json`) para multiplicarlos manualmente en Android. La Tabla 2 y la Figura 2 resumen lo que se ganó al migrar hacia el modelo SVM con kernel RBF y ONNX.

| Criterio comparado | Versión previa: SVM Lineal | Versión final: SVM RBF (`C = 5`) |
| :--- | :---: | :---: |
| **Algoritmo** | SVM Lineal (*One-vs-One*) | SVM Kernel RBF ($\gamma \approx 0.01339$, *One-vs-One*) |
| **Despliegue en Android** | JSON de pesos (`45 × 784`) | `modelo_digitos.onnx` + ONNX Runtime |
| **Peso del archivo en la app** | **0.26 MB** (268.6 KB) | **29.19 MB** (30.6 MB) |
| **Exactitud en prueba (10,500)** | 93.11 % (9,777 aciertos) | **97.95 %** (10,285 aciertos) |
| **Errores en prueba** | 723 errores | **215 errores** (-70.26 % de reducción) |

*Tabla 2. Comparativa práctica entre SVM Lineal y SVM RBF (`C = 5`) en el proyecto.*

![Comparativa SVM Lineal vs SVM RBF](figuras/comparativa_linear_vs_rbf.png)  
*Figura 2. Comparación de exactitud y errores en prueba entre SVM Lineal y SVM RBF (`C = 5`).*

Como se aprecia en la comparativa, el modelo lineal ocupaba menos espacio (0.26 MB) porque solo guardaba 45 rectas separadoras, pero fallaba 723 veces en el conjunto de prueba. Al usar el kernel RBF, el archivo creció a 29.19 MB por almacenar los 7,715 vectores de soporte, pero la exactitud subió **+4.84 puntos porcentuales** y los errores bajaron a menos de la tercera parte, haciendo la aplicación mucho más confiable para el usuario.

---

# CAPÍTULO III: RESULTADOS Y VALIDACIÓN

## 3.1. Pruebas de equivalencia ONNX y tiempo de inferencia

Para confirmar que la conversión de Python a ONNX no alteró las predicciones del modelo, se evaluaron las primeras 200 muestras individuales (`batch = 1`) del conjunto de prueba tanto con `modelo_digitos.pkl` (`scikit-learn`) como con `modelo_digitos.onnx` (`onnxruntime 1.32.0`):
- **Equivalencia de predicciones:** **200 de 200 coincidencias exactas (100.00 %)**.
- **Tiempo promedio de inferencia:** **5.13 ms por dígito** en ejecución unitaria sobre CPU, lo que explica la respuesta inmediata en la aplicación al presionar *Predecir Número*.

Asimismo, la presencia de la miniatura **Vista 28×28** dentro de la aplicación permitió verificar visualmente que los trazos dibujados con el dedo quedan centrados y con fondo negro antes de entrar al clasificador.

## 3.2. Resultados obtenidos y análisis de errores

Al probar `SVC(kernel='rbf', C=5)` con las **10,500 muestras inéditas de prueba**, el modelo logró **97.95 % de exactitud** (10,285 aciertos y 215 errores) y un *F1-score* promedio macro de **0.9794**. La Tabla 3 muestra las métricas detalladas por cada dígito y la Figura 3 presenta la matriz de confusión completa.

| Dígito | Precisión | *Recall* (Sensibilidad) | *F1-Score* | Muestras de prueba |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9836 | 0.9951 | **0.9893** | 1,025 |
| **1** | 0.9827 | 0.9939 | **0.9883** | 1,146 |
| **2** | 0.9785 | 0.9757 | 0.9771 | 1,072 |
| **3** | 0.9765 | 0.9748 | 0.9757 | 1,151 |
| **4** | 0.9719 | 0.9795 | 0.9757 | 1,024 |
| **5** | 0.9798 | 0.9710 | 0.9754 | 898 |
| **6** | 0.9813 | 0.9871 | 0.9842 | 1,010 |
| **7** | 0.9866 | 0.9718 | 0.9791 | 1,135 |
| **8** | 0.9830 | 0.9761 | 0.9795 | 1,005 |
| **9** | 0.9709 | 0.9691 | 0.9700 | 1,034 |
| **Promedio / Total** | **0.9795** | **0.9794** | **0.9794** | **10,500** |

*Tabla 3. Métricas de evaluación por dígito del modelo SVM-RBF (`C = 5`) sobre 10,500 muestras de prueba.*

![Matriz de confusión SVM RBF](figuras/matriz_confusion_rbf.png)  
*Figura 3. Matriz de confusión del modelo SVM RBF (`C = 5`) sobre 10,500 muestras de prueba.*

Al revisar la matriz de confusión (Figura 3), se identificaron los siguientes comportamientos reales del modelo:
- **Mayor acierto:** Los dígitos **0** (*F1* = 0.9893, solo 5 errores en 1,025 pruebas), **1** (*F1* = 0.9883, solo 7 errores en 1,146 pruebas) y **6** (*F1* = 0.9842) fueron los mejor reconocidos por tener formas cerradas o trazos verticales claramente diferenciables.
- **Confusiones más frecuentes:** El dígito **9** obtuvo el puntaje más bajo (*F1* = 0.9700), confundiéndose principalmente con el **4** (10 casos de `4` predichos como `9`, y 9 casos de `9` predichos como `4`), con el **7** (10 casos de `7` predichos como `9`) y con el **3** (8 casos). También hubo 9 confusiones de `5` como `6`. Esto ocurre porque en la escritura manual rápida los trazos curvos o inclinados de esos pares de números llegan a ser muy similares.

---

# CONCLUSIONES

*(En correspondencia directa 1 a 1 con los 4 objetivos específicos planteados)*

1. **Sobre el entrenamiento del modelo SVM-RBF:** Se entrenó satisfactoriamente el clasificador `SVC(kernel='rbf', C=5)` en Python sobre 31,500 muestras normalizadas de `digitos.csv`, generando un modelo con 7,715 vectores de soporte que alcanzó **97.95 % de exactitud** sobre 10,500 muestras de prueba.
2. **Sobre la conversión al formato ONNX:** La exportación mediante `skl2onnx` hacia `modelo_digitos.onnx` redujo el peso del archivo respecto al `.pkl` (de 47.24 MB a 29.19 MB) y conservó un **100 % de equivalencia** en las 200 muestras verificadas frente a `scikit-learn`.
3. **Sobre la construcción e integración en Android:** Se construyó la aplicación **DetectIA** en Kotlin integrando el lienzo táctil (`LienzoDibujo`), el preprocesamiento de centrado a 28×28 píxeles (`PreprocesadorDigito`) y la inferencia local con `onnxruntime-android` (`ClasificadorOnnx`), logrando predicciones sin internet con una latencia promedio de **5.13 ms** por dígito.
4. **Sobre la evaluación comparativa de desempeño:** Al contrastar el modelo RBF frente a la versión base con kernel lineal, se confirmó un incremento de **+4.84 puntos porcentuales** en exactitud (de 93.11 % a 97.95 %) y una reducción de errores del **70.26 %** (de 723 a 215 fallos), identificando además que las confusiones residuales se concentran en los pares caligráficos `4–9` y `7–9`.

---

# RECOMENDACIONES

1. **Reducir el tamaño del modelo en futuras versiones:** Evaluar la poda de vectores de soporte o comparar el SVM-RBF frente a una red neuronal convolucional ligera (CNN) cuantizada en ONNX, con el objetivo de reducir los 29.19 MB actuales del archivo empaquetado en la app sin perder exactitud.
2. **Mejorar la tolerancia a trazos inclinados:** Incorporar rotaciones leves y variaciones de grosor (*data augmentation*) en el entrenamiento, junto con una búsqueda de hiperparámetros (`C` y `gamma`), para disminuir las confusiones entre dígitos similares como `4`, `7` y `9`.
3. **Ampliar las pruebas en dispositivos físicos:** Realizar pruebas de campo con varios usuarios dibujando sobre distintos teléfonos Android para medir el consumo de batería, tiempos en procesadores de gama básica y evaluar el soporte futuro para números de varias cifras.

---

# REFERENCIAS BIBLIOGRÁFICAS

*(Fuentes técnicas y documentales de respaldo; los documentos académicos descargados como evidencia se encuentran en `bibliografia_fuentes/`.)*

- Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 1–27. https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf *(Evidencia PDF: `bibliografia_fuentes/03_Chang_Lin_2011_LIBSVM.pdf`)*
- Hsu, C.-W., Chang, C.-C., & Lin, C.-J. (2016). *A practical guide to support vector classification*. National Taiwan University. https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf *(Evidencia PDF: `bibliografia_fuentes/08_Hsu_Chang_Lin_2016_Practical_Guide_SVM.pdf`)*
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf *(Evidencia PDF: `bibliografia_fuentes/02_LeCun_et_al_1998_Gradient_Based_Learning_MNIST.pdf`)*
- ONNX Runtime developers. (2021). *ONNX Runtime* [Documentación oficial]. Microsoft. https://onnxruntime.ai/
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf *(Evidencia PDF: `bibliografia_fuentes/05_Pedregosa_et_al_2011_Scikit_Learn.pdf`)*
- `sklearn-onnx` contributors. (2024). *sklearn-onnx: Convert scikit-learn models to ONNX* [Documentación oficial]. https://onnx.ai/sklearn-onnx/

---

# ANEXOS

## Anexo 1. Flujo principal de entrenamiento y exportación en Python

```python
# --- modeloDigitosRbf.py ---
df = pd.read_csv(ruta_csv)
X = df.iloc[:, 1:785] / 255.0   # Píxeles normalizados [0, 1]
y = df.iloc[:, 0]               # Etiqueta del dígito (0 al 9)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

modelo = SVC(kernel='rbf', C=5)
modelo.fit(X_train.values, y_train.values)
joblib.dump(modelo, ruta_modelo)

# --- exportar_onnx.py ---
tipo_inicial = [('float_input', FloatTensorType([1, 784]))]
modelo_onnx = convert_sklearn(
    modelo,
    initial_types=tipo_inicial,
    options={id(modelo): {'zipmap': False}}
)
with open(ruta_onnx, "wb") as f:
    f.write(modelo_onnx.SerializeToString())
```

## Anexo 2. Ficha técnica de archivos del proyecto DetectIA

| Componente / Archivo | Tecnología / Formato | Función dentro del proyecto DetectIA |
| :--- | :--- | :--- |
| `digitos.csv` | CSV (73.22 MB, 42,000 × 785) | Conjunto de entrenamiento y prueba de dígitos 28×28 |
| `modeloDigitosRbf.py` | Python + `scikit-learn 1.9.1` | Entrenamiento de `SVC(kernel='rbf', C=5)` y evaluación |
| `exportar_onnx.py` | Python + `skl2onnx` | Conversión del clasificador `.pkl` a `modelo_digitos.onnx` |
| `modelo_digitos.onnx` | ONNX (29.19 MB) | Modelo portable empaquetado en `app/src/main/res/raw/` |
| `LienzoDibujo.kt` | Kotlin / Android Canvas | Captura táctil con suavizado cuadrático (`quadTo`) |
| `PreprocesadorDigito.kt` | Kotlin / Bitmap & FloatBuffer | Recorte, escalado 20×20, centrado de masa 28×28 y `[0, 1]` |
| `ClasificadorOnnx.kt` | Kotlin / `onnxruntime-android 1.32.0` | Sesión ONNX local, cálculo Softmax y latencia (ms) |
| `ActividadPrincipal.kt` | Kotlin / Material Design 3 | Interfaz, tema claro/oscuro, vista 28×28 y Top 3 |

*Tabla 4. Inventario técnico de componentes del proyecto DetectIA.*
