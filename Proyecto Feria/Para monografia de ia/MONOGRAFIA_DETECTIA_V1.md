# UNIVERSIDAD NACIONAL DE UCAYALI
*(Completar/ajustar según corresponda: Facultad, Escuela Profesional y Curso)*

---

**MONOGRAFÍA**

# Desarrollo de DetectIA: Aplicación Móvil Android para el Reconocimiento de Dígitos Manuscritos mediante Máquinas de Vectores de Soporte con Kernel RBF y ONNX Runtime

**Autor(es):** [Nombre(s) y Apellido(s)]  
**Docente:** [Nombre del Docente]  
**Asignatura:** [Nombre de la Asignatura]  
**Ciudad — País:** Pucallpa, Perú  
**Año:** 2026  

*(Página i)*

---

## DEDICATORIA *(Opcional)*

*[Espacio reservado para la dedicatoria personal del autor a familiares, docentes o personas que apoyaron el desarrollo del proyecto.]*

*(Página ii)*

---

## AGRADECIMIENTOS *(Opcional)*

*[Espacio reservado para agradecer a la institución, docentes del curso y compañeros que contribuyeron con la revisión y pruebas del aplicativo.]*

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
  - Metodología y enfoque .................................................. 2
- **CAPÍTULO I: MARCO CONCEPTUAL Y ANTECEDENTES** .......................... 3
  - 1.1. Definiciones básicas y conceptos clave ............................ 3
  - 1.2. Evolución histórica y contexto .................................... 4
  - 1.3. Antecedentes principales .......................................... 4
- **CAPÍTULO II: DESARROLLO Y ANÁLISIS DEL PROYECTO** ...................... 5
  - 2.1. Entrenamiento del modelo predictivo en Python (SVM-RBF) ........... 5
  - 2.2. Arquitectura e implementación de la aplicación móvil DetectIA ....... 6
  - 2.3. Análisis comparativo: SVM Lineal frente a SVM con Kernel RBF ...... 7
- **CAPÍTULO III: RESULTADOS Y VALIDACIÓN** ................................ 8
  - 3.1. Pruebas de equivalencia ONNX y latencia de inferencia ............. 8
  - 3.2. Resultados principales y métricas por clase ....................... 8
- **CONCLUSIONES** ......................................................... 10
- **RECOMENDACIONES** ...................................................... 10
- **REFERENCIAS BIBLIOGRÁFICAS** ........................................... 11
- **ANEXOS** ............................................................... 12
  - Anexo 1. Flujo de entrenamiento y exportación en Python ................ 12
  - Anexo 2. Ficha técnica de componentes y fuentes documentales ............. 13

> **Nota sobre la numeración:** En el esquema original se repetía la numeración `1.1` tanto en la *Introducción* como en el *Capítulo I*. Para mantener una estructura académica correcta, los subapartados de la *Introducción* se presentan sin numeración jerárquica de capítulo, reservando `1.x`, `2.x` y `3.x` exclusivamente para los Capítulos I, II y III. *(Página iv)*

---

## ÍNDICE DE TABLAS Y FIGURAS

**Tablas**
- **Tabla 1.** Distribución de registros por dígito en el conjunto `digitos.csv` (42,000 muestras).
- **Tabla 2.** Comparativa técnica entre las variantes SVM Lineal y SVM RBF evaluadas en el proyecto.
- **Tabla 3.** Métricas de evaluación por dígito (precisión, *recall* y *F1-score*) del modelo SVM-RBF sobre 10,500 muestras de prueba.
- **Tabla 4.** Inventario de artefactos técnicos y archivos fuente del proyecto DetectIA.

**Figuras**
- **Figura 1.** Muestras representativas de los dígitos del 0 al 9 en formato 28×28 píxeles extraídas de `digitos.csv`.
- **Figura 2.** Comparación de exactitud y cantidad de errores en prueba entre SVM Lineal y SVM RBF (`C = 5`).
- **Figura 3.** Matriz de confusión del modelo SVM RBF (`C = 5`) sobre las 10,500 muestras de prueba.

*(Página v)*

---

## RESUMEN

El presente trabajo monográfico documenta el diseño, entrenamiento e implementación de **DetectIA**, una aplicación móvil para el sistema operativo Android orientada al reconocimiento en tiempo real de dígitos manuscritos del 0 al 9. El modelo predictivo fue desarrollado en lenguaje Python utilizando la librería `scikit-learn` mediante una Máquina de Vectores de Soporte (SVM) con kernel de Función de Base Radial (RBF) y parámetro de regularización $C = 5$, entrenada sobre un conjunto de datos de 42,000 imágenes en escala de grises de 28×28 píxeles (`digitos.csv`), dividido en 75 % para entrenamiento (31,500 muestras) y 25 % para prueba (10,500 muestras). Con el fin de ejecutar la inferencia directamente en el dispositivo móvil sin conexión a internet, el modelo entrenado fue convertido al estándar abierto ONNX mediante `skl2onnx` e integrado en una aplicación nativa en Kotlin empleando `onnxruntime-android`. Asimismo, se implementó un lienzo táctil personalizado y un módulo de preprocesamiento que recorta, escala a 20 píxeles, centra por centro de masa en una matriz de 28×28 y normaliza la intensidad de tinta conforme al estándar MNIST. En la evaluación experimental, el modelo SVM-RBF alcanzó una exactitud de **97.95 %** (10,285 aciertos y 215 errores), superando en 4.84 puntos porcentuales a la versión preliminar con kernel lineal (93.11 %) y logrando una equivalencia del 100 % tras su exportación a ONNX con una latencia promedio de 5.13 ms por muestra en CPU.

**Palabras clave:** reconocimiento de dígitos manuscritos, máquina de vectores de soporte, kernel RBF, ONNX Runtime, Android, visión por computadora.

## ABSTRACT

This monograph documents the design, training, and mobile deployment of **DetectIA**, an Android application for real-time recognition of handwritten digits from 0 to 9. The predictive model was built in Python using `scikit-learn` through a Support Vector Machine (SVM) with a Radial Basis Function (RBF) kernel and regularization parameter $C = 5$, trained on a dataset of 42,000 grayscale 28×28 pixel images (`digitos.csv`), split into 75% training (31,500 samples) and 25% testing (10,500 samples). To perform offline on-device inference, the trained model was exported to the Open Neural Network Exchange (ONNX) format via `skl2onnx` and embedded into a native Kotlin Android application using `onnxruntime-android`. Additionally, a custom touch canvas and an MNIST-compliant preprocessing pipeline were implemented to crop the bounding box, scale to 20 pixels, center by center of mass into a 28×28 grid, and normalize ink intensities. Experimental evaluation showed that the SVM-RBF model achieved **97.95%** test accuracy (10,285 correct predictions and 215 errors), outperforming the preliminary linear-kernel baseline (93.11%) by 4.84 percentage points, while preserving 100% prediction equivalence after ONNX conversion with an average CPU inference latency of 5.13 ms per sample.

**Keywords:** handwritten digit recognition, support vector machine, RBF kernel, ONNX Runtime, Android, computer vision.

*(Página vi)*

---

# INTRODUCCIÓN

## Planteamiento y delimitación del tema

El reconocimiento automático de caracteres y dígitos manuscritos constituye uno de los problemas clásicos y fundamentales dentro de la inteligencia artificial y la visión por computadora, debido a la amplia variabilidad geométrica en la caligrafía humana: inclinación, grosor del trazo, centrado y proporciones (LeCun et al., 1998). Aunque existen soluciones basadas en redes neuronales profundas ejecutadas en servidores remotos, muchos escenarios educativos y prácticos requieren modelos ligeros que operen de manera autónoma directamente en dispositivos móviles.

El presente proyecto, denominado **DetectIA**, se delimita al reconocimiento de **dígitos manuscritos aislados del 0 al 9** trazados con el dedo sobre la pantalla táctil de un teléfono inteligente Android. Desde el punto de vista algorítmico, el trabajo aborda el entrenamiento de un clasificador supervisado basado en Máquinas de Vectores de Soporte (SVM) con kernel de Función de Base Radial (RBF) en Python sobre el conjunto de datos `digitos.csv` (42,000 muestras de 28×28 píxeles), su posterior conversión al formato portable ONNX y su integración local en Android mediante ONNX Runtime. No se incluye en el alcance el reconocimiento de secuencias de varios dígitos simultáneos ni la captura mediante cámara fotográfica.

## Justificación

El desarrollo de **DetectIA** se justifica por tres razones principales:

1. **Autonomía y privacidad en el dispositivo (*Edge AI*):** Al empaquetar el modelo predictivo directamente dentro de la aplicación Android, las predicciones se ejecutan sin conexión a internet ni envío de datos a servidores externos, reduciendo la latencia a milisegundos y eliminando costos de infraestructura en la nube.
2. **Eficacia del kernel RBF frente a separadores lineales:** En datos de imágenes de 784 dimensiones (28×28 píxeles), las fronteras entre dígitos visualmente cercanos (como 4 y 9, o 3 y 8) presentan relaciones no lineales. El uso del kernel RBF permite proyectar implícitamente los píxeles a un espacio de mayor dimensión, elevando sustancialmente la exactitud respecto a un modelo SVM lineal previo.
3. **Valor formativo e interoperabilidad:** El proyecto demuestra un ciclo completo de ingeniería de aprendizaje automático (*Machine Learning*), desde el entrenamiento reproducible en Python (`scikit-learn`) hasta la estandarización en ONNX y el preprocesamiento fiel en Kotlin sobre hardware móvil real.

## Objetivos

### Objetivo general
Desarrollar e implementar un aplicativo móvil Android (**DetectIA**) capaz de reconocer dígitos manuscritos del 0 al 9 dibujados por el usuario, integrando localmente un modelo predictivo entrenado en Python mediante Máquinas de Vectores de Soporte (SVM) con kernel de Función de Base Radial (RBF).

### Objetivos específicos
1. Entrenar y evaluar en Python un modelo clasificador SVM con kernel RBF sobre el conjunto de datos de dígitos normalizados (`digitos.csv`), comparando su desempeño frente a una línea base con kernel lineal.
2. Exportar el modelo entrenado al formato interoperable ONNX (`modelo_digitos.onnx`) verificando la preservación exacta de sus predicciones.
3. Implementar en Android (Kotlin) un lienzo táctil interactivo y un módulo de preprocesamiento compatible con el estándar MNIST (recorte, escalado proporcional, centrado por centro de masa a 28×28 píxeles y normalización `[0, 1]`).
4. Validar el sistema mediante métricas cuantitativas de exactitud, precisión, *recall*, *F1-score*, matriz de confusión y tiempo de inferencia.

## Metodología y enfoque

El trabajo adopta un enfoque **aplicado y cuantitativo-experimental**, estructurado en cuatro fases secuenciales:

- **Fase 1 — Preparación y partición de datos:** Lectura del archivo `digitos.csv` (42,000 filas × 785 columnas), normalización de intensidades de píxeles del rango `[0, 255]` al intervalo `[0.0, 1.0]` y división estratificada aleatoria en 75 % entrenamiento (31,500 muestras) y 25 % prueba (10,500 muestras) con semilla fija (`random_state=42`).
- **Fase 2 — Modelado y comparación:** Entrenamiento de `SVC(kernel='rbf', C=5)` en `scikit-learn`, registro del número de vectores de soporte y comparación directa frente al experimento previo con `SVC(kernel='linear')` realizado bajo la misma partición de datos.
- **Fase 3 — Conversión y despliegue móvil:** Serialización del modelo con `joblib`, conversión a ONNX mediante `skl2onnx` (`FloatTensorType([1, 784])`, `zipmap=False`) e integración en Android (`minSdk = 24`, `targetSdk = 37`, ABI `arm64-v8a`) usando `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`.
- **Fase 4 — Evaluación:** Medición de exactitud global, matriz de confusión 10×10, reporte por clase, verificación de concordancia 1:1 entre Python y ONNX Runtime y medición del tiempo de inferencia.

---

# CAPÍTULO I: MARCO CONCEPTUAL Y ANTECEDENTES

## 1.1. Definiciones básicas y conceptos clave

### Reconocimiento de dígitos manuscritos y representación MNIST
En visión por computadora, el reconocimiento de dígitos manuscritos consiste en asignar una imagen bidimensional de un trazo numérico a una de diez clases discretas $\{0, 1, \dots, 9\}$. El estándar clásico derivado del conjunto MNIST (*Modified National Institute of Standards and Technology*) representa cada dígito como una matriz de **28×28 píxeles** en escala de grises (784 características numéricas), donde el fondo corresponde a intensidad 0 y el trazo de tinta alcanza valores hasta 255 (o 1.0 tras normalización), con el dígito escalado dentro de una caja de 20×20 y centrado por su centro de masa (LeCun et al., 1998).

### Máquinas de Vectores de Soporte (SVM)
Las Máquinas de Vectores de Soporte (*Support Vector Machines*, SVM), formuladas por Cortes y Vapnik (1995), son algoritmos de aprendizaje supervisado basados en la teoría del aprendizaje estadístico. Su principio fundamental consiste en hallar el hiperplano óptimo que separa las clases maximizando el margen geométrico entre los ejemplos más cercanos de cada categoría, denominados **vectores de soporte**. Para problemas no estrictamente separables, la formulación de margen suave (*soft-margin*) introduce variables de holgura y un hiperparámetro de regularización **$C > 0$**, el cual equilibra la amplitud del margen frente a la penalización por errores de clasificación en entrenamiento (Cortes y Vapnik, 1995; Hsu et al., 2016).

### Kernel de Función de Base Radial (RBF)
Cuando las clases no son linealmente separables en el espacio original de características ($\mathbb{R}^{784}$), el truco del kernel (*kernel trick*) permite calcular productos internos en un espacio de características de dimensión superior (incluso infinita) sin realizar la transformación explícita. El kernel gaussiano o de **Función de Base Radial (RBF)** se define entre dos vectores $x_i$ y $x_j$ como:

$$K(x_i, x_j) = \exp\left(-\gamma \, \|x_i - x_j\|^2\right), \quad \gamma > 0$$

El hiperparámetro $\gamma$ controla el radio de influencia de cada vector de soporte: valores pequeños producen fronteras suaves y globales, mientras que valores grandes generan fronteras más ajustadas a los datos locales (Hsu et al., 2016). En `scikit-learn`, la opción por defecto `gamma='scale'` calcula automáticamente $\gamma = \frac{1}{n_{\text{features}} \cdot \text{Var}(X)}$.

### Clasificación multiclase *One-vs-One* (OvO)
Dado que las SVM son clasificadores binarios por naturaleza, la implementación basada en LIBSVM utilizada por `scikit-learn` (`SVC`) resuelve problemas de $K = 10$ clases mediante la estrategia **Uno contra Uno (*One-vs-One*)**. Este esquema entrena $\frac{K(K - 1)}{2} = 45$ clasificadores binarios, uno por cada par de dígitos distintos, y asigna la clase final por votación mayoritaria (Hsu y Lin, 2002; Chang y Lin, 2011).

### Formato ONNX y ONNX Runtime en dispositivos móviles
**ONNX** (*Open Neural Network Exchange*) es un formato abierto estándar para representar modelos de aprendizaje automático como grafos computacionales independientes del entorno de entrenamiento (Bai et al., 2019). Mediante la herramienta `skl2onnx`, los modelos entrenados en `scikit-learn` pueden serializarse en archivos `.onnx` ejecutables por **ONNX Runtime**, un motor de inferencia de alto rendimiento multiplataforma que provee enlaces nativos para Android (`onnxruntime-android`), permitiendo predicciones locales de baja latencia sin depender de un intérprete Python en el teléfono (ONNX Runtime developers, 2021).

## 1.2. Evolución histórica y contexto

El reconocimiento de dígitos manuscritos sirvió durante décadas como banco de pruebas central para algoritmos de clasificación. En 1998, LeCun, Bottou, Bengio y Haffner consolidaron el conjunto MNIST (60,000 imágenes de entrenamiento y 10,000 de prueba) y demostraron el potencial de las redes neuronales convolucionales (LeNet-5). Paralelamente, tras la introducción de las SVM de margen suave por Cortes y Vapnik (1995), los clasificadores basados en kernels alcanzaron un desempeño altamente competitivo en el mismo problema gracias a su sólida base matemática de optimización convexa, evitando mínimos locales propios de las redes neuronales de la época.

La difusión práctica de las SVM se aceleró con el desarrollo de **LIBSVM** (Chang y Lin, 2011), biblioteca que implementó algoritmos eficientes de optimización secuencial mínima (SMO) y soporte multiclase, y con su integración en **scikit-learn** (Pedregosa et al., 2011), que democratizó el entrenamiento en Python. En la última década, la evolución de los procesadores ARM en teléfonos inteligentes y de motores portables como ONNX Runtime ha permitido trasladar modelos clásicos y profundos desde computadoras de escritorio directamente hacia aplicaciones móviles autónomas.

## 1.3. Antecedentes principales

Diversos estudios respaldan el uso de SVM con kernel RBF para el reconocimiento de dígitos manuscritos:

- **Hsu y Lin (2002)** compararon sistemáticamente estrategias multiclase (*One-vs-One*, *One-vs-All* y DAGSVM) sobre conjuntos de referencia incluyendo dígitos manuscritos, concluyendo que *One-vs-One* con kernel RBF ofrece una excelente combinación de precisión y eficiencia de entrenamiento en problemas de múltiples clases.
- **Sharma (2012)** evaluó clasificadores SVM sobre MNIST frente a redes neuronales tradicionales, mostrando que una adecuada selección del kernel RBF y del parámetro $C$ permite capturar variaciones y distorsiones caligráficas con tasas de error muy bajas.
- **Dixit, Kushwah y Pashine (2021)** compararon algoritmos de aprendizaje automático y profundo sobre dígitos manuscritos (SVM, perceptrón multicapa y CNN), evidenciando que SVM constituye una alternativa robusta y precisa en escenarios donde se busca simplicidad de entrenamiento y alta capacidad de generalización sobre vectores de 784 píxeles.

---

# CAPÍTULO II: DESARROLLO Y ANÁLISIS DEL PROYECTO

## 2.1. Entrenamiento del modelo predictivo en Python (SVM-RBF)

### Conjunto de datos y preprocesamiento en entrenamiento
El entrenamiento se realizó en el script `modeloDigitosRbf.py` utilizando el archivo `digitos.csv` (73.22 MB), compuesto por **42,000 registros y 785 columnas**: la primera columna contiene la etiqueta real del dígito (`0` a `9`) y las 784 columnas restantes representan la intensidad en escala de grises `[0, 255]` de una imagen de 28×28 píxeles. La Tabla 1 resume la distribución de muestras por dígito, observándose un conjunto equilibrado (entre 3,795 y 4,684 registros por clase).

| Dígito | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | **Total** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Muestras** | 4,132 | 4,684 | 4,177 | 4,351 | 4,072 | 3,795 | 4,137 | 4,401 | 4,063 | 4,188 | **42,000** |
| **Proporción** | 9.84% | 11.15% | 9.95% | 10.36% | 9.70% | 9.04% | 9.85% | 10.48% | 9.67% | 9.97% | **100%** |

*Tabla 1. Distribución de registros por dígito en el conjunto `digitos.csv`.*

![Muestras representativas del conjunto de datos](figuras/muestras_dataset.png)  
*Figura 1. Muestras representativas de los dígitos del 0 al 9 en formato 28×28 píxeles extraídas de `digitos.csv`.*

Cada vector de entrada fue normalizado dividiendo entre `255.0` para llevar los valores al rango `[0.0, 1.0]`. Posteriormente, mediante `train_test_split(..., test_size=0.25, random_state=42)`, se conformaron **31,500 muestras de entrenamiento** (75 %) y **10,500 muestras de prueba** (25 %).

### Configuración del modelo y exportación a ONNX
Se instanció el clasificador `SVC(kernel='rbf', C=5)` en `scikit-learn` (versión 1.9.1), manteniendo `gamma='scale'`, cuyo valor calculado sobre los datos de entrenamiento fue $\gamma \approx 0.013394$. Al finalizar el ajuste sobre las 31,500 muestras, el modelo retuvo **7,715 vectores de soporte** distribuidos en las 10 clases (`[527, 342, 876, 883, 806, 965, 598, 682, 1032, 1004]`) conformando 45 clasificadores binarios *One-vs-One*.

El modelo entrenado se serializó inicialmente con `joblib` en `modelos_guardados_rbf/modelo_digitos.pkl` (47.24 MB). A continuación, el script `exportar_onnx.py` convirtió el objeto `SVC` mediante `skl2onnx.convert_sklearn`, especificando un tensor de entrada `FloatTensorType([1, 784])` bajo el nombre `'float_input'` y la opción `zipmap=False` para obtener directamente arreglos numéricos en lugar de diccionarios complejos en Android. El archivo resultante `modelo_digitos.onnx` ocupó **29.19 MB** y fue integrado en los recursos de la aplicación (`DetectIA/app/src/main/res/raw/modelo_digitos.onnx`).

## 2.2. Arquitectura e implementación de la aplicación móvil DetectIA

La aplicación móvil **DetectIA** (`unu.edu.detectia`) fue desarrollada en lenguaje **Kotlin** para Android (`minSdk = 24`, `targetSdk = 37`, arquitectura `arm64-v8a`), utilizando componentes Material Design 3 y la dependencia `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`. Su arquitectura modular consta de cuatro clases principales:

1. **`LienzoDibujo.kt` (Captura táctil):** Vista cuadrada personalizada que registra eventos táctiles (`ACTION_DOWN`, `ACTION_MOVE`, `ACTION_UP`) interpolando trazos suaves mediante curvas cuadráticas de Bézier (`Path.quadTo`) con un pincel redondeado de grosor `56 px`. Adapta dinámicamente el fondo y el color de tinta según el tema claro u oscuro de la interfaz.
2. **`PreprocesadorDigito.kt` (Alineación al estándar MNIST):** Para que el dibujo libre realizado con el dedo coincida con la distribución espacial de `digitos.csv`, el preprocesador ejecuta un algoritmo de seis pasos:
   - Cálculo de la intensidad de tinta por píxel (invirtiendo el canal rojo cuando el lienzo utiliza fondo blanco y trazo negro).
   - Detección del rectángulo delimitador (*bounding box*) con umbral de tinta `UMBRAL_TINTA = 15`.
   - Recorte del dígito y escalado proporcional manteniendo la relación de aspecto dentro de una caja máxima de **20×20 píxeles**.
   - Cálculo del **centro de masa** $(\bar{x}, \bar{y})$ ponderado por intensidad de tinta para desplazar y centrar el dígito en un lienzo de **28×28 píxeles**.
   - Generación de una miniatura visual de 28×28 para mostrar al usuario qué recibe exactamente el modelo.
   - Emisión de un `FloatBuffer` de 784 elementos normalizados en `[0.0, 1.0]` con fondo `0.0` (negro) y trazo `1.0` (blanco), independientemente del tema visual activo.
3. **`ClasificadorOnnx.kt` (Inferencia local):** Gestiona una única instancia de `OrtEnvironment` y `OrtSession`. En la carga inicial copia `R.raw.modelo_digitos` al directorio de caché interno de la app para evitar lecturas repetidas desde APK comprimido. Durante la predicción, construye un `OnnxTensor` de forma `[1, 784]`, ejecuta `sesionOnnx.run(...)`, extrae la etiqueta ganadora del primer tensor de salida y transforma las 10 puntuaciones del segundo tensor en porcentajes de confianza del 0 % al 100 % mediante la función **Softmax** numéricamente estable, midiendo además el tiempo de inferencia con `System.nanoTime()`.
4. **`ActividadPrincipal.kt` (Controlador y UI):** Coordina la carga asíncrona del modelo en un hilo secundario (`Executors.newSingleThreadExecutor()`), habilita el botón *Predecir Número*, muestra el dígito detectado, la seguridad porcentual, la latencia en milisegundos, la vista previa de 28×28 y las barras de progreso del **Top 3 de probabilidades**, además de permitir alternar entre modo claro y oscuro mediante `SharedPreferences`.

## 2.3. Análisis comparativo: SVM Lineal frente a SVM con Kernel RBF

Durante el desarrollo previo del proyecto se evaluó también un modelo base con kernel lineal (`modeloDigitosLinear.py`), exportado a formato JSON (`modelo_linear_android.json`) mediante multiplicación manual de pesos en Android. La Tabla 2 contrasta ambos enfoques implementados en el repositorio bajo la misma partición de datos (`test_size = 0.25`, `random_state = 42`).

| Criterio evaluado | Versión previa: SVM Lineal | Versión final: SVM RBF (`C = 5`) |
| :--- | :---: | :---: |
| **Kernel y estrategia** | Lineal (*One-vs-One*) | RBF gaussiano ($\gamma \approx 0.01339$, *One-vs-One*) |
| **Formato de despliegue** | JSON de pesos (`45 × 784`) | ONNX (`modelo_digitos.onnx`) + ONNX Runtime |
| **Tamaño del artefacto en Android** | **0.26 MB** (268.6 KB) | **29.19 MB** (30.6 MB) |
| **Exactitud en prueba (10,500)** | 93.11 % (9,777 aciertos) | **97.95 %** (10,285 aciertos) |
| **Errores en prueba** | 723 errores | **215 errores** (-70.26 % de reducción) |

*Tabla 2. Comparativa técnica entre las variantes SVM Lineal y SVM RBF evaluadas en el proyecto.*

![Comparativa SVM Lineal vs SVM RBF](figuras/comparativa_linear_vs_rbf.png)  
*Figura 2. Comparación de exactitud y cantidad de errores en prueba entre SVM Lineal y SVM RBF (`C = 5`).*

El análisis crítico revela un claro compromiso (*trade-off*) entre **capacidad predictiva** y **huella de almacenamiento**: el modelo lineal requería solo 45 vectores de pesos (0.26 MB), pero su frontera hiperplanar no logra separar con suficiente precisión trazos curvos o ambiguos, cometiendo 723 errores. En cambio, el kernel RBF requiere almacenar los 7,715 vectores de soporte dentro del grafo ONNX (29.19 MB), incrementando el tamaño del APK, pero reduce los errores en más de un 70 % y ofrece una experiencia mucho más confiable para el usuario final en pantalla táctil.

---

# CAPÍTULO III: RESULTADOS Y VALIDACIÓN

## 3.1. Pruebas de equivalencia ONNX y latencia de inferencia

Antes de empaquetar el modelo en Android, se validó la fidelidad numérica de la conversión `scikit-learn` $\rightarrow$ ONNX comparando las predicciones de `modelo_digitos.pkl` frente a `modelo_digitos.onnx` ejecutado mediante `onnxruntime` (v1.32.0) sobre las primeras 200 muestras individuales (`batch = 1`) del conjunto de prueba:

- **Concordancia ONNX vs. scikit-learn:** **200 / 200 coincidencias exactas (100.00 %)**.
- **Latencia promedio de inferencia por muestra:** **5.13 ms** en ejecución unitaria sobre CPU en entorno de prueba (lo cual garantiza respuesta prácticamente instantánea al pulsar *Predecir Número*).

Adicionalmente, el flujo integrado en la interfaz `actividad_principal.xml` permite al usuario comprobar visualmente la calidad de su trazo mediante la miniatura **Vista 28×28** junto al dígito predicho, la seguridad porcentual y el desglose del Top 3 de probabilidades, facilitando la detección inmediata de dibujos descentrados o incompletos.

## 3.2. Resultados principales y métricas por clase

Evaluado sobre las **10,500 muestras inéditas de prueba**, el modelo `SVC(kernel='rbf', C=5)` obtuvo una exactitud global de **97.95 %** (10,285 predicciones correctas y 215 errores) y un *F1-score* promedio macro de **0.9794**. La Tabla 3 detalla las métricas desagregadas para cada dígito del 0 al 9.

| Dígito | Precisión | *Recall* (Sensibilidad) | *F1-Score* | Soporte (muestras) |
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

*Tabla 3. Métricas de evaluación por dígito del modelo SVM-RBF (`C = 5`) sobre el conjunto de prueba.*

![Matriz de confusión SVM RBF](figuras/matriz_confusion_rbf.png)  
*Figura 3. Matriz de confusión del modelo SVM RBF (`C = 5`) sobre las 10,500 muestras de prueba.*

A partir de la matriz de confusión (Figura 3) y la Tabla 3 se desprenden los siguientes hallazgos principales:
- Los dígitos con mejor desempeño fueron el **0** (*F1* = 0.9893, con solo 5 fallos sobre 1,025 muestras), el **1** (*F1* = 0.9883, 7 fallos sobre 1,146 muestras) y el **6** (*F1* = 0.9842), debido a que sus trazos presentan geometrías cerradas o verticales altamente diferenciables.
- El dígito con mayor dificultad relativa fue el **9** (*F1* = 0.9700), concentrando sus principales confusiones con el **4** (9 casos de 9 clasificados como 4, y 10 casos de 4 clasificados como 9) y con el **3** (8 casos) y el **7** (10 casos de 7 clasificados como 9), lo cual responde a similitudes caligráficas naturales cuando el lazo superior del 9 queda abierto o su trazo inferior se inclina.
- También se observó una confusión moderada entre **5** y **6** (9 casos) y entre **3** y **5** (7 casos), consistente con la literatura clásica sobre MNIST sin aumento de datos.

---

# CONCLUSIONES

1. Se desarrolló satisfactoriamente la aplicación móvil Android **DetectIA** integrando un modelo predictivo de dígitos manuscritos (0 al 9) entrenado en Python con Máquinas de Vectores de Soporte (SVM) y kernel de Función de Base Radial (RBF), operando de forma completamente local y sin conexión a internet.
2. El modelo `SVC(kernel='rbf', C=5)` entrenado con 31,500 muestras alcanzó una **exactitud de 97.95 %** (10,285 aciertos y 215 errores) sobre 10,500 muestras de prueba, superando ampliamente al modelo lineal previo (93.11 %) al reducir en un **70.26 %** los errores de clasificación.
3. La exportación del modelo mediante `skl2onnx` y su ejecución en `ONNX Runtime` conservaron el **100 % de equivalencia** en las predicciones verificadas, con un tiempo de inferencia promedio de **5.13 ms** por dígito, permitiendo una interacción fluida en tiempo real.
4. La implementación de un preprocesador compatible con MNIST en Kotlin (`PreprocesadorDigito.kt`) —incluyendo recorte por caja delimitadora, escalado a 20 píxeles, centrado por centro de masa en 28×28 y normalización invariante al tema claro/oscuro— resultó determinante para conectar los trazos táctiles del usuario con el espacio vectorial esperado por el modelo.

---

# RECOMENDACIONES

1. **Optimización de tamaño y arquitectura:** Explorar técnicas de reducción de vectores de soporte o comparar en futuras versiones con redes neuronales convolucionales compactas (por ejemplo, una CNN ligera cuantizada a INT8 en ONNX), con el propósito de disminuir los 29.19 MB actuales del archivo `.onnx` manteniendo o superando el 97.95 % de exactitud.
2. **Aumento de datos (*Data Augmentation*) y búsqueda de hiperparámetros:** Incorporar pequeñas rotaciones, traslaciones y variaciones de grosor sobre las imágenes de entrenamiento, además de una validación cruzada sistemática (*Grid Search*) sobre $C$ y $\gamma$, para mejorar el reconocimiento de trazos inclinados en pantalla táctil, especialmente entre los pares 4–9 y 7–9.
3. **Pruebas de usabilidad y ampliación funcional:** Realizar pruebas con múltiples usuarios reales sobre distintos dispositivos Android para medir la latencia en hardware móvil de gama media/baja y evaluar la extensión del aplicativo hacia el reconocimiento de números de múltiples cifras mediante segmentación automática de trazos.

---

# REFERENCIAS BIBLIOGRÁFICAS

*(Todas las fuentes académicas listadas con archivo PDF se encuentran descargadas en la carpeta `bibliografia_fuentes/` del proyecto como evidencia documental.)*

- Bai, J., Lu, F., Zhang, K., et al. (2019). *ONNX: Open Neural Network Exchange* [Repositorio de software]. GitHub. https://github.com/onnx/onnx (Documentación de `sklearn-onnx`: https://onnx.ai/sklearn-onnx/)
- Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 1–27. https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf *(Evidencia PDF: `bibliografia_fuentes/03_Chang_Lin_2011_LIBSVM.pdf`)*
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. https://doi.org/10.1007/BF00994018
- Dixit, R., Kushwah, R., & Pashine, S. (2021). Handwritten digit recognition using machine and deep learning algorithms. *International Journal of Computer Applications*, 176(42) / arXiv:2106.12614. https://arxiv.org/pdf/2106.12614 *(Evidencia PDF: `bibliografia_fuentes/07_Pashine_et_al_2021_Handwritten_Digit_ML_DL_arXiv2106.12614.pdf`)*
- Hsu, C.-W., Chang, C.-C., & Lin, C.-J. (2016). *A practical guide to support vector classification*. Department of Computer Science, National Taiwan University. https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf *(Evidencia PDF: `bibliografia_fuentes/08_Hsu_Chang_Lin_2016_Practical_Guide_SVM.pdf`)*
- Hsu, C.-W., & Lin, C.-J. (2002). A comparison of methods for multiclass support vector machines. *IEEE Transactions on Neural Networks*, 13(2), 415–425. https://www.csie.ntu.edu.tw/~cjlin/papers/multisvm.pdf *(Evidencia PDF: `bibliografia_fuentes/04_Hsu_Lin_2002_Multiclass_SVM.pdf`)*
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf *(Evidencia PDF: `bibliografia_fuentes/02_LeCun_et_al_1998_Gradient_Based_Learning_MNIST.pdf`)*
- Lin, H.-T., Lin, C.-J., & Weng, R. C. (2007). A note on Platt's probabilistic outputs for support vector machines. *Machine Learning*, 68(3), 267–276. https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf *(Evidencia PDF: `bibliografia_fuentes/09_Lin_Lin_Weng_2007_Platt_Probabilistic_SVM.pdf`)*
- ONNX Runtime developers. (2021). *ONNX Runtime* [Documentación oficial de software]. Microsoft. https://onnxruntime.ai/
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf *(Evidencia PDF: `bibliografia_fuentes/05_Pedregosa_et_al_2011_Scikit_Learn.pdf`)*
- Sharma, A. (2012). *Handwritten digit recognition using support vector machine*. arXiv:1203.3847. https://arxiv.org/pdf/1203.3847 *(Evidencia PDF: `bibliografia_fuentes/06_Sharma_2012_Handwritten_Digit_SVM_arXiv1203.3847.pdf`)*

---

# ANEXOS

## Anexo 1. Flujo de entrenamiento y exportación en Python

Extracto principal del entrenamiento (`modeloDigitosRbf.py`) y conversión a ONNX (`exportar_onnx.py`):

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

## Anexo 2. Ficha técnica de componentes y fuentes documentales

| Componente / Archivo | Tecnología / Formato | Función dentro del proyecto DetectIA |
| :--- | :--- | :--- |
| `digitos.csv` | CSV (73.22 MB, 42,000 × 785) | Conjunto de entrenamiento y prueba de dígitos 28×28 |
| `modeloDigitosRbf.py` | Python + `scikit-learn 1.9.1` | Entrenamiento de `SVC(kernel='rbf', C=5)` y evaluación |
| `exportar_onnx.py` | Python + `skl2onnx` | Conversión del clasificador `.pkl` a `modelo_digitos.onnx` |
| `modelo_digitos.onnx` | ONNX (29.19 MB) | Modelo portable incrustado en `app/src/main/res/raw/` |
| `LienzoDibujo.kt` | Kotlin / Android Canvas | Captura táctil con suavizado cuadrático (`quadTo`) |
| `PreprocesadorDigito.kt` | Kotlin / Bitmap & FloatBuffer | Recorte, escalado 20×20, centrado de masa 28×28 y `[0, 1]` |
| `ClasificadorOnnx.kt` | Kotlin / `onnxruntime-android 1.32.0` | Sesión ONNX local, cálculo Softmax y latencia (ms) |
| `ActividadPrincipal.kt` | Kotlin / Material Design 3 | Interfaz, tema claro/oscuro, vista 28×28 y Top 3 |

*Tabla 4. Inventario de artefactos técnicos y archivos fuente del proyecto DetectIA.*
