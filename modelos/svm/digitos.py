# ==============================================================================
# PROYECTO: DetectIA - Clasificación de Dígitos Manuscritos
# Modelo SVM Lineal Mejorado:
#   - Multi-dataset (digitos.csv + MNIST + QMNIST + EMNIST Digits + USPS)
#   - Deduplicación SHA-256 sin fuga hacia datos_test.npz
#   - Data Augmentation (rotación, traslación y escala)
#   - Entrenamiento por épocas (50+ épocas) con SGDClassifier(loss='hinge')
# ==============================================================================

import gzip
import hashlib
import json
import os
import struct
import sys
import urllib.request
import zipfile
from time import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import center_of_mass, rotate, shift, zoom
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    hinge_loss,
)
from sklearn.model_selection import train_test_split

MODO_GUI = "--gui" in sys.argv
if not MODO_GUI:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

SEMILLA = 42
EPOCAS = 50
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
CARPETA_DATOS = os.path.join(ROOT_DIR, "datos")
CARPETA_CACHE = os.path.join(CARPETA_DATOS, "cache_datasets")
CARPETA_IMG = os.path.join(ROOT_DIR, "img")
CARPETA_MODELOS_RAIZ = os.path.join(ROOT_DIR, "modelos")
CARPETA_SALIDA_SVM = BASE_DIR

os.makedirs(CARPETA_DATOS, exist_ok=True)
os.makedirs(CARPETA_CACHE, exist_ok=True)
os.makedirs(CARPETA_IMG, exist_ok=True)
os.makedirs(CARPETA_SALIDA_SVM, exist_ok=True)


def localizar_dataset():
    """Localiza digitos.csv tolerando rutas en minúsculas o mayúsculas."""
    rutas_posibles = [
        os.path.join(CARPETA_DATOS, "digitos.csv"),
        os.path.join(ROOT_DIR, "DATOS", "digitos.csv"),
        "digitos.csv",
        os.path.join("datos", "digitos.csv"),
    ]
    for ruta in rutas_posibles:
        if os.path.exists(ruta):
            return ruta
    return None


def mostrar_num(in_data, titulo="Dígito 28x28", guardar_en=None):
    """Convierte un vector de 784 píxeles en matriz 28x28 y lo renderiza."""
    matriz = np.array(in_data.values if hasattr(in_data, "values") else in_data)
    plt.figure(figsize=(4, 4))
    plt.imshow(matriz.reshape(28, 28), cmap="gray")
    plt.title(titulo)
    plt.axis("off")
    plt.tight_layout()
    if guardar_en:
        plt.savefig(guardar_en, dpi=150)
    if MODO_GUI:
        plt.show()
    plt.close()


def plot_cm(cm, classes, guardar_en=None):
    """Genera y guarda el mapa de calor de la matriz de confusión."""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title("Matriz de confusión — SVM Lineal Mejorado (50 épocas)")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0
    for indice_fila in range(cm.shape[0]):
        for indice_columna in range(cm.shape[1]):
            valor = cm[indice_fila, indice_columna]
            color = "white" if valor > thresh else "black"
            plt.text(
                indice_columna,
                indice_fila,
                valor,
                color=color,
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=9,
            )
    plt.ylabel("Valores reales")
    plt.xlabel("Valores predichos")
    plt.tight_layout()
    if guardar_en:
        plt.savefig(guardar_en, dpi=150)
    if MODO_GUI:
        plt.show()
    plt.close()


def preprocesar_imagen_mnist(matriz_gris):
    """Normaliza una imagen al estándar MNIST 28x28 centrado por centro de masa."""
    img = Image.fromarray(matriz_gris.astype(np.uint8), mode="L")
    bbox = img.getbbox()
    if not bbox:
        return np.zeros((28, 28), dtype=np.uint8)

    recorte = img.crop(bbox)
    w, h = recorte.size
    if w > h:
        nuevo_w = 20
        nuevo_h = max(1, int(round((h * 20.0) / w)))
    else:
        nuevo_h = 20
        nuevo_w = max(1, int(round((w * 20.0) / h)))

    recorte_esc = recorte.resize((nuevo_w, nuevo_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(recorte_esc, ((28 - nuevo_w) // 2, (28 - nuevo_h) // 2))
    matriz = np.array(canvas, dtype=np.float32)

    max_val = np.max(matriz)
    if max_val > 0:
        matriz = (matriz / max_val) * 255.0

    if np.sum(matriz) > 0:
        cy, cx = center_of_mass(matriz)
        matriz = shift(matriz, [13.5 - cy, 13.5 - cx], order=1, mode="constant", cval=0.0)

    return np.clip(matriz, 0, 255).astype(np.uint8)


def descargar_archivo(url, destino):
    """Descarga un archivo con User-Agent si no existe en caché."""
    if os.path.exists(destino) and os.path.getsize(destino) > 0:
        return destino
    print(f"   Descargando {os.path.basename(destino)}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(destino, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return destino


def leer_idx_imagenes(contenido_bytes):
    """Decodifica formato binario IDX3 (imágenes)."""
    _, n, filas, cols = struct.unpack(">IIII", contenido_bytes[:16])
    arr = np.frombuffer(contenido_bytes[16:], dtype=np.uint8)
    return arr.reshape(n, filas, cols)


def leer_idx_etiquetas(contenido_bytes):
    """Decodifica formato binario IDX1 (etiquetas)."""
    _, _ = struct.unpack(">II", contenido_bytes[:8])
    return np.frombuffer(contenido_bytes[8:], dtype=np.uint8).astype(np.int64)


def cargar_idx_gz(url_img, nombre_img, url_lbl, nombre_lbl):
    """Descarga y lee un par de archivos IDX comprimidos en .gz."""
    ruta_img = descargar_archivo(url_img, os.path.join(CARPETA_CACHE, nombre_img))
    ruta_lbl = descargar_archivo(url_lbl, os.path.join(CARPETA_CACHE, nombre_lbl))
    with gzip.open(ruta_img, "rb") as f:
        imgs = leer_idx_imagenes(f.read())
    with gzip.open(ruta_lbl, "rb") as f:
        lbls = leer_idx_etiquetas(f.read())
    return imgs, lbls


def cargar_todos_los_datasets():
    """
    Reúne toda la data posible de dígitos manuscritos en formato 28x28 (784 px):
      1. digitos.csv (local, 42.000)
      2. MNIST train + test (70.000)
      3. QMNIST train + test (120.000)
      4. EMNIST Digits train + test (280.000, con corrección de orientación)
      5. USPS (9.298, escalado 16x16 -> 28x28 estándar MNIST)
    """
    fuentes_x = []
    fuentes_y = []

    # 1. digitos.csv local
    ruta_csv = localizar_dataset()
    if ruta_csv:
        print(f"1. Cargando dataset local '{ruta_csv}'...")
        df_local = pd.read_csv(ruta_csv)
        print("\n--- Información del DataFrame base (digitos.csv) ---")
        df_local.info()
        print("\n--- Primeros 5 registros ---")
        print(df_local.head())
        X_csv = df_local.iloc[:, 1:785].values.astype(np.uint8)
        y_csv = df_local.iloc[:, 0].values.astype(np.int64)
        fuentes_x.append(X_csv)
        fuentes_y.append(y_csv)
        print(f"   [OK] digitos.csv: {len(X_csv):,} muestras")

    # 2. MNIST (70.000)
    print("2. Cargando MNIST (train + test)...")
    base_mnist = "https://storage.googleapis.com/cvdf-datasets/mnist"
    for split in ("train", "t10k"):
        imgs, lbls = cargar_idx_gz(
            f"{base_mnist}/{split}-images-idx3-ubyte.gz",
            f"mnist-{split}-images.gz",
            f"{base_mnist}/{split}-labels-idx1-ubyte.gz",
            f"mnist-{split}-labels.gz",
        )
        fuentes_x.append(imgs.reshape(-1, 784))
        fuentes_y.append(lbls)
    print("   [OK] MNIST: 70,000 muestras")

    # 3. QMNIST (120.000)
    print("3. Cargando QMNIST (train + test)...")
    base_qmnist = "https://raw.githubusercontent.com/facebookresearch/qmnist/main"
    for split in ("train", "test"):
        ruta_img = descargar_archivo(
            f"{base_qmnist}/qmnist-{split}-images-idx3-ubyte.gz",
            os.path.join(CARPETA_CACHE, f"qmnist-{split}-images.gz"),
        )
        ruta_lbl = descargar_archivo(
            f"{base_qmnist}/qmnist-{split}-labels-idx2-int.gz",
            os.path.join(CARPETA_CACHE, f"qmnist-{split}-labels.gz"),
        )
        with gzip.open(ruta_img, "rb") as f:
            imgs = leer_idx_imagenes(f.read())
        with gzip.open(ruta_lbl, "rb") as f:
            raw = f.read()
        _, n_rows, n_cols = struct.unpack(">III", raw[:12])
        lbls = np.frombuffer(raw[12:], dtype=">i4").reshape(n_rows, n_cols)[:, 0].astype(np.int64)
        fuentes_x.append(imgs.reshape(-1, 784))
        fuentes_y.append(lbls)
    print("   [OK] QMNIST: 120,000 muestras")

    # 4. EMNIST Digits (280.000)
    print("4. Cargando EMNIST Digits (280,000 muestras)...")
    ruta_emnist_zip = descargar_archivo(
        "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
        os.path.join(CARPETA_CACHE, "emnist-gzip.zip"),
    )
    with zipfile.ZipFile(ruta_emnist_zip, "r") as zf:
        for split in ("train", "test"):
            with zf.open(f"gzip/emnist-digits-{split}-images-idx3-ubyte.gz") as fi:
                imgs = leer_idx_imagenes(gzip.decompress(fi.read()))
            with zf.open(f"gzip/emnist-digits-{split}-labels-idx1-ubyte.gz") as fl:
                lbls = leer_idx_etiquetas(gzip.decompress(fl.read()))
            # EMNIST viene rotado/transpuesto; .transpose(0, 2, 1) corrige la orientación
            imgs = imgs.transpose(0, 2, 1).copy()
            fuentes_x.append(imgs.reshape(-1, 784))
            fuentes_y.append(lbls)
    print("   [OK] EMNIST Digits: 280,000 muestras")

    # 5. USPS (9.298)
    print("5. Cargando USPS (OpenML) y normalizando 16x16 -> 28x28...")
    try:
        X_usps_raw, y_usps_raw = fetch_openml(
            "usps", version=2, return_X_y=True, as_frame=False, data_home=CARPETA_CACHE
        )
        # USPS en OpenML viene en rango [-1, 1]; pasamos a [0, 255]
        X_usps_u8 = np.clip((X_usps_raw + 1.0) * 127.5, 0, 255).astype(np.uint8)
        X_usps_28 = np.array(
            [preprocesar_imagen_mnist(img.reshape(16, 16)).reshape(784) for img in X_usps_u8],
            dtype=np.uint8,
        )
        # En OpenML las etiquetas de USPS son '1'..'10' donde '10' o '0' depende de versión -> ajustar a 0..9
        y_usps_int = y_usps_raw.astype(np.int64)
        if y_usps_int.min() == 1 and y_usps_int.max() == 10:
            y_usps_int = y_usps_int - 1
        fuentes_x.append(X_usps_28)
        fuentes_y.append(y_usps_int)
        print(f"   [OK] USPS: {len(X_usps_28):,} muestras")
    except Exception as e:
        print(f"   [AVISO] No se pudo cargar USPS ({e}); continuando con el resto.")

    X_total = np.vstack(fuentes_x)
    y_total = np.concatenate(fuentes_y)
    assert set(np.unique(y_total).tolist()) == set(range(10)), f"Etiquetas inválidas: {np.unique(y_total)}"
    print(f"\nTotal bruto combinado: {len(X_total):,} muestras (etiquetas 0-9 verificadas).")
    return X_total, y_total


def deduplicar_sin_fuga(X_total, y_total, hashes_test_fijo=None):
    """Elimina duplicados exactos por SHA-256 y excluye el set de prueba fijo."""
    vistos = set(hashes_test_fijo) if hashes_test_fijo else set()
    indices_unicos = []
    for idx in range(len(X_total)):
        h = hashlib.sha256(X_total[idx].tobytes()).digest()
        if h not in vistos:
            vistos.add(h)
            indices_unicos.append(idx)
    X_limpio = X_total[indices_unicos]
    y_limpio = y_total[indices_unicos]
    print(f"Muestras únicas tras deduplicación SHA-256: {len(X_limpio):,}")
    return X_limpio, y_limpio


def generar_data_augmentation(X_u8, y_arr, copias=1, seed=SEMILLA):
    """
    Aplica Data Augmentation realista sobre imágenes 28x28:
      - Rotación aleatoria entre -12° y +12°
      - Traslación aleatoria entre -2 y +2 píxeles en X e Y
      - Escalado ligero (zoom) entre 0.90x y 1.10x
    """
    rng = np.random.default_rng(seed)
    n = len(X_u8)
    X_aug = np.empty((n * copias, 784), dtype=np.uint8)
    y_aug = np.tile(y_arr, copias)

    print(f"Generando {n * copias:,} muestras aumentadas (rotación ±12°, traslación ±2px, escala 0.9-1.1)...")
    t0 = time()
    for c in range(copias):
        offset = c * n
        angulos = rng.uniform(-12.0, 12.0, size=n)
        dx = rng.uniform(-2.0, 2.0, size=n)
        dy = rng.uniform(-2.0, 2.0, size=n)
        escalas = rng.uniform(0.90, 1.10, size=n)

        for i in range(n):
            img = X_u8[i].reshape(28, 28).astype(np.float32)
            # Rotación
            img = rotate(img, angulos[i], reshape=False, order=1, mode="constant", cval=0.0)
            # Zoom centrado
            z = escalas[i]
            if abs(z - 1.0) > 0.01:
                zoomed = zoom(img, z, order=1)
                zh, zw = zoomed.shape
                if z > 1.0:
                    sy, sx = (zh - 28) // 2, (zw - 28) // 2
                    img = zoomed[sy:sy + 28, sx:sx + 28]
                else:
                    pad = np.zeros((28, 28), dtype=np.float32)
                    sy, sx = (28 - zh) // 2, (28 - zw) // 2
                    pad[sy:sy + zh, sx:sx + zw] = zoomed
                    img = pad
            # Traslación
            img = shift(img, [dy[i], dx[i]], order=1, mode="constant", cval=0.0)
            X_aug[offset + i] = np.clip(img, 0, 255).astype(np.uint8).reshape(784)

            if (offset + i + 1) % 100000 == 0:
                print(f"   Progreso augmentation: {offset + i + 1:,}/{n * copias:,} ({time() - t0:.1f}s)")

    print(f"   [OK] Data Augmentation completado en {time() - t0:.1f}s.")
    return X_aug, y_aug


def main():
    inicio_global = time()

    # 1. Cargar conjunto de prueba oficial del proyecto (para evitar fugas y evaluar alineado a la web)
    ruta_test_fijo = os.path.join(CARPETA_MODELOS_RAIZ, "datos_test.npz")
    hashes_test = set()
    X_test_fijo = y_test_fijo = None
    if os.path.exists(ruta_test_fijo):
        datos_fijos = np.load(ruta_test_fijo)
        X_test_fijo = datos_fijos["X_test"].astype(np.uint8)
        y_test_fijo = datos_fijos["y_test"].astype(np.int64)
        for fila in X_test_fijo:
            hashes_test.add(hashlib.sha256(fila.tobytes()).digest())
        print(f"[INFO] Set de prueba fijo detectado ({len(X_test_fijo):,} muestras) — excluido del entrenamiento.")

    # 2. Cargar toda la data posible y deduplicar
    X_total, y_total = cargar_todos_los_datasets()
    X_limpio, y_limpio = deduplicar_sin_fuga(X_total, y_total, hashes_test_fijo=hashes_test)

    # Histograma de distribución global
    conteo = pd.Series(y_limpio).value_counts().sort_index()
    print("\n--- Conteo de muestras únicas por dígito ---")
    print(conteo)
    plt.figure(figsize=(8, 4))
    conteo.plot(kind="bar", color="#1a73e8", edgecolor="black")
    plt.title(f"Distribución global ({len(y_limpio):,} dígitos únicos)")
    plt.xlabel("Dígito")
    plt.ylabel("Frecuencia")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_IMG, "histograma_distribucion.png"), dpi=150)
    plt.close()

    # 3. Separación Train / Validación interna (85% / 15%) estratificada
    X_train_u8, X_val_u8, y_train, y_val = train_test_split(
        X_limpio,
        y_limpio,
        test_size=0.15,
        stratify=y_limpio,
        random_state=SEMILLA,
    )
    print(f"\n--- Partición estratificada (semilla={SEMILLA}) ---")
    print(f"Entrenamiento base: {len(X_train_u8):,} muestras")
    print(f"Validación:         {len(X_val_u8):,} muestras")

    mostrar_num(
        X_val_u8[3],
        titulo=f"Muestra validación #3 (Real: {y_val[3]})",
        guardar_en=os.path.join(CARPETA_IMG, "muestra_prueba_3.png"),
    )

    # 4. Data Augmentation sobre el conjunto de entrenamiento
    X_aug_u8, y_aug = generar_data_augmentation(X_train_u8, y_train, copias=1, seed=SEMILLA)
    X_train_full_u8 = np.vstack([X_train_u8, X_aug_u8])
    y_train_full = np.concatenate([y_train, y_aug])
    print(f"Entrenamiento total con Data Augmentation: {len(X_train_full_u8):,} muestras")

    # Normalización a [0.0, 1.0] en float32
    X_train_norm = X_train_full_u8.astype(np.float32) / 255.0
    X_val_norm = X_val_u8.astype(np.float32) / 255.0

    # 5. Entrenamiento SVM Lineal por Épocas (50 épocas con SGDClassifier loss='hinge')
    print(f"\n--- Entrenando SVM Lineal por {EPOCAS} épocas (SGD Hinge) ---")
    modelo = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=0.0001,
        learning_rate="optimal",
        random_state=SEMILLA,
    )

    clases = np.arange(10, dtype=np.int64)
    rng = np.random.default_rng(SEMILLA)
    batch_size = 50000

    hist_train_acc, hist_val_acc = [], []
    hist_train_loss, hist_val_loss = [], []

    mejor_val_acc = -1.0
    mejor_epoca = 1
    mejor_coef = None
    mejor_intercept = None

    # Submuestra fija para medir Train Acc / Loss rápido en cada época
    idx_tr_eval = rng.choice(len(X_train_norm), size=min(40000, len(X_train_norm)), replace=False)

    t_train_inicio = time()
    for epoca in range(1, EPOCAS + 1):
        perm = rng.permutation(len(X_train_norm))
        for start in range(0, len(perm), batch_size):
            idx_b = perm[start:start + batch_size]
            modelo.partial_fit(X_train_norm[idx_b], y_train_full[idx_b], classes=clases)

        acc_tr = accuracy_score(y_train_full[idx_tr_eval], modelo.predict(X_train_norm[idx_tr_eval])) * 100.0
        acc_val = accuracy_score(y_val, modelo.predict(X_val_norm)) * 100.0
        loss_tr = hinge_loss(y_train_full[idx_tr_eval], modelo.decision_function(X_train_norm[idx_tr_eval]), labels=clases)
        loss_val = hinge_loss(y_val, modelo.decision_function(X_val_norm), labels=clases)

        hist_train_acc.append(acc_tr)
        hist_val_acc.append(acc_val)
        hist_train_loss.append(loss_tr)
        hist_val_loss.append(loss_val)

        if acc_val > mejor_val_acc:
            mejor_val_acc = acc_val
            mejor_epoca = epoca
            mejor_coef = modelo.coef_.copy()
            mejor_intercept = modelo.intercept_.copy()

        if epoca == 1 or epoca % 5 == 0 or epoca == EPOCAS:
            print(
                f"  Época {epoca:2d}/{EPOCAS} | Train Acc: {acc_tr:.2f}% | Val Acc: {acc_val:.2f}% | "
                f"Train Loss: {loss_tr:.4f} | Val Loss: {loss_val:.4f}"
            )

    tiempo_train = time() - t_train_inicio
    # Restaurar los pesos de la mejor época
    modelo.coef_ = mejor_coef
    modelo.intercept_ = mejor_intercept
    print(f"\n[OK] Entrenamiento completado en {tiempo_train:.2f}s. Mejor época: #{mejor_epoca} ({mejor_val_acc:.2f}%)")

    # Gráfico de curvas por época
    epocas_x = np.arange(1, EPOCAS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epocas_x, hist_train_acc, color="#1a73e8", linewidth=2, label="Train Accuracy")
    ax1.plot(epocas_x, hist_val_acc, color="#1e8e3e", linewidth=2, label="Validación Accuracy")
    ax1.axvline(mejor_epoca, color="#e37400", linestyle="--", label=f"Mejor (Época {mejor_epoca})")
    ax1.set_title("Exactitud por Época (Train vs. Validación)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Exactitud (%)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    ax2.plot(epocas_x, hist_train_loss, color="#1a73e8", linewidth=2, label="Train Loss")
    ax2.plot(epocas_x, hist_val_loss, color="#d93025", linewidth=2, label="Validación Loss")
    ax2.axvline(mejor_epoca, color="#e37400", linestyle="--", label=f"Mejor (Época {mejor_epoca})")
    ax2.set_title("Hinge Loss por Época (Train vs. Validación)")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Pérdida")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.suptitle(f"SVM Lineal Mejorado — {EPOCAS} Épocas + Data Augmentation", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_IMG, "curva_epocas_svm.png"), dpi=150)
    plt.close()

    # 6. Evaluación sobre datos_test.npz (y validación)
    if X_test_fijo is not None:
        X_eval_norm = X_test_fijo.astype(np.float32) / 255.0
        y_eval = y_test_fijo
    else:
        X_eval_norm = X_val_norm
        y_eval = y_val

    t_pred = time()
    y_pred = modelo.predict(X_eval_norm)
    tiempo_pred = time() - t_pred
    precision = accuracy_score(y_eval, y_pred)
    print(f"\n>>> Exactitud en set de prueba ({len(y_eval):,} muestras): {precision * 100:.2f}%")
    print(classification_report(y_eval, y_pred, digits=4))

    # Prueba individual #1100
    idx_demo = min(1100, len(X_eval_norm) - 1)
    real_demo = int(y_eval[idx_demo])
    pred_demo = int(modelo.predict([X_eval_norm[idx_demo]])[0])
    mostrar_num(
        (X_eval_norm[idx_demo] * 255).astype(np.uint8),
        titulo=f"Índice {idx_demo} | Real: {real_demo} | Predicción: {pred_demo}",
        guardar_en=os.path.join(CARPETA_IMG, "muestra_individual_1100.png"),
    )

    # Matriz de confusión
    conf = confusion_matrix(y_eval, y_pred)
    plot_cm(conf, list(range(10)), guardar_en=os.path.join(CARPETA_IMG, "matriz_confusion.png"))

    # 7. Guardar nuevo modelo, métricas e info.json
    ruta_modelo = os.path.join(CARPETA_SALIDA_SVM, "modelo_svm.joblib")
    ruta_metricas = os.path.join(CARPETA_SALIDA_SVM, "metricas_svm.json")
    ruta_info = os.path.join(CARPETA_SALIDA_SVM, "info.json")

    joblib.dump(modelo, ruta_modelo)

    indices_error = np.where(y_eval != y_pred)[0].tolist()
    metricas = {
        "modelo": f"SVM Lineal Mejorado (SGD Hinge, {EPOCAS} épocas + Data Augmentation)",
        "semilla": SEMILLA,
        "epocas": EPOCAS,
        "mejor_epoca": mejor_epoca,
        "normalizado": True,
        "total_muestras_unicas": int(len(X_limpio)),
        "muestras_entrenamiento_con_augmentation": int(len(X_train_norm)),
        "muestras_validacion": int(len(X_val_norm)),
        "muestras_prueba": int(len(y_eval)),
        "accuracy_validacion": float(mejor_val_acc / 100.0),
        "accuracy": float(precision),
        "tiempo_entrenamiento_seg": round(tiempo_train, 2),
        "tiempo_prediccion_seg": round(tiempo_pred, 4),
        "aciertos": int(len(y_eval) - len(indices_error)),
        "errores": int(len(indices_error)),
        "indices_error": indices_error,
    }
    with open(ruta_metricas, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    info = {
        "id": "svm",
        "nombre": "SVM Lineal Mejorado",
        "familia": f"SVM Lineal SGD ({EPOCAS} épocas + Data Augmentation)",
        "accuracy_pct": round(precision * 100.0, 2),
        "archivo_modelo": "modelo_svm.joblib",
        "archivo_metricas": "metricas_svm.json",
        "normalizado": True,
    }
    with open(ruta_info, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"\n[LISTO] Pipeline completo en {time() - inicio_global:.1f}s:")
    print(f" - Modelo  : {ruta_modelo}")
    print(f" - Métricas: {ruta_metricas}")
    print(f" - Info    : {ruta_info}")


if __name__ == "__main__":
    main()
