"""
generar_dataset.py — Genera el dataset de B-scans con FDTD (en paralelo)

Cada muestra = un escenario aleatorio (suelo, objeto, piedras) → B-scan procesado
de forma (200 muestras de tiempo × 32 trazas) + sus etiquetas.

Se guarda en bloques (dataset/bloque_XXX.npz) para poder cortar y retomar:
si lo interrumpís, al volver a correrlo sigue desde el último bloque.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # un hilo por proceso
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import glob
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fdtd_gpr as F

CARPETA = "dataset"
N_TOTAL = 2000          # cantidad de B-scans (≈ 10 min por bloque de 100 con 6 procesos)
TAM_BLOQUE = 100
SEMILLA = 1234


def _simular_una(semilla):
    rng = np.random.default_rng(semilla)
    clase = semilla % 4                       # clases balanceadas
    p = F.escenario_aleatorio(rng, clase=clase)
    raw = F.simular_bscan(p)
    bscan = F.procesar_bscan(raw)
    etiquetas = np.array([p["clase"], p["x_obj"], p["prof_obj"], p["radio_obj"],
                          p["eps_suelo"], p["sigma_suelo"]], dtype=np.float32)
    return bscan, etiquetas


N_PROCESOS = 6          # procesos en paralelo (bajalo si la PC se pone lenta)


def generar(n_total=N_TOTAL, carpeta=CARPETA, n_procesos=None):
    os.makedirs(carpeta, exist_ok=True)
    n_bloques = int(np.ceil(n_total / TAM_BLOQUE))
    n_procesos = n_procesos or N_PROCESOS

    faltan = [b for b in range(n_bloques)
              if not os.path.exists(os.path.join(carpeta, f"bloque_{b:03d}.npz"))]
    if not faltan:
        print(f"Dataset completo ({n_total} B-scans), no hay nada que generar")
        return
    print(f"Generando {len(faltan)} bloques de {TAM_BLOQUE} B-scans con {n_procesos} procesos")
    t_inicio = time.time()
    with ProcessPoolExecutor(max_workers=n_procesos) as ex:
        for b in range(n_bloques):
            ruta = os.path.join(carpeta, f"bloque_{b:03d}.npz")
            if os.path.exists(ruta):
                continue
            ini = b * TAM_BLOQUE
            fin = min(n_total, ini + TAM_BLOQUE)
            semillas = [SEMILLA * 100000 + k for k in range(ini, fin)]
            res = list(ex.map(_simular_una, semillas))
            X = np.stack([r[0] for r in res])
            Y = np.stack([r[1] for r in res])
            np.savez_compressed(ruta, X=X, Y=Y)
            dt = time.time() - t_inicio
            print(f"  bloque {b + 1}/{n_bloques} listo ({fin} muestras, {dt / 60:.1f} min)")


def cargar(carpeta=CARPETA):
    rutas = sorted(glob.glob(os.path.join(carpeta, "bloque_*.npz")))
    if not rutas:
        raise FileNotFoundError("No hay dataset: corré generar_dataset.py")
    Xs, Ys = [], []
    for r in rutas:
        d = np.load(r)
        Xs.append(d["X"]); Ys.append(d["Y"])
    return np.concatenate(Xs), np.concatenate(Ys)


if __name__ == "__main__":
    generar()
    X, Y = cargar()
    print("Dataset:", X.shape, Y.shape)
