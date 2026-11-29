"""
fdtd_gpr.py — Simulador FDTD 2D (modo TM) de un radar de penetración terrestre (GPR)

Basado en los programas del capítulo 3 de Sullivan (fd2d_3_2 / fd2d_3_4):
  - Formulación con Dz, Ez, Hx, Hy normalizados (Ez ~ sqrt(eps0/mu0)·E)
  - PML de Sullivan (gi2, gi3, fi1, ... ) en los cuatro bordes
  - Medios con pérdidas: gaz = 1/(epsr + sigma·dt/eps0), gbz = sigma·dt/eps0, iz

Cambios respecto del libro:
  - Todo vectorizado con NumPy (sin bucles i, j) → ~100 veces más rápido
  - Dimensión de "batch": se simulan TODAS las posiciones de la antena a la vez
    (cada posición es una simulación independiente; juntas forman el B-scan)
  - Geometría GPR: aire arriba, suelo con pérdidas abajo, objeto enterrado
    (metal, PVC o cavidad de aire) y piedras aleatorias como "clutter"

Ejecutado solo (python fdtd_gpr.py) simula un caso de ejemplo y grafica
la geometría y el B-scan.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Constantes de la grilla (iguales que en el libro: ddx = 1 cm, dt = ddx/6e8)
# ----------------------------------------------------------------------------
EPSZ = 8.854e-12
DDX = 0.01                 # tamaño de celda [m]
DT = DDX / 6e8             # paso de tiempo [s] (Courant 0.5 en 2D)
NPML = 8                   # celdas de PML

NX = 136                   # celdas en x (horizontal)  → 1.36 m
NY = 92                    # celdas en y (profundidad, crece hacia abajo)
J_SUELO = NPML + 10        # fila donde empieza el suelo (10 cm de aire)
J_ANTENA = J_SUELO - 2     # antena 2 cm sobre el suelo

N_TRAZAS = 32              # posiciones de la antena en el B-scan
X_TRAZAS = np.linspace(NPML + 16, NX - NPML - 17, N_TRAZAS).astype(int)
OFFSET_RX = 2              # el receptor está 2 celdas a la derecha del emisor

NSTEPS = 800               # pasos de tiempo (≈ 13.3 ns)
DECIM = 4                  # se guarda 1 de cada 4 pasos → 200 muestras
N_MUESTRAS = NSTEPS // DECIM

# Pulso: derivada de gaussiana (sin componente de continua), ~1 GHz
T0 = 40
SPREAD = 10

CLASES = ["sin objeto", "metal", "PVC", "cavidad de aire"]


# ----------------------------------------------------------------------------
# PML (exactamente el esquema de la sección 3.2 / fd2d_3_2.py)
# ----------------------------------------------------------------------------
def _parametros_pml(n):
    g2 = np.ones(n); g3 = np.ones(n)
    f1 = np.zeros(n); f2 = np.ones(n); f3 = np.ones(n)
    for k in range(NPML):
        xnum = NPML - k
        xn = 0.33 * (xnum / NPML) ** 3
        g2[k] = g2[n - 1 - k] = 1 / (1 + xn)
        g3[k] = g3[n - 1 - k] = (1 - xn) / (1 + xn)
        xn = 0.33 * ((xnum - 0.5) / NPML) ** 3
        f1[k] = f1[n - 2 - k] = xn
        f2[k] = f2[n - 2 - k] = 1 / (1 + xn)
        f3[k] = f3[n - 2 - k] = (1 - xn) / (1 + xn)
    return g2, g3, f1, f2, f3


_gi2, _gi3, _fi1, _fi2, _fi3 = _parametros_pml(NX)
_gj2, _gj3, _fj1, _fj2, _fj3 = _parametros_pml(NY)

# Coeficientes listos para broadcasting con forma (batch, NX, NY)
_C_D3 = (_gi3[:, None] * _gj3[None, :]).astype(np.float32)
_C_D2 = (0.5 * _gi2[:, None] * _gj2[None, :]).astype(np.float32)
_FJ3 = _fj3[None, :].astype(np.float32); _FJ2 = _fj2[None, :].astype(np.float32)
_FI1 = _fi1[:, None].astype(np.float32)
_FI3 = _fi3[:, None].astype(np.float32); _FI2 = _fi2[:, None].astype(np.float32)
_FJ1 = _fj1[None, :].astype(np.float32)


# ----------------------------------------------------------------------------
# Geometría
# ----------------------------------------------------------------------------
def construir_medio(params):
    """Devuelve (epsr, sigma, metal) como mapas (NX, NY).

    params: dict con
        eps_suelo, sigma_suelo         propiedades del suelo
        clase                          0..3 (ver CLASES)
        x_obj, prof_obj, radio_obj     posición/tamaño del objeto [m]
                                       (prof medida desde la superficie al centro)
        piedras                        lista de (x, prof, radio, epsr) [m]
    """
    epsr = np.ones((NX, NY))
    sigma = np.zeros((NX, NY))
    metal = np.zeros((NX, NY), dtype=bool)

    epsr[:, J_SUELO:] = params["eps_suelo"]
    sigma[:, J_SUELO:] = params["sigma_suelo"]

    ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    x = ii * DDX
    prof = (jj - J_SUELO) * DDX

    for (xp, pp, rp, ep) in params.get("piedras", []):
        m = (x - xp) ** 2 + (prof - pp) ** 2 <= rp ** 2
        epsr[m] = ep
        sigma[m] = 0.0

    c = params["clase"]
    if c != 0:
        m = (x - params["x_obj"]) ** 2 + (prof - params["prof_obj"]) ** 2 \
            <= params["radio_obj"] ** 2
        if c == 1:                       # metal: conductor perfecto (Ez = 0)
            metal |= m
        elif c == 2:                     # caño de PVC (relleno de agua no; macizo)
            epsr[m] = 3.0
            sigma[m] = 0.0
        elif c == 3:                     # cavidad de aire
            epsr[m] = 1.0
            sigma[m] = 0.0
    return epsr, sigma, metal


# ----------------------------------------------------------------------------
# Simulación de un B-scan completo
# ----------------------------------------------------------------------------
def simular_bscan(params, guardar_campo=None):
    """Simula las N_TRAZAS posiciones de antena en paralelo.

    Devuelve un array (N_MUESTRAS, N_TRAZAS) con el Ez recibido.
    Si guardar_campo es un entero k, también devuelve el campo Ez completo
    de la traza k en algunos instantes (para graficar).
    """
    epsr, sigma, metal = construir_medio(params)
    gaz = 1.0 / (epsr + sigma * DT / EPSZ)
    gbz = sigma * DT / EPSZ
    gaz[metal] = 0.0
    gaz = gaz[None].astype(np.float32)
    gbz = gbz[None].astype(np.float32)

    B = N_TRAZAS
    f32 = np.float32
    dz = np.zeros((B, NX, NY), f32); ez = np.zeros_like(dz); iz = np.zeros_like(dz)
    hx = np.zeros_like(dz); hy = np.zeros_like(dz)
    ihx = np.zeros_like(dz); ihy = np.zeros_like(dz)

    b_idx = np.arange(B)
    xs = X_TRAZAS
    xr = X_TRAZAS + OFFSET_RX

    recibido = np.zeros((N_MUESTRAS, B), f32)
    fotos = []

    for n in range(1, NSTEPS + 1):
        # --- Dz (con PML) ---
        curl_h = (hy[:, 1:, 1:] - hy[:, :-1, 1:] - hx[:, 1:, 1:] + hx[:, 1:, :-1])
        dz[:, 1:, 1:] = _C_D3[1:, 1:] * dz[:, 1:, 1:] + _C_D2[1:, 1:] * curl_h

        # --- Fuente blanda: derivada de gaussiana en cada antena ---
        a = (T0 - n) / SPREAD
        pulso = a * np.exp(-0.5 * a * a)
        dz[b_idx, xs, J_ANTENA] += pulso

        # --- Ez a partir de Dz (medio con pérdidas, como fd2d_3_4) ---
        ez[:] = gaz * (dz - iz)
        iz += gbz * ez

        # --- Hx ---
        curl_e = ez[:, :, :-1] - ez[:, :, 1:]
        ihx[:, :, :-1] += curl_e
        hx[:, :, :-1] = _FJ3[:, :-1] * hx[:, :, :-1] + _FJ2[:, :-1] * (
            0.5 * curl_e + _FI1 * ihx[:, :, :-1])

        # --- Hy ---
        curl_e = ez[:, :-1, :] - ez[:, 1:, :]
        ihy[:, :-1, :] += curl_e
        hy[:, :-1, :] = _FI3[:-1, :] * hy[:, :-1, :] - _FI2[:-1, :] * (
            0.5 * curl_e + _FJ1 * ihy[:, :-1, :])

        if n % DECIM == 0:
            recibido[n // DECIM - 1] = ez[b_idx, xr, J_ANTENA]
        if guardar_campo is not None and n in (150, 300, 450, 600):
            fotos.append((n, ez[guardar_campo].copy()))

    if guardar_campo is not None:
        return recibido, fotos
    return recibido


# ----------------------------------------------------------------------------
# Procesamiento típico de GPR
# ----------------------------------------------------------------------------
def procesar_bscan(raw):
    """Remoción de fondo (resta la traza media) + ganancia lineal en el tiempo.

    La resta de la traza media elimina la onda directa y la reflexión del
    suelo (iguales en todas las posiciones) y deja las hipérbolas.
    """
    b = raw - raw.mean(axis=1, keepdims=True)
    t = np.arange(1, b.shape[0] + 1, dtype=np.float32)[:, None]
    return (b * t / b.shape[0]).astype(np.float32)


# ----------------------------------------------------------------------------
# Muestreo aleatorio de escenarios
# ----------------------------------------------------------------------------
X_MIN = (NPML + 22) * DDX
X_MAX = (NX - NPML - 22) * DDX


def escenario_aleatorio(rng, clase=None):
    if clase is None:
        clase = int(rng.integers(0, 4))
    p = {
        "clase": clase,
        "eps_suelo": float(rng.uniform(4.0, 12.0)),
        "sigma_suelo": float(10 ** rng.uniform(-3.0, -1.7)),   # 1 a 20 mS/m
        "x_obj": float(rng.uniform(X_MIN, X_MAX)),
        "radio_obj": float(rng.uniform(0.02, 0.08)),
        "piedras": [],
    }
    p["prof_obj"] = float(rng.uniform(p["radio_obj"] + 0.08, 0.50))
    # Clutter: 0 a 4 piedras chicas
    for _ in range(int(rng.integers(0, 5))):
        p["piedras"].append((
            float(rng.uniform(NPML * DDX, (NX - NPML) * DDX)),
            float(rng.uniform(0.03, 0.60)),
            float(rng.uniform(0.01, 0.02)),
            float(rng.uniform(5.0, 9.0)),
        ))
    if clase == 0:
        p["x_obj"] = p["prof_obj"] = p["radio_obj"] = 0.0
    return p


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    import matplotlib.pyplot as plt

    params = {
        "clase": 1, "eps_suelo": 6.0, "sigma_suelo": 0.005,
        "x_obj": 0.68, "prof_obj": 0.30, "radio_obj": 0.05,
        "piedras": [(0.35, 0.15, 0.015, 7.0), (1.0, 0.45, 0.015, 6.0)],
    }
    t0 = time.time()
    raw, fotos = simular_bscan(params, guardar_campo=N_TRAZAS // 4)
    print(f"B-scan de {N_TRAZAS} trazas simulado en {time.time() - t0:.1f} s")
    bscan = procesar_bscan(raw)

    epsr, sigma, metal = construir_medio(params)
    ext_x = [0, NX * DDX * 100]
    tiempo_ns = N_MUESTRAS * DECIM * DT * 1e9

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    m = epsr.copy(); m[metal] = 0
    ax[0, 0].imshow(m.T, cmap="viridis", extent=ext_x + [NY, 0], aspect="auto")
    ax[0, 0].plot(X_TRAZAS, [J_ANTENA] * N_TRAZAS, "wv", ms=3)
    ax[0, 0].set_title("Geometría (εr, metal = 0)")
    ax[0, 0].set_xlabel("x [cm]"); ax[0, 0].set_ylabel("y [cm]")
    for k, (n, campo) in enumerate(fotos[:2]):
        ax[0, k + 1].imshow(campo.T, cmap="RdBu", vmin=-0.05, vmax=0.05,
                            extent=ext_x + [NY, 0], aspect="auto")
        ax[0, k + 1].axhline(J_SUELO, color="k", lw=0.5)
        ax[0, k + 1].set_title(f"Ez, paso {n}")
    lim = np.abs(raw).max() * 0.05
    ax[1, 0].imshow(raw, cmap="gray", vmin=-lim, vmax=lim, aspect="auto",
                    extent=[X_TRAZAS[0], X_TRAZAS[-1], tiempo_ns, 0])
    ax[1, 0].set_title("B-scan crudo"); ax[1, 0].set_ylabel("t [ns]")
    lim = np.abs(bscan).max()
    ax[1, 1].imshow(bscan, cmap="gray", vmin=-lim, vmax=lim, aspect="auto",
                    extent=[X_TRAZAS[0], X_TRAZAS[-1], tiempo_ns, 0])
    ax[1, 1].set_title("B-scan procesado (hipérbola)")
    ax[1, 1].set_xlabel("posición antena [cm]")
    k = N_TRAZAS // 2
    ax[1, 2].plot(np.linspace(0, tiempo_ns, N_MUESTRAS), bscan[:, k])
    ax[1, 2].set_title(f"Traza {k} procesada"); ax[1, 2].set_xlabel("t [ns]")
    plt.tight_layout()
    plt.savefig("demo_bscan.png", dpi=120)
    plt.show()
