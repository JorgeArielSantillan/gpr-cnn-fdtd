"""
entrenar_cnn.py — CNN multitarea sobre B-scans de GPR (PyTorch)

Corré SOLO este archivo: genera los bloques del dataset que falten
(llama a generar_dataset.py), después entrena, evalúa y guarda figuras.

La red recibe un B-scan (200 × 32) y predice a la vez:
  • Clasificación: sin objeto / metal / PVC / cavidad de aire
  • Regresión (solo si hay objeto): posición x, profundidad, radio
    y la permitividad del suelo (se deduce de la apertura de la hipérbola)

Salidas en la carpeta resultados/:
  modelo_gpr.pt, normalizacion.json, curvas.png, matriz_confusion.png,
  regresion.png, ejemplos.png
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import fdtd_gpr as F
import generar_dataset as G

SALIDA = "resultados"
EPOCAS = 60
LOTE = 64
LR = 1e-3
LAMBDA_REG = 3.0          # peso de la pérdida de regresión
SEMILLA = 0

# Rangos para normalizar las etiquetas de regresión a [0, 1]
RANGOS = {
    "x [m]": (F.X_MIN, F.X_MAX),
    "profundidad [m]": (0.10, 0.50),
    "radio [m]": (0.02, 0.08),
    "εr suelo": (4.0, 12.0),
}
NOMBRES_REG = list(RANGOS)
COLS_REG = [1, 2, 3, 4]   # columnas de Y: x_obj, prof_obj, radio_obj, eps_suelo


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def normalizar_entrada(X, escala):
    """Escala global + compresión logarítmica con signo.
    No se normaliza cada B-scan por separado: la amplitud y la polaridad
    son justamente lo que distingue metal, PVC y aire."""
    z = X / escala
    return (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32)


def preparar_datos():
    G.generar()          # genera solo los bloques que falten (los existentes se saltean)
    X, Y = G.cargar()
    rng = np.random.default_rng(SEMILLA)
    idx = rng.permutation(len(X))
    n_tr, n_va = int(0.70 * len(X)), int(0.15 * len(X))
    i_tr, i_va, i_te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]

    escala = float(np.std(X[i_tr]))
    Xn = normalizar_entrada(X, escala)[:, None]          # (N, 1, 200, 32)

    clase = Y[:, 0].astype(np.int64)
    reg = np.zeros((len(Y), 4), np.float32)
    for k, (nombre, c) in enumerate(zip(NOMBRES_REG, COLS_REG)):
        lo, hi = RANGOS[nombre]
        reg[:, k] = (Y[:, c] - lo) / (hi - lo)

    def tensores(i):
        return (torch.from_numpy(Xn[i]), torch.from_numpy(clase[i]),
                torch.from_numpy(reg[i]))

    return tensores(i_tr), tensores(i_va), tensores(i_te), escala, Y[i_te], X[i_te]


# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------
def bloque(c_in, c_out, pool):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(pool),
    )


class CNNGPR(nn.Module):
    def __init__(self, n_clases=4, n_reg=4):
        super().__init__()
        self.features = nn.Sequential(
            bloque(1, 16, (2, 2)),     # 200×32 → 100×16
            bloque(16, 32, (2, 2)),    # → 50×8
            bloque(32, 64, (2, 2)),    # → 25×4
            bloque(64, 96, (2, 1)),    # → 12×4
        )
        # Se aplana (sin pooling global) para no perder la posición del objeto
        self.tronco = nn.Sequential(
            nn.Flatten(), nn.Linear(96 * 12 * 4, 256), nn.ReLU(), nn.Dropout(0.3))
        self.cabeza_clase = nn.Linear(256, n_clases)
        self.cabeza_reg = nn.Sequential(nn.Linear(256, 64), nn.ReLU(),
                                        nn.Linear(64, n_reg), nn.Sigmoid())

    def forward(self, x):
        h = self.tronco(self.features(x))
        return self.cabeza_clase(h), self.cabeza_reg(h)


def perdida(logits, reg_pred, clase, reg_real):
    l_cls = Fn.cross_entropy(logits, clase)
    mask = (clase > 0).float()[:, None]                    # regresión solo con objeto
    l_reg = (Fn.smooth_l1_loss(reg_pred, reg_real, reduction="none", beta=0.05)
             * mask).sum() / (mask.sum() * reg_real.shape[1] + 1e-8)
    return l_cls + LAMBDA_REG * l_reg, l_cls.item(), l_reg.item()


# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
def iterar(datos, lote, mezclar):
    X, c, r = datos
    idx = torch.randperm(len(X)) if mezclar else torch.arange(len(X))
    for k in range(0, len(X), lote):
        i = idx[k:k + lote]
        yield X[i], c[i], r[i]


def aumentar(x):
    """Ruido gaussiano (simula el ruido del receptor real)."""
    return x + 0.05 * torch.randn_like(x)


@torch.no_grad()
def evaluar(modelo, datos, disp):
    modelo.eval()
    tot, aciertos, n = 0.0, 0, 0
    logits_all, reg_all = [], []
    for xb, cb, rb in iterar(datos, 256, False):
        xb, cb, rb = xb.to(disp), cb.to(disp), rb.to(disp)
        lg, rp = modelo(xb)
        l, _, _ = perdida(lg, rp, cb, rb)
        tot += l.item() * len(xb); n += len(xb)
        aciertos += (lg.argmax(1) == cb).sum().item()
        logits_all.append(lg.cpu()); reg_all.append(rp.cpu())
    return tot / n, aciertos / n, torch.cat(logits_all), torch.cat(reg_all)


def entrenar():
    torch.manual_seed(SEMILLA)
    os.makedirs(SALIDA, exist_ok=True)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te, escala, Y_te, X_te_crudo = preparar_datos()
    print(f"Train {len(tr[0])} | Val {len(va[0])} | Test {len(te[0])} | dispositivo: {disp}")

    modelo = CNNGPR().to(disp)
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCAS)

    hist = {"train": [], "val": [], "acc_val": []}
    mejor = float("inf")
    ruta_modelo = os.path.join(SALIDA, "modelo_gpr.pt")

    for ep in range(1, EPOCAS + 1):
        modelo.train()
        tot, n = 0.0, 0
        for xb, cb, rb in iterar(tr, LOTE, True):
            xb, cb, rb = xb.to(disp), cb.to(disp), rb.to(disp)
            # Aumento: espejo horizontal (x → 1 - x en la etiqueta de posición)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
                rb = rb.clone(); rb[:, 0] = 1.0 - rb[:, 0]
            xb = aumentar(xb)
            lg, rp = modelo(xb)
            l, _, _ = perdida(lg, rp, cb, rb)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(xb); n += len(xb)
        sched.step()
        l_va, acc_va, _, _ = evaluar(modelo, va, disp)
        hist["train"].append(tot / n); hist["val"].append(l_va); hist["acc_val"].append(acc_va)
        if l_va < mejor:
            mejor = l_va
            torch.save(modelo.state_dict(), ruta_modelo)
        print(f"época {ep:3d} | pérdida train {tot / n:.4f} | val {l_va:.4f} | acc val {acc_va:.3f}")

    with open(os.path.join(SALIDA, "normalizacion.json"), "w", encoding="utf-8") as f:
        json.dump({"escala": escala, "rangos": RANGOS, "clases": F.CLASES}, f,
                  ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ Test
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=disp))
    _, acc_te, logits, reg = evaluar(modelo, te, disp)
    pred_c = logits.argmax(1).numpy()
    real_c = te[1].numpy()
    print(f"\nExactitud en test: {acc_te:.3f}")

    graficar_curvas(hist)
    graficar_confusion(real_c, pred_c)
    graficar_regresion(reg.numpy(), te[2].numpy(), real_c, pred_c)
    graficar_ejemplos(X_te_crudo, Y_te, pred_c, reg.numpy())
    print(f"Figuras y modelo guardados en '{SALIDA}/'")
    plt.show()


# ----------------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------------
def desnormalizar(r, k):
    lo, hi = RANGOS[NOMBRES_REG[k]]
    return r * (hi - lo) + lo


def graficar_curvas(hist):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train"], label="train"); ax[0].plot(hist["val"], label="validación")
    ax[0].set_yscale("log"); ax[0].set_xlabel("época"); ax[0].set_title("Pérdida"); ax[0].legend()
    ax[1].plot(hist["acc_val"]); ax[1].set_xlabel("época"); ax[1].set_title("Exactitud (validación)")
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "curvas.png"), dpi=120)


def graficar_confusion(real, pred):
    n = len(F.CLASES)
    M = np.zeros((n, n), int)
    for r, p in zip(real, pred):
        M[r, p] += 1
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(M, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, M[i, j], ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks(range(n), F.CLASES, rotation=30, ha="right")
    ax.set_yticks(range(n), F.CLASES)
    ax.set_xlabel("predicho"); ax.set_ylabel("real")
    ax.set_title(f"Matriz de confusión (test) — exactitud {np.mean(real == pred):.1%}")
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "matriz_confusion.png"), dpi=120)


def graficar_regresion(pred, real, clase_real, clase_pred):
    m = clase_real > 0
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for k in range(4):
        r = desnormalizar(real[m, k], k)
        p = desnormalizar(pred[m, k], k)
        mae = np.mean(np.abs(r - p))
        unidad = "cm" if "[m]" in NOMBRES_REG[k] else ""
        mae_txt = f"{mae * 100:.1f} cm" if unidad else f"{mae:.2f}"
        ax[k].scatter(r, p, s=8, alpha=0.6, c=clase_real[m], cmap="viridis")
        lo, hi = RANGOS[NOMBRES_REG[k]]
        ax[k].plot([lo, hi], [lo, hi], "k--", lw=1)
        ax[k].set_title(f"{NOMBRES_REG[k]}  |  MAE = {mae_txt}")
        ax[k].set_xlabel("real"); ax[k].set_ylabel("predicho")
        print(f"MAE {NOMBRES_REG[k]}: {mae_txt}")
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "regresion.png"), dpi=120)


def graficar_ejemplos(X, Y, pred_c, reg, n=8):
    rng = np.random.default_rng(1)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    fig, ax = plt.subplots(2, 4, figsize=(15, 8))
    t_ns = F.N_MUESTRAS * F.DECIM * F.DT * 1e9
    for a, i in zip(ax.ravel(), idx):
        lim = np.abs(X[i]).max() + 1e-12
        a.imshow(X[i], cmap="gray", vmin=-lim, vmax=lim, aspect="auto",
                 extent=[F.X_TRAZAS[0], F.X_TRAZAS[-1], t_ns, 0])
        real = F.CLASES[int(Y[i, 0])]
        txt = f"real: {real}\npred: {F.CLASES[pred_c[i]]}"
        if Y[i, 0] > 0:
            txt += (f"\nprof real {Y[i, 2] * 100:.0f} cm / pred "
                    f"{desnormalizar(reg[i, 1], 1) * 100:.0f} cm")
        a.set_title(txt, fontsize=9,
                    color="green" if pred_c[i] == int(Y[i, 0]) else "red")
        a.set_xlabel("x [cm]"); a.set_ylabel("t [ns]")
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "ejemplos.png"), dpi=120)


if __name__ == "__main__":
    entrenar()
