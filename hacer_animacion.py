"""hacer_animacion.py — Genera la animación del proyecto (GIF/MP4 de los frames).
Uso: python hacer_animacion.py es   |   python hacer_animacion.py en
Deja los cuadros en frames/; para armar el GIF:
  ffmpeg -framerate 12 -i frames/f%04d.png -loop 0 animacion.gif
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import fdtd_gpr as F
IDIOMA = sys.argv[1] if len(sys.argv) > 1 else "es"
TEXTOS = {
 "es": dict(sub="GPR + CNN · simulación FDTD", prof="profundidad [cm]", pos="posición de la antena [cm]",
   tiempo="tiempo [ns]", a1="1 · El pulso entra al suelo y rebota", cano="caño metálico Ø10 cm",
   arma="B-scan: se arma moviendo la antena →", a2="2 · La antena recorre el terreno", traza="traza",
   a3="3 · La CNN lee la hipérbola", res="resultado", metal="metal · 30 cm",
   lineas=[("96,3 %", "exactitud (4 clases)"), ("1,6 cm", "error profundidad"),
           ("2,0 cm", "error posición"), ("±0,44", "error εr suelo")]),
 "en": dict(sub="GPR + CNN · FDTD simulation", prof="depth [cm]", pos="antenna position [cm]",
   tiempo="time [ns]", a1="1 · The pulse enters the soil and bounces", cano="metal pipe Ø10 cm",
   arma="B-scan: built by moving the antenna →", a2="2 · The antenna scans the ground", traza="trace",
   a3="3 · The CNN reads the hyperbola", res="result", metal="metal · 30 cm",
   lineas=[("96.3 %", "accuracy"), ("1.6 cm", "depth error"),
           ("2.0 cm", "position error"), ("±0.44", "soil εr error")]),
}
L = TEXTOS[IDIOMA]

P = {"clase": 1, "eps_suelo": 6.0, "sigma_suelo": 0.005, "x_obj": 0.68, "prof_obj": 0.30,
     "radio_obj": 0.05, "piedras": [(0.35, 0.15, 0.015, 7.0), (1.0, 0.45, 0.015, 6.0)]}

# --- simulación con fotos del campo cada 6 pasos (antena central)
epsr, sigma, metal = F.construir_medio(P)
gaz = 1.0/(epsr + sigma*F.DT/F.EPSZ); gbz = sigma*F.DT/F.EPSZ; gaz[metal] = 0
gaz = gaz[None].astype(np.float32); gbz = gbz[None].astype(np.float32)
B = F.N_TRAZAS; f32 = np.float32
dz = np.zeros((B, F.NX, F.NY), f32); ez = np.zeros_like(dz); iz = np.zeros_like(dz)
hx = np.zeros_like(dz); hy = np.zeros_like(dz); ihx = np.zeros_like(dz); ihy = np.zeros_like(dz)
bi = np.arange(B); xs = F.X_TRAZAS; xr = xs + F.OFFSET_RX
rec = np.zeros((F.N_MUESTRAS, B), f32); K = B//2; fotos = []
for n in range(1, F.NSTEPS+1):
    ch = hy[:,1:,1:]-hy[:,:-1,1:]-hx[:,1:,1:]+hx[:,1:,:-1]
    dz[:,1:,1:] = F._C_D3[1:,1:]*dz[:,1:,1:] + F._C_D2[1:,1:]*ch
    a = (F.T0-n)/F.SPREAD; dz[bi, xs, F.J_ANTENA] += a*np.exp(-0.5*a*a)
    ez[:] = gaz*(dz-iz); iz += gbz*ez
    ce = ez[:,:,:-1]-ez[:,:,1:]; ihx[:,:,:-1] += ce
    hx[:,:,:-1] = F._FJ3[:,:-1]*hx[:,:,:-1] + F._FJ2[:,:-1]*(0.5*ce + F._FI1*ihx[:,:,:-1])
    ce = ez[:,:-1,:]-ez[:,1:,:]; ihy[:,:-1,:] += ce
    hy[:,:-1,:] = F._FI3[:-1,:]*hy[:,:-1,:] - F._FI2[:-1,:]*(0.5*ce + F._FJ1*ihy[:,:-1,:])
    if n % F.DECIM == 0: rec[n//F.DECIM-1] = ez[bi, xr, F.J_ANTENA]
    if n % 8 == 0 and n <= 560: fotos.append((n, ez[K].copy()))
bscan = F.procesar_bscan(rec)

# --- estilo
BG, PAN, TX, MU, AC, AC2 = "#0e1116", "#161b22", "#e6edf3", "#9aa7b4", "#f0a83a", "#4fb3d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TX, "axes.labelcolor": MU,
                     "xtick.color": MU, "ytick.color": MU, "axes.edgecolor": "#273040"})
ext = [0, F.NX, F.NY, 0]
tns = F.N_MUESTRAS*F.DECIM*F.DT*1e9
lim_b = np.abs(bscan).max()*0.9
os.makedirs("frames", exist_ok=True)
fondo = np.ones_like(epsr); fondo[:, F.J_SUELO:] = P["eps_suelo"]   # suelo uniforme (los objetos se dibujan aparte)
XO, YO, RO = P["x_obj"]*100, F.J_SUELO + P["prof_obj"]*100, P["radio_obj"]*100

def base(titulo, paso_txt):
    fig = plt.figure(figsize=(8, 8), dpi=100, facecolor=BG)
    fig.text(0.06, 0.955, L["sub"], color=AC, fontsize=13, weight="bold", family="monospace")
    fig.text(0.06, 0.915, titulo, fontsize=19, weight="bold")
    fig.text(0.94, 0.955, paso_txt, color=AC2, fontsize=12, ha="right", family="monospace")
    a1 = fig.add_axes([0.08, 0.50, 0.86, 0.38]); a2 = fig.add_axes([0.08, 0.08, 0.86, 0.36])
    for a in (a1, a2): a.set_facecolor(PAN)
    a1.imshow(fondo.T, cmap="copper", extent=ext, aspect="auto", alpha=0.55, vmin=0, vmax=9)
    for (xp, pp, rp, ep) in P["piedras"]:                       # piedras
        a1.add_patch(Circle((xp*100, F.J_SUELO + pp*100), rp*100 + 0.6, fc="#a08f7a", ec="#5c4a38", lw=0.8, zorder=3))
    a1.add_patch(Circle((XO, YO), RO, fc="#7d8790", ec="#e6edf3", lw=1.6, zorder=4))     # caño metálico
    a1.add_patch(Circle((XO, YO), RO*0.62, fc="#2b3138", ec="#4a535c", lw=1, zorder=4))  # interior hueco
    a1.add_patch(Circle((XO - RO*0.55, YO - RO*0.55), RO*0.18, fc="#dfe5ea", ec="none", alpha=0.8, zorder=4))
    a1.axhline(F.J_SUELO, color="#c9a27a", lw=1)
    a1.set_xlim(0, F.NX); a1.set_ylim(F.NY, 0)
    a1.set_xlabel("x [cm]"); a1.set_ylabel(L["prof"])
    a2.set_xlabel(L["pos"]); a2.set_ylabel(L["tiempo"])
    return fig, a1, a2

k = 0
def guardar(fig, rep=1):
    global k
    for _ in range(rep):
        fig.savefig(f"frames/f{k:04d}.png", facecolor=BG); k += 1
    plt.close(fig)

# Acto 1: la onda
for n, campo in fotos:
    fig, a1, a2 = base(L["a1"], f"t = {n*F.DT*1e9:4.1f} ns")
    v = 0.06
    rgba = plt.get_cmap("RdBu_r")(np.clip(campo.T / v, -1, 1) * 0.5 + 0.5)
    rgba[..., 3] = np.clip(np.abs(campo.T) / (0.35 * v), 0, 1) ** 0.7
    a1.imshow(rgba, extent=ext, aspect="auto", interpolation="bilinear")
    a1.plot(xs[K], F.J_ANTENA, "v", color=AC, ms=12)
    a1.text(XO + RO + 2, YO + 1, L["cano"], color=TX, fontsize=10, zorder=6)
    a2.set_xlim(xs[0], xs[-1]); a2.set_ylim(tns, 0)
    a2.text(0.5, 0.5, L["arma"], transform=a2.transAxes,
            ha="center", color=MU, fontsize=13)
    guardar(fig)

# Acto 2: el B-scan
for j in range(B):
    fig, a1, a2 = base(L["a2"], f"{L['traza']} {j+1}/{B}")
    a1.plot(xs[:j+1], [F.J_ANTENA]*(j+1), "v", color=AC, ms=6, alpha=0.35)
    a1.plot(xs[j], F.J_ANTENA, "v", color=AC, ms=12)
    a1.plot([xs[j], XO], [F.J_ANTENA, YO], "--", color=AC, lw=1, zorder=5)
    img = np.full_like(bscan, np.nan); img[:, :j+1] = bscan[:, :j+1]
    a2.imshow(img, cmap="gray", vmin=-lim_b, vmax=lim_b, aspect="auto",
              extent=[xs[0], xs[-1], tns, 0])
    a2.set_xlim(xs[0], xs[-1])
    guardar(fig, 2 if j in (0, B-1) else 1)

# Acto 3: la red
fig, a1, a2 = base(L["a3"], L["res"])
a2.imshow(bscan, cmap="gray", vmin=-lim_b, vmax=lim_b, aspect="auto", extent=[xs[0], xs[-1], tns, 0])
a1.add_patch(Circle((XO, YO), RO + 2.5, fill=False, ec=AC, lw=3, zorder=6))
a1.text(XO, YO - RO - 5, L["metal"], color=AC, fontsize=11, weight="bold", ha="center", zorder=6)
caja = FancyBboxPatch((0.665, 0.10), 0.315, 0.52, boxstyle="round,pad=0.008,rounding_size=0.025",
                      transform=a1.transAxes, fc=BG, ec=AC, lw=1.6, zorder=5)
a1.add_patch(caja)
lineas = L["lineas"]
for i, (num, txt) in enumerate(lineas):
    x = 0.685 + (i % 2) * 0.152
    y = 0.50 - (i // 2) * 0.23
    a1.text(x, y, num, transform=a1.transAxes, color=AC, fontsize=12.5, weight="bold",
            family="monospace", zorder=6)
    a1.text(x, y - 0.075, txt, transform=a1.transAxes, color=MU, fontsize=7.2, zorder=6)
fig.text(0.94, 0.015, "github.com/JorgeArielSantillan/gpr-cnn-fdtd", color=AC2, fontsize=10,
         ha="right", family="monospace")
fig.text(0.06, 0.015, "Jorge Ariel Santillán", color=TX, fontsize=10, weight="bold")
guardar(fig, 30)
print("frames:", k)
