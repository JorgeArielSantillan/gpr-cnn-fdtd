"""
preparar_vitrina.py — Copia las figuras de los resultados a docs/img/
para la vitrina web (GitHub Pages) y el README. Correlo una vez antes de subir.
"""
import os
import shutil

DESTINO = os.path.join("docs", "img")
FIGURAS = ["matriz_confusion.png", "regresion.png", "ejemplos.png", "curvas.png"]

os.makedirs(DESTINO, exist_ok=True)
if os.path.exists("demo_bscan.png"):
    shutil.copy("demo_bscan.png", os.path.join(DESTINO, "demo_bscan.png"))
for carpeta, sufijo in (("resultados", ""), ("resultados_1300", "_1300"), ("resultados1300", "_1300")):
    for f in FIGURAS:
        origen = os.path.join(carpeta, f)
        if os.path.exists(origen):
            nombre = f.replace(".png", f"{sufijo}.png")
            shutil.copy(origen, os.path.join(DESTINO, nombre))
            print(f"  copiada: {origen} → docs/img/{nombre}")
print("Listo. Abrí docs/index.html en el navegador para ver la vitrina.")
