# GPR + CNN: detección de objetos enterrados con radar simulado por FDTD

**Detecting buried objects with ground-penetrating radar: FDTD-simulated B-scans + a multi-task CNN.**

🔗 **Vitrina / Showcase:** [English](https://jorgearielsantillan.github.io/gpr-cnn-fdtd/) · [Español](https://jorgearielsantillan.github.io/gpr-cnn-fdtd/es.html)

![Animación: el pulso entra al suelo, la antena arma el B-scan y la CNN lee la hipérbola](docs/img/gpr_cnn.gif)

Un radar de penetración terrestre (GPR) emite pulsos electromagnéticos hacia el suelo y registra los ecos. Al recorrer la superficie, un objeto enterrado deja una **hipérbola** en la imagen (B-scan). Hoy esas imágenes las interpreta una persona. En este proyecto:

1. **Simulo la física**: un solver FDTD 2D propio, basado en el capítulo 3 de *Electromagnetic Simulation Using the FDTD Method with Python* (Sullivan), con PML, suelo con pérdidas, objetos enterrados y piedras como ruido.
2. **Genero un dataset** de 2000 B-scans con escenarios aleatorios.
3. **Entreno una CNN multitarea** que, a partir de un B-scan, responde a la vez:
   - **¿Qué hay?** sin objeto / metal / PVC / cavidad de aire (clasificación)
   - **¿Dónde?** posición horizontal y profundidad (regresión)
   - **¿De qué tamaño?** radio del objeto
   - **¿Cómo es el suelo?** permitividad relativa εr (la deduce de la apertura de la hipérbola)

## Resultados (test, 300 B-scans nunca vistos)

| Métrica | 1300 B-scans | **2000 B-scans** |
|---|---|---|
| Exactitud de clasificación (4 clases) | 94,4 % | **96,3 %** |
| Error medio en posición x | 2,4 cm | **2,0 cm** |
| Error medio en profundidad | 1,5 cm | **1,6 cm** |
| Error medio en radio | 0,7 cm | **0,6 cm** |
| Error medio en εr del suelo (rango 4–12) | 0,54 | **0,44** |

**El metal se reconoce siempre (75 de 75)**: su eco invierte la polaridad. Los pocos errores son entre PVC y cavidad de aire, que tienen menor εr que el suelo y dan ecos de la misma polaridad: se distinguen solo por la amplitud.

Más datos mejoran sobre todo la clasificación y la estimación del suelo; la profundidad ya estaba limitada por la resolución de la simulación (celda de 1 cm).

| Matriz de confusión | Regresión (real vs predicho) |
|---|---|
| ![](docs/img/matriz_confusion.png) | ![](docs/img/regresion.png) |

![Ejemplos de predicciones](docs/img/ejemplos.png)

## Cómo funciona

![Geometría, propagación de la onda y B-scan simulado](docs/img/demo_bscan.png)

### Simulación FDTD (`fdtd_gpr.py`)
- Modo TM 2D con Dz, Ez, Hx, Hy normalizados y **PML de Sullivan** en los cuatro bordes.
- Medios con pérdidas (σ del suelo de 1 a 20 mS/m), metal como conductor perfecto.
- **Vectorizado con NumPy y con dimensión de "batch"**: las 32 posiciones de la antena se simulan en paralelo, alrededor de 100 veces más rápido que los bucles del libro.
- Pulso derivada de gaussiana de ~1 GHz; receptor a 2 cm del emisor.
- Procesamiento típico de GPR: remoción de fondo (resta de la traza media) y ganancia en el tiempo.

### Dataset (`generar_dataset.py`)
- Suelo con εr de 4 a 12, objeto de 2 a 8 cm de radio enterrado entre 10 y 50 cm, de 0 a 4 piedras aleatorias.
- Clases balanceadas, generación en paralelo y por bloques (se puede cortar y retomar).

### CNN (`entrenar_cnn.py`, PyTorch)
- 4 bloques convolucionales y un tronco común con **dos cabezas**: clasificación (entropía cruzada) y regresión (Smooth L1, solo cuando hay objeto).
- **No se normaliza cada B-scan por separado**: la polaridad del eco (el metal la invierte) y la amplitud son las que distinguen los materiales.
- Aumento de datos: espejo horizontal (con la etiqueta de posición reflejada) y ruido gaussiano.

## Uso

```bash
pip install -r requirements.txt
python fdtd_gpr.py          # demo: simula un caso y grafica (≈ 4 s)
python entrenar_cnn.py      # genera el dataset que falte, entrena y evalúa
```

Generar los 2000 B-scans lleva unas 2 horas en una notebook Ryzen 7 con 6 procesos. Las figuras y el modelo (`modelo_gpr.pt`) quedan en `resultados/`.

## Limitaciones

- **Datos 100 % simulados**: en campo real el desempeño sería menor; haría falta *fine-tuning* con mediciones.
- **2D**: el objeto es un cilindro infinito (buena aproximación para caños y cables que cruzan el recorrido).
- Suelo homogéneo y un solo objeto por B-scan.

Próximos pasos: suelos en capas, varios objetos por B-scan (detección tipo YOLO) y validación con datos medidos.

## Publicar la vitrina (GitHub Pages)
1. `python preparar_vitrina.py` (copia las figuras a `docs/img/`).
2. En GitHub: **Settings → Pages → Source: Deploy from a branch → main / docs**.

## Autor

**Jorge Ariel Santillán**, Ingeniero Electricista (UNAHUR), estudiante de la Tecnicatura Universitaria en Inteligencia Artificial.
GitHub: [@JorgeArielSantillan](https://github.com/JorgeArielSantillan)

Licencia MIT.
