"""Demo con ejemplos del test: etiqueta real frente a lo que dice cada modelo.

Pasa por 10 caras de test elegidas a mano (8 que el SVM con CLIP acierta y 2
que falla) y, para cada una, enseña la etiqueta oficial y la distribución de
probabilidades de:

- SVM sobre embeddings de CLIP (el mejor modelo del cuaderno),
- CLIP zero-shot con los prompts v3 del cuaderno,
- SVM sobre HOG (el mejor descriptor clásico).

Usa los mismos modelos que demo_camara.py. Con --auditoria usa las 60 caras
que anotamos a mano y enseña también lo que puso cada anotador.

Uso:
    python demo_ejemplos.py                       # las 10 caras, 5 s cada una
    python demo_ejemplos.py --espera 10 --segundos 8
    python demo_ejemplos.py --auditoria           # las 60 caras anotadas
    python demo_ejemplos.py --guardar demo.mp4    # además graba un vídeo

Al abrir la ventana espera unos segundos (--espera) antes de empezar a pasar
las caras y se para en la última.

Teclas: espacio pausa · n/→ siguiente · b/← anterior · f pantalla completa · q/ESC salir
"""

import argparse
import time
from io import BytesIO
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import requests

from demo_camara import (
    CLASSES,
    COLORS,
    FONT,
    RESULTS_DIR,
    EmotionModels,
    extract_hog,
    find_image,
)

SUBSET_ZIP = RESULTS_DIR / "fer2013_subconjunto.zip"
SUBSET_URL = (
    "https://upm365-my.sharepoint.com/:u:/g/personal/"
    "oliver_anderson_alumnos_upm_es/"
    "IQDeKmpb0q3JRLvsSndM1EfcAb6NvFSxW3A7L7NY1kJmhvo"
    "?e=OXXZZ8&download=1"
)

WIDTH, HEIGHT = 1280, 720
MODELS = [
    ("svm_clip", "SVM + CLIP"),
    ("zero_shot", "CLIP zero-shot (v3)"),
    ("svm_hog", "SVM + HOG"),
]
GREEN, RED = (90, 200, 90), (80, 80, 240)

# Caras del test del subconjunto: (etiqueta oficial, fichero en test/<etiqueta>/).
# Son caras claras que el SVM con CLIP acierta con confianza, más dos fallos de
# los pares que más se confunden: fear con surprise y neutral con sad.
EJEMPLOS = [
    ("happy", "PrivateTest_23250597.jpg"),
    ("surprise", "PublicTest_18135788.jpg"),
    ("angry", "PrivateTest_1221822.jpg"),
    ("neutral", "PrivateTest_23717683.jpg"),
    ("fear", "PublicTest_40089687.jpg"),  # fallo: el modelo dice surprise
    ("disgust", "PublicTest_86861373.jpg"),
    ("sad", "PrivateTest_77212180.jpg"),
    ("fear", "PrivateTest_74791833.jpg"),
    ("neutral", "PublicTest_3615243.jpg"),  # fallo: el modelo dice sad
    ("happy", "PublicTest_69592237.jpg"),
]


# ----------------------------------------------------------------------------
# Ejemplos
# ----------------------------------------------------------------------------
def read_48(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"No se ha podido leer {path}")
    return cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)


def test_examples():
    examples = []
    for label, name in EJEMPLOS:
        path = find_image(f"test/{label}/{name}")
        if path is None:
            raise SystemExit(f"No encuentro test/{label}/{name}. Descomprime el dataset en test/.")
        examples.append({"face": read_48(path), "label": label, "name": name})
    return examples


def subset_zip():
    if not SUBSET_ZIP.is_file():
        print("Descargando el subconjunto (11 MB)...", flush=True)
        response = requests.get(SUBSET_URL, timeout=(15, 120))
        response.raise_for_status()
        if not response.content.startswith(b"PK\x03\x04"):
            raise SystemExit("OneDrive no ha devuelto el ZIP del subconjunto.")
        SUBSET_ZIP.write_bytes(response.content)
    return SUBSET_ZIP


def audit_examples():
    """Las 60 caras anotadas, con la etiqueta oficial y las de los dos anotadores."""
    with ZipFile(subset_zip()) as archive:
        faces = np.load(BytesIO(archive.read("auditoria/caras.npy")))
        official = pd.read_csv(BytesIO(archive.read("auditoria/official_labels.csv")))
        notes = pd.read_csv(BytesIO(archive.read("auditoria/annotations.csv")))
    # caras.npy sigue el orden de official_labels.csv.
    rows = official.merge(notes, on="id", how="left", validate="one_to_one")
    return [
        {
            "face": faces[k],
            "label": row.official,
            "name": f"cara {row.id} de 60",
            "humans": (row.annotator_1, row.annotator_2),
        }
        for k, row in enumerate(rows.itertuples())
    ]


# ----------------------------------------------------------------------------
# Modelos
# ----------------------------------------------------------------------------
def classify(models, face):
    """Probabilidades de cada modelo y su predicción.

    Para los SVM la predicción es predict(), como en el cuaderno: las barras son
    las probabilidades calibradas (Platt) y en algún caso su máximo no coincide.
    """
    proba = models.predict(face)
    labels = {"zero_shot": CLASSES[int(np.argmax(proba["zero_shot"]))]}
    labels["svm_clip"] = models.svm_clip.predict(models.embed(face))[0]
    if models.svm_hog is not None:
        labels["svm_hog"] = models.svm_hog.predict(extract_hog(face).reshape(1, -1))[0]
    return {"proba": proba, "label": labels}


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
def put(img, text, org, scale=0.6, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_model(img, x, y, w, title, proba, pred, label):
    hit = pred == label
    put(img, title, (x, y), 0.75, (255, 255, 255), 2)
    put(img, "ACIERTO" if hit else "FALLO", (x + w - 120, y), 0.7, GREEN if hit else RED, 2)

    for i, c in enumerate(CLASSES):
        top = y + 14 + i * 24
        bar = int((w - 170) * proba[i])
        if c == label:  # fondo claro en la etiqueta real
            cv2.rectangle(img, (x - 8, top - 2), (x + w, top + 20), (70, 70, 70), -1)
        cv2.rectangle(img, (x + 110, top), (x + 110 + bar, top + 18), COLORS[c], -1)
        cv2.rectangle(img, (x + 110, top), (x + w - 60, top + 18), (100, 100, 100), 1)
        name = f"> {c}" if c == pred else f"  {c}"
        put(img, name, (x, top + 15), 0.55, (255, 255, 255), 2 if c == pred else 1)
        put(img, f"{proba[i]:.0%}", (x + w - 52, top + 15), 0.5)


def render(examples, preds, i, paused):
    ex, pred = examples[i], preds[i]
    img = np.full((HEIGHT, WIDTH, 3), 28, np.uint8)

    # Columna izquierda: la cara tal como la ve el modelo y la etiqueta real.
    put(img, "Lo que ve el modelo (48x48)", (40, 40), 0.6)
    big = cv2.resize(ex["face"], (384, 384), interpolation=cv2.INTER_NEAREST)
    img[56:440, 40:424] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

    put(img, "Etiqueta real", (40, 485), 0.65)
    put(img, ex["label"].upper(), (40, 535), 1.4, COLORS[ex["label"]], 3)
    if "humans" in ex:
        for k, h in enumerate(ex["humans"]):
            put(img, f"Anotador {k + 1}:", (40, 585 + 34 * k), 0.65)
            put(img, h, (200, 585 + 34 * k), 0.75, COLORS.get(h, (255, 255, 255)), 2)
    put(img, ex["name"], (40, 665), 0.45, (150, 150, 150))

    # Columna derecha: distribución de cada modelo.
    y = 40
    for key, title in MODELS:
        if key in pred["label"]:
            draw_model(img, 500, y, 740, title, pred["proba"][key], pred["label"][key], ex["label"])
            y += 205

    # Pie: progreso y aciertos acumulados hasta este ejemplo.
    score = "    ".join(
        f"{title.split(' (')[0]} {sum(preds[j]['label'][key] == examples[j]['label'] for j in range(i + 1))}"
        f"/{i + 1}"
        for key, title in MODELS
        if key in pred["label"]
    )
    cv2.line(img, (40, 682), (WIDTH - 40, 682), (70, 70, 70), 1)
    put(img, f"Ejemplo {i + 1}/{len(examples)}" + ("  (pausa)" if paused else ""), (40, 708), 0.55)
    put(img, "Aciertos:  " + score, (500, 708), 0.55, (200, 200, 200))
    return img


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--segundos", type=float, default=5.0, help="segundos por cara")
    parser.add_argument("--espera", type=float, default=5.0, help="segundos antes de empezar")
    parser.add_argument("--auditoria", action="store_true", help="usa las 60 caras anotadas")
    parser.add_argument("--guardar", metavar="VIDEO.mp4", help="graba la demo en un vídeo")
    args = parser.parse_args()

    examples = audit_examples() if args.auditoria else test_examples()
    print("Cargando modelos...", flush=True)
    models = EmotionModels()
    print(f"Clasificando {len(examples)} caras...", flush=True)
    preds = [classify(models, ex["face"]) for ex in examples]

    writer = None
    if args.guardar:
        fps = 30
        writer = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
        for i in range(len(examples)):
            frame = render(examples, preds, i, False)
            for _ in range(int(fps * args.segundos)):
                writer.write(frame)
        writer.release()
        print("Vídeo guardado en", args.guardar)

    window = "Detector de emociones - ejemplos del test"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, WIDTH, HEIGHT)
    fullscreen, paused, i = False, False, 0
    shown_at = time.monotonic() + args.espera  # la primera cara aguanta la espera extra

    while True:
        cv2.imshow(window, render(examples, preds, i, paused))
        key = cv2.waitKeyEx(50)
        step = 0
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if key in (ord("n"), 65363, 2555904):  # n o flecha derecha
            step = 1
        if key in (ord("b"), 65361, 2424832):  # b o flecha izquierda
            step = -1
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(
                window,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
            )
        last = len(examples) - 1
        if not paused and i < last and time.monotonic() - shown_at >= args.segundos:
            step = step or 1
        if step:
            i = min(max(i + step, 0), last)  # se queda en la última cara
            shown_at = time.monotonic()
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
