# Proyecto 8 - Detector de emociones

**Grupo M:** Makar Isaev y Oliver Anderson Llorens

Reto: ¿qué emociones confundimos también los humanos? ¿Cuánto ruido tienen las etiquetas?

Clasificación de expresiones faciales en imágenes de 48 x 48 píxeles. Comparamos los errores de los modelos con nuestras anotaciones de 60 caras.

[Abrir `develop.ipynb` en Google Colab](https://colab.research.google.com/github/oliverAnderson18/deteccion_emociones/blob/master/develop.ipynb)

## Datos

[FER-2013 (Kaggle)](https://www.kaggle.com/datasets/msambare/fer2013) contiene 35.887 imágenes en gris de siete emociones.

Según Kaggle, FER-2013 usa [Open Database License 1.0 (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/) para la base de datos y [Database Contents License 1.0 (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/) para su contenido.

Limpiamos el dataset con dHash. Descartamos las 12 imágenes completamente negras (11 de train y 1 de test): como no tienen ningún cambio de brillo, su huella es todo ceros. También quitamos las imágenes repetidas, que comparten huella, y dejamos una de cada grupo. Si una imagen está repetida entre train y test, conservamos la de test para evitar fugas de datos. El subconjunto final tiene 6.456 imágenes (5.076 de train y 1.380 de test): 1.000 por emoción, salvo `disgust`, con las 456 que quedan tras la limpieza.

| Descarga (OneDrive) | Contenido | Tamaño |
|---|---|---:|
| [Subconjunto usado](https://upm365-my.sharepoint.com/:u:/g/personal/oliver_anderson_alumnos_upm_es/IQDeKmpb0q3JRLvsSndM1EfcAb6NvFSxW3A7L7NY1kJmhvo?e=OXXZZ8&download=1) | 6.456 imágenes de 48 × 48, `subconjunto.csv` y las 60 caras anotadas | 11 MB |
| [FER-2013 completo](https://upm365-my.sharepoint.com/:u:/g/personal/m_isaev_alumnos_upm_es/IQCCEo6WLS8MQo8v_WJq3puyAXBRnYVKuuZGVitAjMBJjH0?e=KRgXA5&download=1) | 35.887 imágenes, solo para la exploración y el preprocesado | 63 MB |
| [Embeddings de CLIP](https://upm365-my.sharepoint.com/:u:/g/personal/oliver_anderson_alumnos_upm_es/IQC5ujFaUGNJT40QIL_idld1AYhR5CepLV-MwOWzgc6WvxM?e=2EwZAV&download=1) | ViT-B/32, 512 dimensiones | 12 MB |
| [Embeddings de ResNet50](https://upm365-my.sharepoint.com/:u:/g/personal/oliver_anderson_alumnos_upm_es/IQC_5wNnzBn8S7oVaO9EkCfxAcb3-TAZ3MfYzFsTolBqPdk?e=g9jzEZ&download=1) | 2.048 dimensiones | 23 MB |

El cuaderno descarga todo automáticamente asi que no hace falta bajar nada a mano.

## Método y resultados

Comparamos HOG, LBP y ORB con embeddings de ResNet50 y CLIP ViT-B/32. Para clasificar usamos SVM con validación cruzada en train y kNN con FAISS (`k=15`). El cuaderno incluye matrices de confusión, t-SNE y tiempos frente a búsqueda exhaustiva.

| Descriptor | SVM, balanced accuracy | kNN con FAISS exacto, balanced accuracy |
|---|---:|---:|
| CLIP | 63,8 % | 56,0 % |
| ResNet50 | 45,2 % | 35,3 % |
| HOG | 43,9 % | 40,0 % |
| LBP | 31,9 % | 25,7 % |
| ORB | 25,3 % | 20,9 % |

En CLIP zero-shot, el balanced accuracy fue del 33,9 % con un prompt empleando adjetivos, 37,5 % con sinónimos y gestos y del 41,2 % al combinar los prompts.

El acuerdo entre anotadores fue 0,901 (0,572 y 0,553 frente a FER-2013). Humanos y modelos comparten confusiones como `angry <-> disgust`, `fear <-> surprise` y `neutral <-> sad`. Solo en 19 de las 60 caras, los dos anotadores eligieron la misma emoción y esta difería de la etiqueta oficial.

## Cómo reproducir el trabajo

1. Abre el cuaderno en Colab y ejecuta esta celda al inicio:

   ```python
   !git clone https://github.com/oliverAnderson18/deteccion_emociones.git
   %cd deteccion_emociones
   %pip install -q -r requirements.txt
   ```

2. Ejecuta el cuaderno de principio a fin. Si faltan las carpetas `train` y `test`, se descargan desde OneDrive.

En local, instala las dependencias con `python -m pip install -r requirements.txt` y abre el cuaderno desde la raíz del repositorio. Los CSV de anotaciones usan los índices del test original. Si cambias el subconjunto, usa una carpeta de resultados nueva para recalcular los embeddings.

## Demo

**Vídeo de la demo:** [ver en Google Drive](https://drive.google.com/file/d/1u03L26CoRLLq2B7LAzcY5chjo_Wsgz6W/view?usp=sharing) (1 min).

