# Enveda CASMI 2026 - Molecule ID From Mass Spectra

Colección de notebooks desarrollados para la competición **Enveda CASMI 2026 - Molecule ID From Mass Spectra** de Kaggle. El objetivo del proyecto es predecir una estructura química en formato SMILES a partir de espectros LC-MS/MS y generar candidatos precisos tanto para moléculas conocidas como para estructuras nuevas.

## Contexto de la competición

La espectrometría de masas moderna puede detectar miles de moléculas presentes en muestras naturales, pero su identificación sigue siendo un desafío. Los métodos tradicionales suelen comparar los espectros con bibliotecas de referencia, por lo que funcionan bien con compuestos conocidos y tienen dificultades con moléculas desconocidas.

La solución desarrollada en este repositorio combina varias estrategias de recuperación:

- búsqueda de espectros similares en la biblioteca de entrenamiento;
- predicción de un fingerprint molecular mediante aprendizaje profundo;
- recuperación de estructuras candidatas en bases químicas públicas;
- generación de candidatos de novo y variantes estructurales.

El resultado final es un archivo `submission.csv` con hasta 25 candidatos por `molecule_id`.

## Notebooks

| Notebook | Propósito |
|---|---|
| [`01-eda-and-validation-setup.ipynb`](notebooks/01-eda-and-validation-setup.ipynb) | Explora los datos, configura el entorno y valida los datos mediante un esquema de `GroupKFold` agrupado por InChIKey14. Incluye la implementación de MRR@25. |
| [`02-preprocessing-and-fingerprint-model.ipynb`](notebooks/02-preprocessing-and-fingerprint-model.ipynb) | Prepara los espectros y entrena una red neuronal que predice fingerprints moleculares Morgan de 1024 bits a partir de los picos principales. |
| [`03-inference-submission.ipynb`](notebooks/03-inference-submission.ipynb) | Genera inferencias y construye el formato de entrega requerido por Kaggle. |
| [`04-local-validation-evaluation.ipynb`](notebooks/04-local-validation-evaluation.ipynb) | Evalúa el modelo localmente mediante inferencia sobre los folds de validación y calcula MRR@25 con filtrado por masa. |
| [`05-class2-fingerprint-retrieval.ipynb`](notebooks/05-class2-fingerprint-retrieval.ipynb) | Predice fingerprints en el conjunto de test y los utiliza para recuperar candidatos indexados en bases químicas como PubChem y COCONUT. |
| [`06-e2e-casmi.ipynb`](notebooks/06-e2e-casmi.ipynb) | Implementa el pipeline end-to-end: integra las tres clases de candidatos, elimina duplicados por InChIKey14 y genera la entrega final. |

## Estrategia de solución

### 1. Recuperación espectral

La solución compara el espectro de cada muestra con los espectros registrados en el conjunto de entrenamiento. Los candidatos se ordenan según su similitud espectral y se convierten en estructuras SMILES válidas.

### 2. Predicción y recuperación de fingerprints

Se utiliza un modelo `TopKEncoderMLP` entrenado con PyTorch. El modelo recibe los picos de mayor intensidad de cada espectro y predice un fingerprint Morgan binario de 1024 bits, generado con RDKit con radio 2.

El fingerprint predicho se compara con las estructuras indexadas de bibliotecas públicas. Esta aproximación permite recuperar candidatos estructuralmente cercanos cuando no existe una coincidencia espectral directa en el conjunto de entrenamiento.

### 3. Generación de candidatos de novo

Para las moléculas menos representadas, el pipeline incorpora variantes estructurales de candidatos semilla y deduplica los resultados mediante el bloque InChIKey14. Así se pueden añadir candidatos plausibles que no estén presentes en la biblioteca principal.

### 4. Fusión y deduplicación

El notebook end-to-end reúne las tres clases de candidatos, aplica puntuaciones y pesos independientes, elimina estructuras duplicadas y conserva los mejores candidatos por `molecule_id`.

La validación se realiza agrupando por estructura 2D (`InChIKey14`) para evitar que moléculas equivalentes aparezcan simultáneamente en entrenamiento y validación.

## Métrica

La métrica oficial se implementa como **Mean Reciprocal Rank at 25 (MRR@25)**. Para cada `molecule_id`, se comprueba si la estructura verdadera aparece entre las 25 predicciones y se calcula el recíproco de su posición:

```text
MRR@25 = mean(1 / rank_real_structure)
```

Si la estructura correcta no está entre las 25 primeras, su contribución es cero.

## Stack principal

- Python
- PyTorch
- RDKit
- pandas y NumPy
- scikit-learn
- SciPy
- Jupyter Notebooks

## Requisitos

Los notebooks están preparados para Kaggle y utilizan rutas bajo `/kaggle/input`. Para ejecutarlos fuera de Kaggle, puede ser necesario adaptar las rutas de entrada y descargar los datasets utilizados por la competición.

Dependencias principales:

```bash
pip install numpy pandas scipy scikit-learn torch rdkit
```

## Ejecución

El flujo recomendado es:

1. Ejecutar `01-eda-and-validation-setup.ipynb` para explorar los datos y construir los folds.
2. Ejecutar `02-preprocessing-and-fingerprint-model.ipynb` para entrenar el modelo de fingerprints.
3. Ejecutar `04-local-validation-evaluation.ipynb` para medir el rendimiento local.
4. Ejecutar `05-class2-fingerprint-retrieval.ipynb` para recuperar candidatos en las bases químicas.
5. Ejecutar `06-e2e-casmi.ipynb` para producir el conjunto final de predicciones.

El notebook `03-inference-submission.ipynb` contiene una versión adicional de inferencia orientada a la generación de la entrega.

## Estructura

```text
Enveda CASMI 2026 - Molecule ID From Mass Spectra/
└── notebooks/
    ├── 01-eda-and-validation-setup.ipynb
    ├── 02-preprocessing-and-fingerprint-model.ipynb
    ├── 03-inference-submission.ipynb
    ├── 04-local-validation-evaluation.ipynb
    ├── 05-class2-fingerprint-retrieval.ipynb
    └── 06-e2e-casmi.ipynb
```

## Descripción de Kaggle

> Modern mass spectrometry can detect thousands of molecules in nature, but identifying them all remains a challenge. Researchers must predict chemical structures from tandem mass spectra, even for molecules never seen before.
>
> Current methods mostly compare spectra against reference libraries. They work for known compounds but struggle with the many unknown molecules found in real biological samples. Many still require slow, expensive lab work to identify.
>
> In this competition, you’ll build machine learning models that predict 2D chemical structures (a SMILES string) from LC-MS/MS spectra. Your goal is to generate accurate SMILES representations for both known and novel molecules.
>
> Your solution could help researchers discover new medicines and identify disease biomarkers.

## Licencia

Consulta las reglas y condiciones de uso de Kaggle y de los datasets asociados antes de reutilizar los datos o publicar derivados.
