# Prototipo Preliminar — Evaluación Automática de Respuestas Cortas (CCPG1043)

Prototipo ejecutable de punta a punta del flujo de pre-calificación ordinal para respuestas cortas de programación en Python (subconjunto preliminar de **10 preguntas** del corpus SPRAG traducidas al español, preservando código, operadores y el literal `"None"`).

## 1. Requisitos previos

- **Python 3.11+** (probado en `Python 3.11.1` sobre Windows 10).
- Si ejecutas el proyecto en un entorno nuevo o virtual, instala las dependencias exactas:

```powershell
pip install -r requirements.txt
```

> Nota: La primera ejecución de `xlm-roberta-base` descarga los pesos desde Hugging Face (~1.1 GB) y los guarda en caché local.

---

## 2. Cómo ejecutar el programa localmente (paso a paso)

Abre una terminal (PowerShell o CMD) y ubícate en la carpeta raíz del proyecto:



### Paso 1: Reconstruir y preparar los datos traducidos (10 preguntas)

```powershell
python scripts/build_10q_es_dataset.py
```

**Qué hace y qué genera:**
- Lee `data/raw/refstdcombined.csv` y `data/raw/Question_data.csv` con `keep_default_na=False`.
- Reconstruye las 28 filas desplazadas (27 registros afectados) obteniendo los **4,039** registros lógicos completos.
- Filtra las **10 preguntas** alineadas a CCPG1043, aplica las traducciones al español y verifica la preservación de `"None"` y `"-"`.
- Guarda:
  - `data/processed/sprag_clean_all.csv` (corpus completo limpio)
  - `data/processed/sprag_10q_es.csv` (505 respuestas traducidas de 10 preguntas)
  - `data/processed/reference_bank_10q_es.csv` (banco de preguntas y respuestas de referencia)
  - `results/dataset_audit.json` (conteos y distribución de clases)

### Paso 2: Ejecutar el prototipo completo (TF-IDF + XLM-RoBERTa CORAL 1 época)

```powershell
python scripts/run_prototype.py
```

*(En CPU sin GPU, el entrenamiento de 1 época de `xlm-roberta-base` tarda ~6 minutos y la inferencia de 250 respuestas ~1 minuto.)*

**Qué hace y qué genera:**
1. Crea las particiones agrupadas y estratificadas sin fuga de datos (`SPLIT_SEED=42`, `TRAIN_SEED=1044`) en `data/processed/splits_10q.json`.
2. Ejecuta dos corridas completas de la línea base **TF-IDF + 5 regresiones logísticas ordinales** (verificando reproducibilidad exacta).
3. Entrena **1 época** de `xlm-roberta-base + CoralOrdinalHead` (`max_length=256`, `lr=2e-5`, `batch_size=16`), calibra por umbral con monotonía PAVA, selecciona `tau_U` en validación y evalúa **una sola vez** sobre el bloque *hold-out* de prueba.
4. Ejecuta el flujo de lote CSV docente (`data/processed/batch_test_input.csv`) y mide el tiempo real de un lote de 250 respuestas para ambos modelos.
5. Guarda en `results/`:
   - Línea base TF-IDF: `metrics_validation.json`, `metrics_test.json`, `test_predictions.csv`, `batch_consolidated_output.csv`, `confusion_matrix_test.csv`.
   - Encoder `xlm-roberta-base + CORAL`: `metrics_validation_xlmr.json`, `metrics_test_xlmr.json`, `test_predictions_xlmr.csv`, `batch_consolidated_output_xlmr.csv`, `confusion_matrix_test_xlmr.csv`, `checkpoints/xlmr_coral_epoch1.pt`.
   - Auditoría y entorno: `reproducibility_check.json`, `environment_info.json`.

---

## 3. Cómo correr la versión completa multi-época en GPU (Google Colab o Kaggle)

Para entrenar hasta 5 épocas (`MAX_EPOCHS = 5` en `src/config.py`) con aceleración GPU sobre este mismo subconjunto o sobre el corpus completo:

1. Sube la carpeta `preliminar/` completa a Google Drive, Colab o Kaggle con **GPU activada**.
2. Abre `notebooks/prototipo_xlmr_coral_gpu.ipynb` y ejecuta todas las celdas.

---

## 4. Estructura del proyecto

- `data/raw/`: archivos originales (`Question_data.csv`, `refstdcombined.csv`).
- `data/processed/`: corpus limpio, subconjunto traducido de 10 preguntas, banco de referencia, particiones y lote CSV de entrada.
- `src/`: módulos desacoplados según el Diagrama B (`config.py`, `data_prep.py`, `split_manager.py`, `input_filter.py`, `input_builder.py`, `baseline_tfidf.py`, `coral_model.py`, `calibrator.py`, `decoder.py`, `hitl_gate.py`, `consolidator.py`, `metrics.py`).
- `scripts/`: `translations_10q.py`, `build_10q_es_dataset.py` y `run_prototype.py`.
- `notebooks/`: `prototipo_xlmr_coral_gpu.ipynb`.
- `results/`: métricas en JSON, predicciones por respuesta, matriz de confusión, checkpoint y salida consolidada.
- `docs/`: `secciones_informe_preliminar.md` (secciones *6. Prototipo preliminar* y *7. Resultados preliminares* listas para pegar).
