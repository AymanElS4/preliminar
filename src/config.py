# -*- coding: utf-8 -*-
"""Configuración centralizada del prototipo preliminar (semillas, rutas e hiperparámetros)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
DOCS_DIR = ROOT_DIR / "docs"

# Semillas reproducibles separadas (partición vs entrenamiento)
SPLIT_SEED = 42
TRAIN_SEED = 1044

# Hiperparámetros del diseño (Tabla de Hiperparámetros del informe)
MAX_LENGTH = 256
BATCH_SIZE_TRAIN = 16
BATCH_SIZE_INFER = 64
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_EPOCHS = 1  # Prototipo preliminar: 1 época (diseño completo usa hasta 5 épocas)
EARLY_STOPPING_PATIENCE = 2
DROPOUT_RATE = 0.2
TAU_U_MIN = 0.15
TAU_U_MAX = 0.35

# Preguntas seleccionadas para el prototipo preliminar (10 preguntas alineadas a CCPG1043)
SELECTED_10_QIDS = [
    "PythonQ002",  # Define: función
    "PythonQ003",  # Difference: list vs tuple
    "PythonQ013",  # Explain: dictionary
    "PythonQ017",  # Difference: break vs continue
    "PythonQ022",  # Apply: generar números 50..500 (código Python)
    "PythonQ024",  # Explain: operadores de división /, //, %
    "PythonQ028",  # Apply: dígitos en cadena (contiene '-' y código)
    "PythonQ032",  # Difference: del vs remove()
    "PythonQ039",  # Define: recursión
    "PythonQ046",  # Remember: valor por defecto None (contiene literal 'None')
]

BASELINE_VERSION = "tfidf-ordinal-logreg-v0.1-proto10q"
CORAL_VERSION = "xlm-roberta-base-coral-v0.1-proto10q"
