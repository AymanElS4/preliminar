# 6. Prototipo preliminar

En este prototipo preliminar se implementó y ejecutó de punta a punta el flujo operativo completo del sistema (Diagrama B) sobre un subconjunto de **10 preguntas alineadas al sílabo de CCPG1043** (*Fundamentos de Programación*) traducidas al español (**505 respuestas estudiantiles**, **443 grupos** únicos por texto normalizado). Se ejecutaron de forma real la reconstrucción y depuración de los CSV originales, la partición agrupada estratificada sin fuga de datos, el filtro de entrada, el armador de entradas, la línea base **TF-IDF + Regresión Logística Ordinal** (5 clasificadores binarios con *soft labels*) y el modelo neuronal **`xlm-roberta-base` + Cabeza Ordinal CORAL** entrenado durante **1 época** preliminar en CPU, junto con el calibrador por umbral con monotonía estricta, el decodificador ordinal, la compuerta *Human-in-the-Loop* (HITL), el consolidador de resultados y el cálculo completo de métricas. Quedaron fuera del alcance de este prototipo preliminar los otros dos *encoders* candidatos en inglés (`BERT` y `RoBERTa`), la validación cruzada completa de 5 pliegues, el entrenamiento de 3 a 5 épocas con múltiples semillas en GPU y el escalado al banco curricular completo; para correr el ajuste multi-época en GPU se dejó listo el cuaderno `notebooks/prototipo_xlmr_coral_gpu.ipynb`.

El flujo principal sigue linealmente los componentes del Diagrama B: primero, el **Filtro de entrada** lee el archivo CSV del lote docente con `keep_default_na=False` (conservando intacto el literal `"None"` en `PythonQ046`), empareja cada `QuestionID` con el banco de referencia en español, asigna calificación `0` por regla determinística a respuestas vacías o `"-"` (`origen="regla_vacio"`), y deriva a revisión humana cualquier registro ilegible o con `QuestionID` desconocido. Segundo, el **Armador de entradas** concatena enunciado, respuesta de referencia y respuesta del estudiante (usando los tokens especiales del tokenizador SentencePiece en `xlm-roberta-base` y delimitadores explícitos en TF-IDF), sin normalizar símbolos ni palabras reservadas de Python. Tercero, el modelo genera cinco *logits* ordinales (uno por umbral $k \in \{1, \dots, 5\}$). Cuarto, el **Calibrador** ajusta escala y sesgo por umbral usando únicamente validación y aplica el algoritmo *Pool Adjacent Violators* (PAVA) para garantizar probabilidades acumulativas monótonas ($p_1 \ge p_2 \ge p_3 \ge p_4 \ge p_5$). Quinto, el **Decodificador ordinal** reconstruye las seis probabilidades de clase ($\pi_0 \dots \pi_5$), selecciona la mediana como `nota_final`, calcula el valor esperado $E[Y|X]$, la probabilidad dentro de $\pm 1$ punto ($C_{\pm 1}$) y la incertidumbre $U_{\text{ord}}$. Sexto, la **Compuerta HITL** deriva al docente toda respuesta con $U_{\text{ord}} > \tau_U$, y el **Consolidador** genera el archivo final trazable.

| Componente del diseño (Diagrama B) | Archivo / Función | Estado |
| :--- | :--- | :--- |
| Depuración y reconstrucción de corpus | `src/data_prep.py` (`load_and_reconstruct_sprag`) | Implementado y ejecutado |
| Partición agrupada y estratificada | `src/split_manager.py` (`create_and_save_splits`) | Implementado (1 pliegue de validación de los 5 de CV) |
| Filtro de entrada y banco de referencia | `src/input_filter.py` (`filter_and_enrich_batch`) | Implementado y ejecutado |
| Armador de entradas | `src/input_builder.py` / `src/coral_model.py` (`AsagCoralDataset`) | Implementado y ejecutado |
| Línea base TF-IDF + Regresión Logística Ordinal | `src/baseline_tfidf.py` (`TfidfOrdinalBaseline`) | Implementado y ejecutado |
| Encoder XLM-RoBERTa + Cabeza CORAL | `src/coral_model.py` (`TransformerCoralClassifier`, `train_transformer_coral`) | Implementado y ejecutado (1 época en CPU; `BERT`/`RoBERTa` y 5 épocas en GPU pendientes) |
| Calibrador por umbral y monotonía | `src/calibrator.py` (`ThresholdPlattCalibrator`, `enforce_decreasing_monotonicity_pava`) | Implementado y ejecutado |
| Decodificador ordinal | `src/decoder.py` (`decode_ordinal_probabilities`) | Implementado y ejecutado |
| Compuerta HITL | `src/hitl_gate.py` (`select_tau_u_on_validation`, `apply_hitl_gate`) | Implementado y ejecutado |
| Consolidador de resultados | `src/consolidator.py` (`consolidate_batch_results`) | Implementado y ejecutado |

Para ejecutar el prototipo completo desde cero en línea de comandos:

```bash
python scripts/build_10q_es_dataset.py
python scripts/run_prototype.py
```

El flujo operativo recibe como entrada un archivo CSV de lote (`data/processed/batch_test_input.csv`) con columnas `ID, QuestionID, StudentAnswer_ES` y produce los archivos consolidados `results/batch_consolidated_output.csv` (TF-IDF) y `results/batch_consolidated_output_xlmr.csv` (`xlm-roberta-base + CORAL`) con las columnas `ID, QuestionID, nota_final, E_Y_X, C_pm1, U_ord, confianza, requiere_revision, motivo_revision, origen, version_modelo, p1, p2, p3, p4, p5`. Adicionalmente, para permitir la fase posterior de análisis de errores sin redactarla aquí, se guardan `results/test_predictions.csv` y `results/test_predictions_xlmr.csv` con las notas humanas (`Score1`, `Score2`, `Target_Score`) y la predicción del modelo por respuesta.

### Decisiones de implementación y supuestos

- **Fórmula de incertidumbre $U_{\text{ord}}$ (supuesto de implementación):** dado que el informe no fija la expresión matemática exacta, se definió la desviación absoluta esperada normalizada respecto a la nota mediana predicha $\hat{y}$: $U_{\text{ord}}(X) = \frac{1}{5}\sum_{j=0}^{5}\pi_j |j - \hat{y}|$, acotada en $[0, 1]$, donde $0$ representa certeza absoluta en una única nota y valores altos indican dispersión hacia notas lejanas.
- **Calibrador por umbral y monotonía PAVA:** se implementó escalado de Platt por umbral ($a_k z_k + c_k$) optimizado mediante L-BFGS-B con regularización $L_2$ ($\lambda = 0.05$) únicamente sobre los *logits* de validación contra las *soft labels*, seguido de proyección isotónica PAVA decreciente para impedir cruces entre $p_1 \dots p_5$ tras calibrar cada umbral por separado.
- **Criterio de selección de $\tau_U$:** se barrió la grilla $\tau_U \in [0.15, 0.35]$ con paso $0.01$ únicamente sobre validación, seleccionando el umbral que maximiza la separación $(\text{MAE}_{\text{derivadas}} - \text{MAE}_{\text{auto}})$ sujeto a mantener la tasa de derivación docente dentro del rango operativo $[8\%, 40\%]$, obteniéndose $\tau_U = 0.29$ para TF-IDF y $\tau_U = 0.35$ para `xlm-roberta-base`.
- **Acolchado dinámico y presupuesto preliminar de 1 época:** para viabilizar el entrenamiento de `xlm-roberta-base` en CPU sin alterar las representaciones, se usó acolchado dinámico por lote hasta el máximo del lote (tope `max_length = 256`, equivalente al acolchado fijo gracias a la máscara de atención en el *mean pooling*) y se fijó `MAX_EPOCHS = 1` como corrida preliminar.
- **Tokenización de código en la línea base TF-IDF:** se usó una unión de n-gramas de palabras/símbolos $(1,2)$ que conserva operadores Python (`/`, `//`, `[]`, `()`) y n-gramas de caracteres `char_wb` $(3,5)$, incorporando las *soft labels* $d_k = 0.5$ en `LogisticRegression` mediante duplicación exacta con pesos $0.5 w_k^+$ y $0.5$.
- **Uso de un solo pliegue de validación:** el prototipo entrenó y calibró sobre el pliegue 0 (`train=323`, `val=81`), dejando los 5 pliegues guardados en `data/processed/splits_10q.json`.

### Ejemplos ilustrativos reales del conjunto de prueba

1. **Caso aceptado automáticamente en ambos modelos (`RESP_0081`, `PythonQ003`):**
   - *Entrada:* Pregunta `"¿Cuál es la diferencia entre list y tuple en Python?"` | Respuesta del estudiante: `"list es mutable y tuple es inmutable\nlist puede tomar mucha memoria para almacenar y tuple puede tomar menos memoria para almacenar"` (real `Target_Score = 5`).
   - *TF-IDF:* `nota_final = 5`, $E[Y|X] = 4.4378$, $p = [0.9408, 0.9368, 0.9368, 0.9012, 0.7221]$, $U_{\text{ord}} = 0.1124 \le 0.29 \Rightarrow$ `requiere_revision = False`.
   - *XLM-RoBERTa (1 época):* `nota_final = 4`, $E[Y|X] = 3.0495$, $p = [0.7886, 0.7380, 0.6481, 0.5490, 0.3258]$, $U_{\text{ord}} = 0.3204 \le 0.35 \Rightarrow$ `requiere_revision = False`.
2. **Caso ambiguo derivado al docente en TF-IDF y mal calificado sin suficiencia de entrenamiento en 1 época (`RESP_0091`, `PythonQ013`):**
   - *Entrada:* Pregunta `"Escriba sobre la estructura de datos dictionary en Python."` | Respuesta del estudiante: `"es un dictionary"` (real `Target_Score = 0`).
   - *TF-IDF:* `nota_final = 4`, $E[Y|X] = 2.5555$, $p = [0.7110, 0.5922, 0.5245, 0.5151, 0.2128]$, $U_{\text{ord}} = 0.3740 > 0.29 \Rightarrow$ `requiere_revision = True` (la compuerta HITL interceptó la falla léxica).

---

# 7. Resultados preliminares

### Configuración exacta de la ejecución

- **Datos y auditoría previa:** al leer `refstdcombined.csv` con `csv.reader` y `keep_default_na=False`, se detectaron **4,067** filas físicas y **28** filas desplazadas por saltos de línea sin escapar que afectaron **27** registros lógicos (26 en `BasicML025` y 1 en `PythonQ059`), reconstruyéndose exactamente **4,039** registros y **114** preguntas (`68` `PythonQ` con `2,929` respuestas y `46` `BasicML` con `1,110` respuestas). Para el prototipo preliminar se seleccionaron **10 preguntas** representativas de CCPG1043 (`PythonQ002`, `PythonQ003`, `PythonQ013`, `PythonQ017`, `PythonQ022`, `PythonQ024`, `PythonQ028`, `PythonQ032`, `PythonQ039`, `PythonQ046`) cubriendo las 5 categorías cognitivas (`Define`, `Explain`, `Difference`, `Apply`, `Remember`), con **505 respuestas** traducidas al español (`443` grupos únicos). Su distribución de `Target_Score = round_even(avg_score)` es `{0: 61, 1: 56, 2: 81, 3: 51, 4: 158, 5: 98}` (`50.69 %` en notas 4–5 y `23.17 %` en notas 0–1), preservando `6` respuestas literales `"None"`/`"none"` en `PythonQ046` y `1` respuesta `"-"` en `PythonQ028`.
- **Partición y semillas:** semilla de partición `SPLIT_SEED = 42` y semilla de entrenamiento `TRAIN_SEED = 1044`. Con `StratifiedGroupKFold` agrupado por `(QuestionID, norm_text)` y estratificado por pregunta y nota, se obtuvo un bloque de prueba *hold-out* de **101** respuestas (`20.0 %`), validación de **81** respuestas (`16.0 %`) y entrenamiento de **323** respuestas (`64.0 %`, de las cuales `322` ingresaron al entrenamiento y `1` respuesta `"-"` fue calificada con `0` por regla determinística). Se verificó solapamiento `0` de grupos entre conjuntos y presencia de las 10 preguntas en los tres bloques.
- **Modelos, hardware, versiones y tiempos:**
  - *Línea base TF-IDF:* `tfidf-ordinal-logreg-v0.1-proto10q`, `5,033` características TF-IDF, `C=2.0`, entrenamiento en CPU de `0.4229 s` (en la corrida previa equivalente `0.4046 s`).
  - *Encoder Transformer:* `xlm-roberta-base` (12 capas, $H=768$) + `CoralOrdinalHead` (`dropout=0.2`), `AdamW(lr=2e-5, weight_decay=0.01)`, *warmup* lineal `10 %`, lote `16` (entrenamiento) / `64` (inferencia), `max_length=256`, **`1` época** (`21` pasos de optimización sobre `322` muestras), pérdida final de entrenamiento `0.5657`, tiempo total de entrenamiento en CPU **`359.603 s`** (`~6 min`).
  - *Entorno real:* Windows 10, procesador Intel64 de 8 hilos, **sin GPU** (`cuda_available = False`), Python `3.11.1`, PyTorch `2.9.1+cpu`, Transformers `5.26.0`, scikit-learn `1.8.0`, pandas `2.3.3`, numpy `2.2.6`, scipy `1.17.0`.

### Métricas obtenidas

| Métrica | TF-IDF (Validación, $n=81$) | TF-IDF (Prueba, $n=101$) | XLM-RoBERTa + CORAL 1 ép. (Validación, $n=81$) | XLM-RoBERTa + CORAL 1 ép. (Prueba, $n=101$) |
| :--- | :---: | :---: | :---: | :---: |
| QWK vs Evaluador 1 (`Score1`) | 0.6196 | 0.4392 | 0.0850 | 0.0457 |
| QWK vs Evaluador 2 (`Score2`) | 0.6405 | 0.4380 | 0.0785 | 0.0474 |
| **QWK promedio (criterio principal)** | **0.6301** | **0.4386** | **0.0818** | **0.0466** |
| QWK vs `Target_Score` | 0.6327 | 0.4545 | 0.0791 | 0.0474 |
| MAE vs `Target_Score` | 0.8272 | 0.9802 | 1.3086 | 1.3663 |
| MAE vs `Score1` / `Score2` | 0.8395 / 0.8272 | 1.0198 / 1.0198 | 1.3210 / 1.3333 | 1.3861 / 1.4653 |
| Exactitud (%) | 44.44 % | 43.56 % | 24.69 % | 26.73 % |
| Macro-F1 | 0.4019 | 0.3671 | 0.0970 | 0.1051 |
| F1 por clase (`0 / 1 / 2 / 3 / 4 / 5`) | 0.33 / 0.31 / 0.30 / 0.24 / 0.56 / 0.67 | 0.00 / 0.35 / 0.46 / 0.21 / 0.52 / 0.67 | 0.00 / 0.00 / 0.00 / 0.16 / 0.42 / 0.00 | 0.00 / 0.00 / 0.00 / 0.13 / 0.50 / 0.00 |
| % errores no exactos en $\pm 1$ | 66.67 % (30/45) | 61.40 % (35/57) | 59.02 % (36/61) | 51.35 % (38/74) |
| % total en $\pm 1$ | 81.48 % | 78.22 % | 69.14 % | 64.36 % |
| RPS (`Target_Score` / *soft*) | 0.1350 / 0.1320 | 0.1290 / 0.1229 | 0.1794 / 0.1754 | 0.1868 / 0.1802 |
| Brier por umbral (`p>=1..5`, duro) | 0.105 / 0.134 / 0.159 / 0.188 / 0.089 | 0.100 / 0.145 / 0.137 / 0.170 / 0.092 | 0.120 / 0.168 / 0.222 / 0.239 / 0.148 | 0.123 / 0.180 / 0.221 / 0.238 / 0.173 |
| ECE por umbral (`p>=1..5`, 5 bins) | 0.097 / 0.104 / 0.071 / 0.085 / 0.116 | 0.074 / 0.061 / 0.135 / 0.066 / 0.085 | 0.118 / 0.089 / 0.057 / 0.016 / 0.114 | 0.111 / 0.059 / 0.046 / 0.040 / 0.061 |

**Matrices de confusión en prueba (*hold-out*, $n=101$, filas = real `Target_Score`, columnas = predicho):**

*Línea base TF-IDF:*

| Real \ Predicho | 0 | 1 | 2 | 3 | 4 | 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 1 | 6 | 2 | 3 |
| **1** | 0 | 3 | 5 | 2 | 1 | 0 |
| **2** | 0 | 2 | 6 | 2 | 3 | 0 |
| **3** | 0 | 0 | 1 | 4 | 3 | 1 |
| **4** | 0 | 0 | 0 | 13 | 16 | 3 |
| **5** | 0 | 0 | 0 | 3 | 5 | 15 |

*XLM-RoBERTa + CORAL (1 época):*

| Real \ Predicho | 0 | 1 | 2 | 3 | 4 | 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 0 | 0 | 4 | 9 | 0 |
| **1** | 0 | 0 | 0 | 5 | 6 | 0 |
| **2** | 0 | 0 | 0 | 9 | 4 | 0 |
| **3** | 0 | 0 | 0 | 3 | 6 | 0 |
| **4** | 0 | 0 | 0 | 8 | 24 | 0 |
| **5** | 0 | 0 | 0 | 8 | 15 | 0 |

### Cumplimiento de criterios de éxito (sobre prueba *hold-out*)

| Criterio de éxito del informe | Meta | TF-IDF | XLM-RoBERTa + CORAL (1 ép.) |
| :--- | :---: | :---: | :---: |
| Superación de línea base (+10 % rel. sobre 56.11 %) | $\ge 61.72\%$ | 43.56 % (**No cumplido**) | 26.73 % (**No cumplido**) |
| Acuerdo ordinal robusto (QWK promedio) | $\ge 0.75$ | 0.4386 (**No cumplido**) | 0.0466 (**No cumplido**) |
| Error marginal acotado (MAE) | $< 0.50$ | 0.9802 (**No cumplido**) | 1.3663 (**No cumplido**) |
| Errores no exactos dentro de $\pm 1$ punto | $\ge 80\%$ | 61.40 % (**No cumplido**) | 51.35 % (**No cumplido**) |
| Equilibrio entre categorías (Macro-F1) | $\ge 0.50$ | 0.3671 (**No cumplido**) | 0.1051 (**No cumplido**) |
| Utilidad del triaje ($\text{MAE}_{\text{derivadas}} > \text{MAE}_{\text{auto}}$) | Mayor error en derivadas | 1.8077 vs 0.6933 (**Cumplido**) | 1.7143 vs 1.3103 (**Cumplido**) |
| Eficiencia operativa (lote de 250 respuestas) | $< 180\text{ s}$ | 0.1578 s (**Cumplido**) | 60.4065 s (**Cumplido**) |

### Triaje HITL, latencia de lote de 250 y reproducibilidad

En **TF-IDF**, con $\tau_U = 0.29$, la compuerta derivó el `25.74 %` en prueba (`26/101`) con $\text{MAE}_{\text{auto}} = 0.6933$ frente a $\text{MAE}_{\text{derivadas}} = 1.8077$, y un MAE estrictamente creciente por intervalos de $U_{\text{ord}}$: `[0.00, 0.15]` ($n=11$, MAE `0.1818`), `(0.15, 0.25]` ($n=42$, MAE `0.5476`), `(0.25, 0.35]` ($n=38$, MAE `1.2632`) y `(0.35, 1.00]` ($n=10$, MAE `2.6000`). En **XLM-RoBERTa + CORAL (1 época)**, con $\tau_U = 0.35$, se derivó el `13.86 %` (`14/101`) con $\text{MAE}_{\text{auto}} = 1.3103$ (`87` respuestas en `(0.25, 0.35]`) frente a $\text{MAE}_{\text{derivadas}} = 1.7143$ (`14` respuestas en `(0.35, 1.00]`), sin ninguna respuesta en `[0.00, 0.25]` debido a la alta dispersión inicial del modelo tras una sola época. El procesamiento completo de **250 respuestas** en CPU tomó **`0.1578 s`** en TF-IDF y **`60.4065 s`** en `xlm-roberta-base + CORAL` (ambos por debajo del límite de `180 s`). En reproducibilidad, dos corridas completas de TF-IDF produjeron métricas y predicciones idénticas (`max_abs_diff_u_ord = 0.0`), y la inferencia de `xlm-roberta-base` desde su punto de control guardado (`results/checkpoints/xlmr_coral_epoch1.pt`) resultó determinística (`xlmr_deterministic_inference_match = True`).

### Interpretación técnica y limitaciones

El resultado experimental más importante de esta corrida preliminar es el contraste entre convergencia suficiente de un modelo lineal ligero y **subentrenamiento severo de un Transformer con 1 sola época sobre 322 ejemplos**. Con `batch_size = 16`, 1 época equivale únicamente a **21 actualizaciones de gradiente** (de las cuales 2 corresponden al *warmup* inicial) con tasa `2e-5`: insuficiente para adaptar las 12 capas de `xlm-roberta-base` y la cabeza CORAL recién inicializada. Como muestra la matriz de confusión de `xlm-roberta-base`, las probabilidades predichas permanecen casi planas cerca de la media del conjunto de entrenamiento (`p4` alrededor de `0.50–0.56`), colapsando todas las predicciones en las clases `3` (`37`) y `4` (`64`), con `QWK_avg = 0.0466` y `Macro-F1 = 0.1051`. Por su parte, la línea base **TF-IDF** sí alcanza a separar parcialmente las respuestas (`QWK_avg = 0.4386` en prueba, `0.6301` en validación), pero sigue muy lejos del acuerdo humano (`0.7788` Kappa no ponderado / `0.9664` QWK en el corpus completo) y colapsa en la clase `0` (`F1 = 0.0000`) al confundir respuestas incorrectas con palabras clave del enunciado (como `"es un dictionary"`). En contrapartida, el módulo de calibración + decodificación + compuerta HITL demostró utilidad operativa real incluso en condiciones preliminares: tanto en TF-IDF como en XLM-RoBERTa, los casos retenidos por $U_{\text{ord}}$ concentran un error sustancialmente mayor (`1.8077` vs `0.6933` en TF-IDF; `1.7143` vs `1.3103` en XLM-RoBERTa), y la inferencia por lotes de `xlm-roberta-base` cumple el requisito de `< 3 min` incluso sin GPU (`60.4 s` para 250 respuestas).

Las limitaciones de este experimento preliminar son: (1) el presupuesto de **1 época** en `xlm-roberta-base` por restricción de CPU; (2) el tamaño reducido a **10 preguntas** (`322` muestras de entrenamiento); (3) el uso de un único pliegue de validación y una sola semilla en el Transformer; (4) la evaluación sobre un banco cerrado de preguntas; y (5) el uso de traducciones al español frente al idioma original. El paso siguiente inmediato es ejecutar `notebooks/prototipo_xlmr_coral_gpu.ipynb` en GPU durante **3 a 5 épocas** (y luego escalar al corpus curricular completo con 5 pliegues y múltiples semillas) para evaluar la capacidad real del *encoder* frente a la línea base TF-IDF.
