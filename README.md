# 🏭 Challenge Lab P3 — Mantenimiento Predictivo Industrial + Groq API

**Repositorio:** <https://github.com/alfavco10/challenge_p3>

Solución completa del laboratorio **ISOF CLASS**: clasificación de estado de maquinaria
con Machine Learning (RandomForest) y generación automática de Órdenes de Trabajo con
IA Generativa (Groq).

## 📁 Estructura del proyecto

```
CHALLENGE_P3/
├── sensores_planta.csv            # 30 registros (24 base + 6 nuevos, 10 por estado)
├── entrenar.py                    # Entrena el RandomForest y exporta el .pkl
├── modelo_mantenimiento.pkl       # Modelo entrenado (se genera al ejecutar entrenar.py)
├── app.py                         # Dashboard Streamlit + integración Groq
├── requirements.txt               # Dependencias para local y Streamlit Cloud
├── .gitignore                     # Excluye secrets.toml del repositorio
├── .streamlit/
│   ├── secrets.toml               # 🔒 TU API KEY (ignorado por git)
│   └── secrets.toml.example       # Plantilla pública
└── README.md
```

## ✅ Requisitos cubiertos

| Requisito | Dónde se cumple |
|---|---|
| CSV con ≥ 30 registros, sin comillas | `sensores_planta.csv` (30 filas, 10 por estado) |
| Limpieza con `dropna()` | `entrenar.py` → `cargar_datos()` |
| Split 80/20 + `RandomForestClassifier` | `entrenar.py` → `entrenar()` |
| `accuracy_score` ≥ 0.80 impreso en consola | `entrenar.py` |
| Exportar `modelo_mantenimiento.pkl` con `joblib` | `entrenar.py` |
| Cargar el `.pkl` con `@st.cache_resource` | `app.py` |
| 4 controles en `st.sidebar` | `app.py` |
| 4 `st.metric` en columnas | `app.py` |
| `st.success` / `st.warning` / `st.error` + `predict_proba()` | `app.py` |
| Detección dinámica de modelo Groq con `client.models.list()` | `app.py` → `detectar_modelo_chat()` |
| System Prompt como Jefe de Mantenimiento | `app.py` → `SYSTEM_PROMPT` |
| Dictamen (estado 0) y Orden de Trabajo Markdown (1 y 2) | `app.py` |
| API Key con `st.secrets` + `try/except` | `app.py` → `leer_api_key()` |
| `.gitignore` para `secrets.toml` | `.gitignore` |
| Resiliencia sin CSV y sin API | La app solo lee el `.pkl`; hay respaldo local |

## 🚀 Ejecución local

```powershell
# 1) (Opcional) crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Instalar dependencias
python -m pip install -r requirements.txt

# 3) Entrenar el modelo
python entrenar.py

# 4) Ejecutar la app
streamlit run app.py
```

## 🔑 Configurar la API Key de Groq

1. Crea una clave gratuita en <https://console.groq.com/keys>.
2. Abre `.streamlit/secrets.toml` y reemplaza el valor:

```toml
GROQ_API_KEY = "gsk_tu_clave_real_aqui"
```

3. Guarda y recarga la app (o pulsa `R` en la terminal de Streamlit).

Sin clave, la app sigue funcionando y muestra un documento de respaldo local.

## 🧪 Casos de prueba (matriz de estrés)

| # | Caso | Entradas | Resultado esperado |
|---|---|---|---|
| 1 | Operación estable | 60 °C · 1.5 · 300 h · 92 PSI | Banner verde + estado 0 + dictamen |
| 2 | Desgaste preventivo | 80 °C · 4.5 · 2000 h · 116 PSI | Banner amarillo + Orden preventiva |
| 3 | Sobrecarga crítica | 98 °C · 8.8 · 4000 h · 146 PSI | Banner rojo + Orden urgente + LOTO/EPP |
| 4 | Desacoplamiento | Renombrar `sensores_planta.csv` | La app sigue funcionando (solo usa `.pkl`) |
| 5 | Resiliencia de API | Clave inválida o rate limit | Captura la excepción y muestra el diagnóstico ML |

La barra lateral incluye botones para cargar los casos 1, 2 y 3 con un clic.

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube el proyecto a GitHub (el `.pkl` y el `.csv` también).
2. Entra a <https://share.streamlit.io> e inicia sesión con GitHub.
3. **New app** → selecciona repositorio, rama `main` y archivo `app.py`.
4. En **Advanced settings → Secrets**, pega:

```toml
GROQ_API_KEY = "gsk_tu_clave_real_aqui"
```

5. **Deploy** y copia la URL pública.

## 📦 Evidencias para la plataforma

- [ ] URL pública de Streamlit Community Cloud.
- [ ] Enlace al repositorio de GitHub.
- [ ] Captura de la terminal con el `Accuracy` de `entrenar.py`.
- [ ] Captura de una Orden de Trabajo generada en la app.

## 🛠️ Notas

- El proyecto debe vivir en una carpeta local (no OneDrive) para evitar bloqueos del `.pkl`.
- `secrets.toml` está ignorado por git; en la nube la clave se configura en el panel de Streamlit.
- El modelo se entrena con `random_state=42` y `stratify=y` para que la evaluación sea reproducible.
