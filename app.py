"""
Challenge Lab P3 - Mantenimiento Predictivo Industrial
======================================================
Dashboard Streamlit que:
  1. Carga el modelo RandomForest exportado (modelo_mantenimiento.pkl).
  2. Recibe 4 lecturas de sensores desde la barra lateral.
  3. Muestra el diagnóstico multiclase y las probabilidades.
  4. Genera un dictamen / Orden de Trabajo con la API de Groq.

Importante: la app NO lee sensores_planta.csv, por lo que sigue funcionando
aunque el CSV se renombre o se elimine (Caso de prueba 4).

Uso:
    streamlit run app.py
"""

import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mantenimiento Predictivo | ISOF CLASS",
    page_icon="🏭",
    layout="wide",
)

RUTA_MODELO = "modelo_mantenimiento.pkl"

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
ETIQUETAS = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}

# Texto que trae el archivo de ejemplo; si sigue presente, no se llama a Groq.
MARCADOR_PLACEHOLDER = "TU_CLAVE"

SYSTEM_PROMPT = """Eres el Jefe de Mantenimiento Industrial de una planta de manufactura
automatizada. Recibes el diagnóstico de un modelo de Machine Learning (RandomForest)
calculado a partir de cuatro sensores: temperatura (°C), vibración (mm/s), horas de
operación y presión (PSI).

Reglas obligatorias de respuesta:
1. Si el estado diagnosticado es 0 (Operación Normal): entrega SOLO un dictamen breve
   de monitoreo preventivo (máximo 4 líneas). No generes orden de trabajo.
2. Si el estado es 1 (Mantenimiento Preventivo) o 2 (Fallo Crítico): genera una Orden
   de Trabajo en Markdown con esta estructura exacta:
   - **Folio:** usa el folio entregado en el mensaje; no inventes otro.
   - **Diagnóstico:** explica el estado y relaciónalo con las lecturas recibidas.
   - **Acciones Técnicas:** exactamente 3 acciones numeradas, concretas y ejecutables.
   - **Equipo de Seguridad (EPP):** lista el equipo de protección personal requerido.
   Para el estado 2 agrega de forma explícita el protocolo de paro inmediato y el
   bloqueo/etiquetado (LOTO).
3. Usa español técnico, sé conciso y no inventes lecturas distintas a las recibidas.
"""


# ---------------------------------------------------------------------------
# Carga del modelo (solo depende del .pkl)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo de Machine Learning...")
def cargar_modelo(ruta: str):
    return joblib.load(ruta)


try:
    modelo = cargar_modelo(RUTA_MODELO)
except FileNotFoundError:
    st.error(
        "❌ No se encontró `modelo_mantenimiento.pkl`. "
        "Ejecuta primero `python entrenar.py` en la carpeta del proyecto."
    )
    st.stop()
except Exception as exc:  # noqa: BLE001 - se muestra el error real al usuario
    st.error(f"❌ No fue posible cargar el modelo: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Seguridad: lectura de la API Key con try/except
# ---------------------------------------------------------------------------
def leer_api_key() -> str:
    try:
        clave = st.secrets["GROQ_API_KEY"]
    except Exception:
        clave = ""
    if not clave:
        clave = os.getenv("GROQ_API_KEY", "")
    return str(clave).strip()


API_KEY = leer_api_key()
API_CONFIGURADA = bool(API_KEY) and MARCADOR_PLACEHOLDER not in API_KEY.upper()


# ---------------------------------------------------------------------------
# Integración con Groq
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def crear_cliente_groq(api_key: str) -> Groq:
    return Groq(api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelo_chat(api_key: str) -> str:
    """Detecta dinámicamente un modelo de chat activo para evitar errores 404."""
    cliente = crear_cliente_groq(api_key)
    modelos_activos = [
        m.id
        for m in cliente.models.list().data
        if not any(
            x in m.id.lower()
            for x in ["whisper", "guard", "tts", "playai", "embed"]
        )
    ]
    if not modelos_activos:
        raise RuntimeError("La cuenta de Groq no tiene modelos de chat activos.")
    return next(
        (m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0]
    )


def construir_prompt(
    folio: str,
    estado: int,
    etiqueta: str,
    confianza: float,
    temperatura: float,
    vibracion: float,
    horas: float,
    presion: float,
) -> str:
    return f"""Folio asignado: {folio}

Lecturas actuales de la línea de producción:
- Temperatura: {temperatura:.1f} °C
- Vibración: {vibracion:.1f} mm/s
- Horas de operación: {horas:.0f} h
- Presión: {presion:.1f} PSI

Diagnóstico del modelo RandomForest:
- Estado: {estado} ({etiqueta})
- Confianza del modelo: {confianza * 100:.1f}%

Genera el documento correspondiente según tus reglas."""


def llamar_groq(api_key: str, modelo_chat: str, prompt: str) -> str:
    cliente = crear_cliente_groq(api_key)
    respuesta = cliente.chat.completions.create(
        model=modelo_chat,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1200,
    )
    contenido = (respuesta.choices[0].message.content or "").strip()
    if not contenido:
        raise RuntimeError("Groq devolvió una respuesta vacía.")
    return contenido


def documento_de_respaldo(
    folio: str,
    estado: int,
    etiqueta: str,
    confianza: float,
    temperatura: float,
    vibracion: float,
    horas: float,
    presion: float,
) -> str:
    """Documento local que garantiza que la app nunca se quede sin respuesta."""
    lecturas = (
        f"Temperatura {temperatura:.1f} °C · Vibración {vibracion:.1f} mm/s · "
        f"{horas:.0f} h de operación · Presión {presion:.1f} PSI"
    )

    if estado == 0:
        return (
            f"### ✅ Dictamen de monitoreo preventivo\n"
            f"**{etiqueta}** con {confianza * 100:.1f}% de confianza. "
            f"Lecturas: {lecturas}. Mantener el plan de inspección rutinario y "
            f"vigilar la tendencia de la vibración en los próximos ciclos."
        )

    if estado == 1:
        return f"""### 🛠️ Orden de Trabajo — Mantenimiento Preventivo
- **Folio:** {folio}
- **Diagnóstico:** Estado 1 · {etiqueta} ({confianza * 100:.1f}% de confianza). {lecturas}. Se detecta desgaste moderado que exige una revisión programada antes de escalar a fallo.
- **Acciones Técnicas:**
  1. Inspeccionar rodamientos y alineación del eje; registrar holguras y sustituir componentes con desgaste visible.
  2. Revisar y ajustar el sistema de lubricación, así como la tensión de correas.
  3. Programar la intervención en el siguiente cambio de turno y validar la vibración después del ajuste.
- **Equipo de Seguridad (EPP):** casco, guantes anticorte, gafas de seguridad, calzado de seguridad y protección auditiva.
"""

    return f"""### 🚨 Orden de Trabajo — Fallo Crítico
- **Folio:** {folio}
- **Diagnóstico:** Estado 2 · {etiqueta} ({confianza * 100:.1f}% de confianza). {lecturas}. Riesgo inminente de avería; se requiere paro inmediato de la línea.
- **Acciones Técnicas:**
  1. Ejecutar el paro inmediato y aplicar bloqueo/etiquetado (LOTO) antes de intervenir el equipo.
  2. Inspeccionar rodamientos, acoplamientos y presión del circuito; reemplazar los componentes dañados.
  3. Realizar prueba en vacío, validar temperatura y vibración, y liberar la línea solo con autorización del supervisor.
- **Equipo de Seguridad (EPP):** casco, guantes anticorte, gafas de seguridad, calzado de seguridad, protección auditiva y arnés si se requiere trabajo en altura.
"""


def generar_documento(
    clave: str,
    estado: int,
    etiqueta: str,
    confianza: float,
    temperatura: float,
    vibracion: float,
    horas: float,
    presion: float,
):
    """Devuelve (texto, fuente, error). Cachea el resultado por combinación de entrada."""
    cache = st.session_state.setdefault("documentos", {})
    if clave in cache:
        return cache[clave]

    folio = f"OT-{estado}-{datetime.now():%Y%m%d-%H%M%S}"

    if not API_CONFIGURADA:
        resultado = (
            documento_de_respaldo(
                folio, estado, etiqueta, confianza, temperatura, vibracion, horas, presion
            ),
            "respaldo local (sin API Key)",
            None,
        )
    else:
        try:
            modelo_chat = detectar_modelo_chat(API_KEY)
            prompt = construir_prompt(
                folio, estado, etiqueta, confianza, temperatura, vibracion, horas, presion
            )
            texto = llamar_groq(API_KEY, modelo_chat, prompt)
            resultado = (texto, f"Groq · {modelo_chat}", None)
        except Exception as exc:  # clave inválida, rate limit, red, etc.
            resultado = (
                documento_de_respaldo(
                    folio, estado, etiqueta, confianza, temperatura, vibracion, horas, presion
                ),
                "respaldo local (error de API)",
                str(exc),
            )

    cache[clave] = resultado
    return resultado


# ---------------------------------------------------------------------------
# Barra lateral: controles de sensores y casos de prueba
# ---------------------------------------------------------------------------
def aplicar_caso(temperatura: float, vibracion: float, horas: int, presion: float):
    """Callback: actualiza los sliders antes de que se vuelvan a dibujar."""
    st.session_state["temperatura_c"] = temperatura
    st.session_state["vibracion_mms"] = vibracion
    st.session_state["horas_operacion"] = horas
    st.session_state["presion_psi"] = presion


st.sidebar.header("🎛️ Lecturas de sensores")
st.sidebar.caption("Ajusta los valores o carga un caso de la matriz de pruebas:")

st.sidebar.button(
    "🟢 Caso 1 · Operación estable",
    on_click=aplicar_caso,
    args=(60.0, 1.5, 300, 92.0),
    use_container_width=True,
)
st.sidebar.button(
    "🟡 Caso 2 · Desgaste preventivo",
    on_click=aplicar_caso,
    args=(80.0, 4.5, 2000, 116.0),
    use_container_width=True,
)
st.sidebar.button(
    "🔴 Caso 3 · Sobrecarga crítica",
    on_click=aplicar_caso,
    args=(98.0, 8.8, 4000, 146.0),
    use_container_width=True,
)
st.sidebar.divider()

temperatura = st.sidebar.slider(
    "Temperatura (°C)", 40.0, 110.0, 60.0, 0.5, key="temperatura_c"
)
vibracion = st.sidebar.slider(
    "Vibración (mm/s)", 0.0, 12.0, 1.5, 0.1, key="vibracion_mms"
)
horas = st.sidebar.slider(
    "Horas de operación", 0, 5000, 300, 50, key="horas_operacion"
)
presion = st.sidebar.slider(
    "Presión (PSI)", 80.0, 160.0, 92.0, 0.5, key="presion_psi"
)

st.sidebar.divider()
st.sidebar.caption("**Estado del sistema**")
st.sidebar.caption("Modelo: RandomForestClassifier · 3 clases")
if API_CONFIGURADA:
    st.sidebar.success("Groq API configurada ✅")
else:
    st.sidebar.info(
        "Groq API sin configurar. Agrega `GROQ_API_KEY` en "
        "`.streamlit/secrets.toml` para generar documentos con IA."
    )


# ---------------------------------------------------------------------------
# Cuerpo principal
# ---------------------------------------------------------------------------
st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.caption("Challenge Lab P3 · RandomForestClassifier + Groq API · ISOF CLASS")

# Inferencia del modelo
entrada = pd.DataFrame(
    [
        {
            "temperatura_c": temperatura,
            "vibracion_mms": vibracion,
            "horas_operacion": horas,
            "presion_psi": presion,
        }
    ]
)[FEATURES]

estado = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
mapa_probabilidades = {
    int(clase): float(prob)
    for clase, prob in zip(modelo.classes_, probabilidades)
}
confianza = mapa_probabilidades.get(estado, 0.0)
etiqueta = ETIQUETAS.get(estado, f"Estado {estado}")

# Tarjetas visuales en 4 columnas
st.subheader("📊 Lecturas actuales")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura:.1f} °C")
col2.metric("Vibración", f"{vibracion:.1f} mm/s")
col3.metric("Operación", f"{horas:.0f} hrs")
col4.metric("Presión", f"{presion:.1f} PSI")

# Alerta diferenciada por estado
st.subheader("🩺 Diagnóstico del modelo")
if estado == 0:
    st.success(
        f"🟢 **Estado 0 · {etiqueta}** — Probabilidad: {confianza * 100:.1f}%"
    )
elif estado == 1:
    st.warning(
        f"🟡 **Estado 1 · {etiqueta}** — Probabilidad: {confianza * 100:.1f}%"
    )
else:
    st.error(
        f"🔴 **Estado 2 · {etiqueta}** — Probabilidad: {confianza * 100:.1f}%"
    )

# Probabilidades de las 3 clases
st.markdown("**Probabilidades por estado**")
for clase in sorted(mapa_probabilidades):
    probabilidad = min(max(mapa_probabilidades[clase], 0.0), 1.0)
    st.progress(
        probabilidad,
        text=(
            f"Estado {clase} · {ETIQUETAS.get(clase, clase)}: "
            f"{probabilidad * 100:.1f}%"
        ),
    )

# Documento generado con Groq (o respaldo local)
st.subheader("📄 Documento de mantenimiento")
clave_documento = (
    f"{estado}|{temperatura:.1f}|{vibracion:.1f}|{horas:.0f}|{presion:.1f}"
)
texto, fuente, error = generar_documento(
    clave_documento,
    estado,
    etiqueta,
    confianza,
    temperatura,
    vibracion,
    horas,
    presion,
)

if error:
    st.warning(
        "⚠️ No fue posible conectar con Groq "
        f"({error}). Se muestra un documento de respaldo local; "
        "el diagnóstico de Machine Learning no se ve afectado."
    )
elif fuente.startswith("respaldo local"):
    st.info(
        "ℹ️ Configura `GROQ_API_KEY` en `.streamlit/secrets.toml` para generar "
        "el documento con IA. Mientras tanto se muestra el formato de respaldo."
    )

st.markdown(texto)
st.caption(f"Fuente del documento: {fuente}")

boton_col, descarga_col = st.columns(2)
with boton_col:
    if st.button("🔄 Regenerar documento con IA", use_container_width=True):
        st.session_state.get("documentos", {}).pop(clave_documento, None)
        st.rerun()
with descarga_col:
    st.download_button(
        "⬇️ Descargar documento (.md)",
        data=texto,
        file_name=f"orden_trabajo_estado_{estado}.md",
        mime="text/markdown",
        use_container_width=True,
    )
