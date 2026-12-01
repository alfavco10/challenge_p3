"""
Challenge Lab P3 - Mantenimiento Predictivo Industrial
======================================================
Entrena un clasificador RandomForest multiclase (3 estados) a partir de
sensores_planta.csv y exporta el modelo entrenado como .pkl.

Uso:
    python entrenar.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# En Windows, asegura que los emojis se impriman sin errores de codificación.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
ARCHIVO_DATOS = CARPETA / "sensores_planta.csv"
ARCHIVO_MODELO = CARPETA / "modelo_mantenimiento.pkl"

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
OBJETIVO = "estado"

MIN_REGISTROS = 30          # Requisito 1 del challenge
UMBRAL_ACCURACY = 0.80      # Requisito mínimo de precisión

NOMBRES_ESTADO = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}


def cargar_datos() -> pd.DataFrame:
    """Lee el CSV, valida columnas y elimina registros nulos."""
    if not ARCHIVO_DATOS.exists():
        sys.exit(f"❌ No se encontró el archivo {ARCHIVO_DATOS.name} en {CARPETA}")

    df = pd.read_csv(ARCHIVO_DATOS)
    print(f"📄 Archivo leído: {ARCHIVO_DATOS.name}")
    print(f"   Registros originales: {len(df)}")

    columnas_faltantes = [c for c in FEATURES + [OBJETIVO] if c not in df.columns]
    if columnas_faltantes:
        sys.exit(f"❌ Faltan columnas en el CSV: {columnas_faltantes}")

    df = df.dropna()
    print(f"   Registros después de dropna(): {len(df)}")

    if len(df) < MIN_REGISTROS:
        sys.exit(
            f"❌ Se requieren al menos {MIN_REGISTROS} registros y solo hay {len(df)}. "
            "Amplía sensores_planta.csv (mínimo 2 filas nuevas por cada estado)."
        )

    return df


def entrenar(df: pd.DataFrame) -> RandomForestClassifier:
    """Divide 80/20, entrena el RandomForest y reporta la precisión."""
    X = df[FEATURES]
    y = df[OBJETIVO].astype(int)

    print("\n📊 Distribución de estados:")
    for estado, cantidad in y.value_counts().sort_index().items():
        print(f"   {estado} = {NOMBRES_ESTADO.get(int(estado), estado)}: {cantidad} registros")

    # stratify asegura que los 3 estados aparezcan en el conjunto de prueba.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n🔀 División de datos: {len(X_train)} entrenamiento / {len(X_test)} prueba")

    modelo = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    precision = accuracy_score(y_test, y_pred)

    print(f"\n🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
    print("\n📋 Reporte de clasificación:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=[NOMBRES_ESTADO[i] for i in (0, 1, 2)],
            zero_division=0,
        )
    )

    if precision < UMBRAL_ACCURACY:
        print(
            f"⚠️ ADVERTENCIA: la precisión ({precision:.2%}) es menor al mínimo "
            f"requerido ({UMBRAL_ACCURACY:.0%}). Revisa la coherencia del dataset."
        )
    else:
        print(f"✅ Requisito cumplido: Accuracy ≥ {UMBRAL_ACCURACY:.0%}")

    return modelo


def main() -> None:
    print("=" * 64)
    print("🏭 CHALLENGE LAB P3 · ENTRENAMIENTO DEL MODELO DE MANTENIMIENTO")
    print("=" * 64)

    df = cargar_datos()
    modelo = entrenar(df)

    joblib.dump(modelo, ARCHIVO_MODELO)
    print(f"\n💾 Modelo exportado correctamente: {ARCHIVO_MODELO.name}")
    print("   Siguiente paso: streamlit run app.py")

    # Prueba rápida con los 3 casos de la matriz de estrés (sin Groq).
    print("\n🧪 Verificación con los casos de la matriz de pruebas:")
    casos = [
        ("Operación Estable", [60.0, 1.5, 300, 92.0], 0),
        ("Desgaste Preventivo", [80.0, 4.5, 2000, 116.0], 1),
        ("Sobrecarga Crítica", [98.0, 8.8, 4000, 146.0], 2),
    ]
    for nombre, valores, esperado in casos:
        entrada = pd.DataFrame([dict(zip(FEATURES, valores))])
        pred = int(modelo.predict(entrada)[0])
        proba = float(max(modelo.predict_proba(entrada)[0]))
        marca = "✅" if pred == esperado else "❌"
        print(
            f"   {marca} {nombre}: predijo estado {pred} "
            f"(esperado {esperado}) · confianza {proba * 100:.1f}%"
        )


if __name__ == "__main__":
    main()
