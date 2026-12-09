import io
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Consumo de agua potable", layout="wide")
st.title("Práctica 4.2: Regresión lineal y correlación")
st.subheader("Predicción del consumo per cápita de agua potable (CPC)")
st.write("Análisis de 100 viviendas simuladas para conocer la relación entre el consumo de agua, la temperatura, la humedad, el número de personas y el consumo de agua en bidón.")
st.caption("Unidad 4 · Análisis y Exploración de Datos · Datos simulados con semilla 0.42.")

# PASO 1: Simulación de datos relacionales en DuckDB
# Se conservan los rangos y la ecuación descrita en el material.
# Se reutilizan las variables de cada vivienda al calcular el CPC.
@st.cache_data
def generar_datos():
    with duckdb.connect(database=":memory:") as con:
        con.execute("SET threads = 1;")
        con.execute("SELECT setseed(0.42);")
        con.execute("""
            CREATE TABLE telemetria_agua AS
            WITH datos AS MATERIALIZED (
                SELECT residencia_id,
                    ROUND(18 + random() * 14, 2) AS temperatura_max,
                    ROUND(50 + random() * 40, 2) AS humedad_max,
                    ROUND(3 + random() * 4, 0) AS personas_familia,
                    ROUND(0.2 + random() * 1.8, 2) AS consumo_bidon_pc,
                    random() * 6.0 - 3.0 AS error_simulado
                FROM generate_series(1, 100) AS t(residencia_id)
            )
            SELECT residencia_id, temperatura_max, humedad_max,
                personas_familia, consumo_bidon_pc,
                ROUND(94.0 + 2.5 * temperatura_max
                    - 0.8 * humedad_max - 5.2 * personas_familia
                    + 15.0 * consumo_bidon_pc + error_simulado, 2) AS cpc_consumo
            FROM datos;
        """)
        return con.execute("SELECT * FROM telemetria_agua ORDER BY residencia_id").df()


def analizar(df):
    # PASO 2: Matriz de correlación de Pearson
    matriz = df.drop(columns=["residencia_id"]).corr(method="pearson")

    # PASO 3: Regresión lineal múltiple (OLS)
    X = df[["temperatura_max", "humedad_max", "personas_familia", "consumo_bidon_pc"]]
    Y = df["cpc_consumo"]
    modelo_ols = sm.OLS(Y, sm.add_constant(X)).fit()
    anova = pd.DataFrame({
        "Fuente": ["Regresión", "Residuos", "Total"],
        "Suma de cuadrados": [modelo_ols.ess, modelo_ols.ssr, modelo_ols.centered_tss],
        "GL": [modelo_ols.df_model, modelo_ols.df_resid, len(Y)-1],
        "Cuadrado medio": [modelo_ols.mse_model, modelo_ols.mse_resid, np.nan],
        "F": [modelo_ols.fvalue, np.nan, np.nan],
        "Valor p": [modelo_ols.f_pvalue, np.nan, np.nan],
    })

    # PASO 4: Diagnóstico de residuos
    residuos = modelo_ols.resid
    stat_sw, p_sw = stats.shapiro(residuos)
    dw = durbin_watson(residuos)

    # PASO 5: Evaluación con scikit-learn (sobre la misma muestra)
    modelo_sk = LinearRegression()
    modelo_sk.fit(X, Y)
    y_pred = modelo_sk.predict(X)
    r2 = r2_score(Y, y_pred)
    rmse = np.sqrt(mean_squared_error(Y, y_pred))
    nombres = ["Temp", "Humedad", "Personas", "Bidón"]
    ecuacion = f"CPC = {modelo_sk.intercept_:.2f}" + "".join(
        f" {coef:+.2f} × {nombre}" for coef, nombre in zip(modelo_sk.coef_, nombres)
    )
    return matriz, modelo_ols, anova, residuos, stat_sw, p_sw, dw, Y, y_pred, r2, rmse, ecuacion


def crear_graficas(df, matriz, residuos, Y, y_pred, r2):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    fig.suptitle("Panel de diagnóstico: Regresión lineal múltiple", fontsize=17, fontweight="bold")

    # 1. Mapa de calor de Pearson
    sns.heatmap(matriz, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0, 0])
    axes[0, 0].set_title("1. Matriz de correlación de Pearson")
    axes[0, 0].tick_params(axis="x", rotation=35)
    axes[0, 0].tick_params(axis="y", rotation=0)

    # 2. Humedad vs. consumo
    sns.regplot(data=df, x="humedad_max", y="cpc_consumo", ci=None, ax=axes[0, 1], line_kws={"color": "red"})
    axes[0, 1].set_title("2. Humedad máxima vs. consumo")
    axes[0, 1].set(xlabel="Humedad máxima (%)", ylabel="CPC (L/hab-día)")

    # 3. Valores reales vs. predichos
    axes[1, 0].scatter(y_pred, Y, alpha=0.7)
    minimo = min(Y.min(), y_pred.min())
    maximo = max(Y.max(), y_pred.max())
    axes[1, 0].plot([minimo, maximo], [minimo, maximo], "r--")
    axes[1, 0].set_title(f"3. Reales vs. predichos (R² = {r2:.2%})")
    axes[1, 0].set(xlabel="CPC predicho", ylabel="CPC observado (simulado)")

    # 4. Residuos vs. ajustados
    axes[1, 1].scatter(y_pred, residuos, alpha=0.7)
    axes[1, 1].axhline(0, color="red", linestyle="--")
    axes[1, 1].set_title("4. Residuos vs. valores ajustados")
    axes[1, 1].set(xlabel="Valores predichos", ylabel="Residuos")

    # 5. Gráfico Q-Q normal
    sm.qqplot(residuos, line="45", fit=True, ax=axes[2, 0])
    axes[2, 0].set_title("5. Gráfico Q-Q normal de residuos")
    axes[2, 1].axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


df_agua = generar_datos()
(matriz, modelo_ols, anova, residuos, stat_sw, p_sw, dw, Y, y_pred, r2, rmse, ecuacion) = analizar(df_agua)
correlaciones = matriz["cpc_consumo"].drop("cpc_consumo")
mayor = correlaciones.abs().idxmax()
normalidad = "No se rechaza la normalidad de los residuos." if p_sw > 0.05 else "Se rechaza la normalidad de los residuos al nivel del 5 %."
independencia = "El valor está cerca de 2; no se aprecia autocorrelación fuerte de primer orden según la regla orientativa." if 1.5 <= dw <= 2.5 else "El valor queda fuera del rango orientativo 1.5–2.5; conviene revisar la autocorrelación."

c1, c2, c3 = st.columns(3)
c1.metric("Viviendas simuladas", len(df_agua))
c2.metric("Coeficiente R²", f"{r2:.2%}")
c3.metric("RMSE (L/hab-día)", f"{rmse:.2f}")

st.header("Paso 1. Simulación de datos en DuckDB")
st.write("Primeros cinco registros de la tabla telemetria_agua.")
st.dataframe(df_agua.head(), use_container_width=True)
with st.expander("Ver los 100 registros"):
    st.dataframe(df_agua, use_container_width=True)

st.header("Paso 2. Matriz de correlación de Pearson")
st.dataframe(matriz.round(4), use_container_width=True)
st.write("Correlación de cada variable con el consumo:")
st.dataframe(correlaciones.round(4).to_frame("Correlación con CPC"), use_container_width=True)
st.write(f"La relación lineal individual de mayor magnitud es {mayor}, con r = {correlaciones[mayor]:.4f}.")

st.header("Paso 3. Regresión lineal múltiple (OLS)")
st.text(modelo_ols.summary().as_text())
st.write("Tabla ANOVA del modelo:")
st.dataframe(anova, use_container_width=True, hide_index=True)

st.header("Paso 4. Diagnóstico de residuos y supuestos")
st.write(f"**Shapiro-Wilk:** estadístico = {stat_sw:.4f}; valor p = {p_sw:.4f}. {normalidad}")
st.write(f"**Durbin-Watson:** {dw:.4f}. {independencia}")

st.header("Paso 5. Evaluación del modelo")
st.write(f"**R²:** {r2:.2%}. **RMSE:** {rmse:.4f} L/hab-día.")
st.code(ecuacion, language=None)
st.caption("Las métricas corresponden a los mismos datos utilizados para ajustar el modelo; no son una validación con datos nuevos.")

st.header("Gráficas de resultados")
fig = crear_graficas(df_agua, matriz, residuos, Y, y_pred, r2)
st.pyplot(fig)
imagen = io.BytesIO()
fig.savefig(imagen, format="png", dpi=150, bbox_inches="tight")
plt.close(fig)

st.header("Conclusión")
st.write(f"En esta simulación el modelo explica aproximadamente el {r2:.2%} de la variación del consumo de agua de las viviendas. La regresión permite analizar la relación entre el consumo y las cuatro variables estudiadas. Los resultados corresponden a datos simulados, por lo que no demuestran el mismo desempeño en viviendas reales.")

# Registro de resultados generado a partir de los cálculos, no de la captura.
log = "\n\n".join([
    "PRÁCTICA 4.2: REGRESIÓN LINEAL Y CORRELACIÓN\nDatos simulados; DuckDB setseed(0.42).",
    "PASO 1: PRIMEROS 5 REGISTROS\n" + df_agua.head().to_string(),
    "PASO 2: MATRIZ DE CORRELACIÓN DE PEARSON\n" + matriz.round(4).to_string() + "\n\nCorrelaciones con CPC:\n" + correlaciones.round(4).to_string(),
    "PASO 3: RESUMEN DEL MODELO OLS\n" + modelo_ols.summary().as_text() + "\n\nANOVA:\n" + anova.to_string(index=False),
    f"PASO 4: DIAGNÓSTICO DE RESIDUOS\nShapiro-Wilk: {stat_sw:.4f}; p = {p_sw:.4f}\n{normalidad}\nDurbin-Watson: {dw:.4f}\n{independencia}",
    f"PASO 5: EVALUACIÓN DEL MODELO\nR²: {r2:.2%}\nRMSE: {rmse:.4f} L/hab-día\n{ecuacion}\nMétricas de ajuste sobre la misma muestra.",
]) + "\n"
st.download_button("Descargar resultados (.log)", log.encode("utf-8"), file_name="resultados_practica_4_2.log", mime="text/plain")
st.download_button("Descargar gráficas (.png)", imagen.getvalue(), file_name="graficas_practica_4_2.png", mime="image/png")
