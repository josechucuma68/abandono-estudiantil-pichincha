
import base64
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from shapely.geometry import shape, mapping

st.set_page_config(
    page_title="Predicción del abandono estudiantil | UIDE",
    layout="wide",
    initial_sidebar_state="collapsed"
)

RUTA = Path(__file__).resolve().parent

MODELOS = {
    "Hurdle Model": "Pred_Hurdle_Model",
    "SVR": "Pred_SVR",
    "Random Forest": "Pred_Random_Forest"
}

COLORES = {
    "Hurdle Model": "#38BDF8",
    "SVR": "#4ADE80",
    "Random Forest": "#FB923C"
}

NIVELES = ["Sin abandono estimado", "Bajo", "Moderado", "Elevado"]

COLORES_NIVELES = dict(zip(
    NIVELES, ["#94A3B8", "#4ADE80", "#FACC15", "#FB7185"]
))

COLORES_SEXO = {
    "Hombres": "#38BDF8",
    "Mujeres": "#E879B7"
}

COLORES_NACIONALIDAD = {
    "Ecuatorianos": "#2DD4BF",
    "Extranjeros": "#FACC15"
}

FONDO = "#0B1220"
PANEL = "#162235"
BORDE = "#30425B"
TEXTO = "#F1F5F9"

# Carga y validación de datos

@st.cache_data
def cargar_datos(archivo, version):
    return pd.read_csv(
        archivo,
        dtype={
            "AMIE": str,
            "Cod_Canton": str,
            "Cod_Parroquia": str
        }
    )

ruta_datos = RUTA / "predicciones_2024_2025.csv"

if not ruta_datos.exists():
    st.error("No se encuentra el conjunto de predicciones.")
    st.stop()

datos = cargar_datos(
    str(ruta_datos),
    ruta_datos.stat().st_mtime_ns
)

columnas_originales = datos.columns.tolist()

columnas_requeridas = [
    "AMIE", "Periodo", "Cod_Canton", "Canton",
    "Cod_Parroquia", "Parroquia", "Area", "Sostenimiento",
    "Total_Estudiantes", "Total_Docentes",
    "Estudiantes_Hombres", "Estudiantes_Mujeres",
    "Estudiantes_Ecuatorianos", "Estudiantes_Extranjeros",
    "Docentes_Hombres", "Docentes_Mujeres",
    *MODELOS.values()
]

faltantes = set(columnas_requeridas) - set(datos.columns)

if faltantes:
    st.error(f"Columnas faltantes: {sorted(faltantes)}")
    st.stop()

if (
    datos.empty
    or not datos.AMIE.is_unique
    or datos[columnas_requeridas].isna().any().any()
    or not datos[list(MODELOS.values())].apply(
        lambda x: x.between(0, 100)
    ).all().all()
):
    st.error("El conjunto de datos no supera la validación.")
    st.stop()

datos["Canton"] = datos["Canton"].replace({
    "Distrito Metropolitano De Quito":
    "Distrito Metropolitano de Quito"
})

cantones = (
    datos.drop_duplicates("Cod_Canton")
    .set_index("Cod_Canton")["Canton"].to_dict()
)

parroquias = (
    datos.drop_duplicates("Cod_Parroquia")
    .set_index("Cod_Parroquia")["Parroquia"].to_dict()
)

frecuencias = pd.Series(parroquias).value_counts()

etiquetas_parroquias = {
    codigo: f"{nombre} ({codigo})"
    if frecuencias[nombre] > 1 else nombre
    for codigo, nombre in parroquias.items()
}

datos["Parroquia_Consulta"] = (
    datos["Cod_Parroquia"].map(etiquetas_parroquias)
)

# Identidad visual

st.markdown("""
<style>
.block-container {
    max-width: 1800px;
    padding: 2.5rem 1.6rem 1rem;
}
[data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}
.encabezado {
    display: flex;
    align-items: center;
    gap: 20px;
    background: linear-gradient(110deg,#142840,#1A3854);
    border: 1px solid #30425B;
    border-radius: 12px;
    padding: 15px 20px;
    box-sizing: border-box;
}
.encabezado h1 {
    color: #F8FAFC;
    font-size: clamp(16px,1.45vw,23px);
    line-height: 1.35;
    padding: 0;
    margin: 0;
}
.encabezado p {
    color: #B5C4D7;
    font-size: 12px;
    margin: 6px 0 0;
}
.logo-uide {
    width: 120px;
    max-height: 65px;
    object-fit: contain;
}
.logo-contenedor {
    background: white;
    border-radius: 7px;
    padding: 8px;
    flex-shrink: 0;
}
.marca-texto {
    color: white;
    font-size: 18px;
    font-weight: 700;
    padding-right: 18px;
    border-right: 1px solid #64748B;
}
.seccion {
    color: #E2E8F0;
    font-size: 15px;
    font-weight: 700;
    padding: 4px 0 7px;
    border-bottom: 1px solid #30425B;
    margin-bottom: 4px;
}
.panel {
    background: #162235;
    color: #F1F5F9;
    border: 1px solid #30425B;
    border-radius: 10px;
    padding: 12px 14px;
    box-sizing: border-box;
    min-width: 0;
    overflow-wrap: anywhere;
}
.panel-titulo {
    color: #7DD3FC;
    font-size: 13px;
    font-weight: 650;
    margin-bottom: 4px;
}
.panel-valor {
    font-size: 25px;
    font-weight: 700;
    line-height: 1.4;
    color: #F8FAFC;
}
.panel-detalle {
    color: #B5C4D7;
    font-size: 12px;
    line-height: 1.6;
}
.fila-demografica {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px 8px;
    font-size: 11px;
    padding: 3px 0;
    color: #E2E8F0;
}
.panel svg {
    vertical-align: middle;
    margin-right: 5px;
}
.panel-stack {
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.modelo-stack {
    display: flex;
    flex-direction: column;
    gap: 16px;
}
.modelo-card {
    background: #162235;
    border: 1px solid #30425B;
    border-radius: 10px;
    padding: 13px 15px;
    box-sizing: border-box;
    min-width: 0;
    overflow-wrap: anywhere;
}
.modelo-titulo {
    font-size: 14px;
    font-weight: 700;
    margin: 0 0 5px;
}
.modelo-valor {
    font-size: 28px;
    font-weight: 750;
    color: #F8FAFC;
    line-height: 1.4;
}
.modelo-detalle {
    color: #B5C4D7;
    font-size: 12px;
    line-height: 1.6;
}
.modelo-elevado {
    margin-top: 8px;
    padding-top: 7px;
    border-top: 1px solid #30425B;
    color: #E2E8F0;
    font-size: 12px;
}
.lectura {
    background: linear-gradient(110deg,#302711,#25303C);
    border: 1px solid #B88A32;
    border-left: 5px solid #FACC15;
    border-radius: 10px;
    padding: 15px 18px;
    color: #FFF5DB;
    box-sizing: border-box;
    font-size: 14px;
    line-height: 1.6;
}
.lectura-titulo {
    display: flex;
    align-items: center;
    gap: 9px;
    color: #FDE68A;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 7px;
}
.lectura p {
    color: #FFF5DB;
    margin: 0;
}
.cero {
    background: #162235;
    border: 1px solid #30425B;
    border-radius: 10px;
    padding: 25px 14px;
    min-height: 240px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: center;
    text-align: center;
    color: #B5C4D7;
}
.cero strong {
    color: #F8FAFC;
    font-size: 27px;
}
@media(max-width: 900px) {
    .encabezado {
        flex-wrap: wrap;
    }
    .modelo-valor {
        font-size: 23px;
    }
}
</style>
""", unsafe_allow_html=True)

logo = RUTA / "logo_uide.png"

if logo.exists():
    imagen_logo = base64.b64encode(
        logo.read_bytes()
    ).decode()

    marca = (
        '<div class="logo-contenedor">'
        f'<img class="logo-uide" alt="Logo oficial UIDE" '
        f'src="data:image/png;base64,{imagen_logo}"></div>'
    )
else:
    marca = '<div class="marca-texto">UIDE</div>'

st.markdown(f"""
<div class="encabezado">
{marca}
<div>
<h1>PREDICCIÓN DEL ABANDONO ESTUDIANTIL EN INSTITUCIONES EDUCATIVAS DE PICHINCHA MEDIANTE TÉCNICAS DE MACHINE LEARNING</h1>
<p>Universidad Internacional del Ecuador · Trabajo de Fin de Máster · Período lectivo 2024-2025</p>
</div>
</div>
""", unsafe_allow_html=True)

# Iconografía vectorial

ICONOS = {
    "school": '<path d="M3 21h18M5 21V9l7-5 7 5v12M9 21v-6h6v6M9 11h.01M15 11h.01M12 4V2"/>',
    "boy": '<circle cx="12" cy="5" r="3"/><path d="M7 11h10l1 6h-4v5m-4 0v-5H6z"/>',
    "girl": '<circle cx="12" cy="5" r="3"/><path d="M9 10h6l4 8H5zM10 18v4m4-4v4"/>',
    "teacher": '<circle cx="7" cy="5" r="3"/><path d="M2 21v-8a5 5 0 0 1 10 0v8M13 4h9v12h-8M10 14l6-4"/>',
    "users": '<circle cx="8" cy="6" r="3"/><circle cx="17" cy="7" r="3"/><path d="M2 21v-5a6 6 0 0 1 12 0v5M16 12a6 6 0 0 1 6 6v3"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
    "search": '<circle cx="10" cy="10" r="6.5"/><path d="M15 15l6 6"/>',
    "chart": '<path d="M3 3v18h18M7 16v-5m5 5V7m5 9V4"/>',
    "flag": '<rect x="1" y="4" width="22" height="16" fill="#FCD116" stroke="none"/><rect x="1" y="12" width="22" height="4" fill="#003893" stroke="none"/><rect x="1" y="16" width="22" height="4" fill="#CE1126" stroke="none"/>'
}

def icono(nombre, color="#38BDF8", tamano=21):
    return (
        f'<svg width="{tamano}" height="{tamano}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.6" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONOS[nombre]}</svg>'
    )

# Funciones auxiliares

def numero(valor):
    return f"{valor:,.0f}".replace(",", ".")

def decimal(valor, cifras=2):
    if pd.isna(valor):
        return "No definido"
    return f"{valor:.{cifras}f}".replace(".", ",")

def porcentaje(valor, total):
    return (
        decimal(100 * valor / total) + " %"
        if total else "—"
    )

def tasa(valor):
    return decimal(valor, 4) + " %"

def nombre_modelo(modelo):
    return (
        modelo + " · Referencia"
        if modelo == "Random Forest" else modelo
    )

def nivel_estimado(valor):
    if valor == 0:
        return NIVELES[0]
    if valor <= 5:
        return NIVELES[1]
    if valor <= 10:
        return NIVELES[2]
    return NIVELES[3]

def seccion(titulo):
    st.markdown(
        f'<div class="seccion">{html.escape(titulo)}</div>',
        unsafe_allow_html=True
    )

def interpretacion(texto):
    st.markdown(
        '<div class="lectura">'
        '<div class="lectura-titulo">'
        + icono("search", "#FACC15", 27)
        + 'Interpretación automática descriptiva</div>'
        + '<p>' + html.escape(texto) + '</p></div>',
        unsafe_allow_html=True
    )

def panel_html(titulo, valor, detalle):
    return (
        '<div class="panel">'
        f'<div class="panel-titulo">{titulo}</div>'
        f'<div class="panel-valor">{valor}</div>'
        f'<div class="panel-detalle">{detalle}</div>'
        '</div>'
    )

def fila_demografica(icon, valor, etiqueta, total, color):
    return (
        '<div class="fila-demografica">'
        f'<span>{icono(icon,color)}{etiqueta}</span>'
        f'<span>{numero(valor)} · {porcentaje(valor,total)}</span>'
        '</div>'
    )

def grafica(figura, altura=290, clave=None):
    figura.update_layout(
        template="plotly_dark",
        height=altura,
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(size=11, color=TEXTO),
        title_font_size=13,
        margin=dict(l=18, r=18, t=45, b=35),
        legend_title_text=""
    )

    figura.update_xaxes(gridcolor=BORDE)
    figura.update_yaxes(gridcolor=BORDE)

    st.plotly_chart(
        figura,
        use_container_width=True,
        theme=None,
        key=clave,
        config={
            "displaylogo": False,
            "displayModeBar": "hover",
            "responsive": True
        }
    )

def tabla_porcentajes(tabla, columnas):
    return tabla.style.format(
        {c: "{:.4f} %" for c in columnas},
        na_rep="No definido"
    )

# Filtros territoriales e institucionales

def restablecer_filtros():
    valores = {
        "f_canton": "Todos",
        "f_parroquia": "Todas",
        "f_area": "Todas",
        "f_sost": "Todos",
        "f_referencia": False
    }

    for clave, valor in valores.items():
        st.session_state[clave] = valor

def restablecer_parroquia():
    st.session_state["f_parroquia"] = "Todas"

f1, f2, f3, f4 = st.columns([1.3, 1.3, 1, 1])

canton = f1.selectbox(
    "Cantón",
    ["Todos"] + sorted(cantones, key=cantones.get),
    format_func=lambda x: cantones.get(x, x),
    key="f_canton",
    on_change=restablecer_parroquia
)

base = (
    datos if canton == "Todos"
    else datos.loc[datos["Cod_Canton"].eq(canton)]
)

opciones_parroquia = ["Todas"] + sorted(
    base["Cod_Parroquia"].unique().tolist(),
    key=etiquetas_parroquias.get
)

if st.session_state.get(
    "f_parroquia", "Todas"
) not in opciones_parroquia:
    st.session_state["f_parroquia"] = "Todas"

parroquia = f2.selectbox(
    "Parroquia",
    opciones_parroquia,
    format_func=lambda x: etiquetas_parroquias.get(x, x),
    key="f_parroquia"
)

area = f3.selectbox(
    "Área geográfica",
    ["Todas"] + sorted(datos["Area"].unique().tolist()),
    key="f_area"
)

sostenimiento = f4.selectbox(
    "Sostenimiento",
    ["Todos"] + sorted(datos["Sostenimiento"].unique().tolist()),
    key="f_sost"
)

a, b, c = st.columns([1.3, 1, 1])

referencia = a.checkbox(
    "Incluir Random Forest como referencia",
    key="f_referencia"
)

b.button(
    "Restablecer filtros",
    on_click=restablecer_filtros,
    use_container_width=True
)

activos = ["Hurdle Model", "SVR"]

if referencia:
    activos.append("Random Forest")

columnas_modelos = [MODELOS[m] for m in activos]

def filtrar_datos(df, canton, parroquia, area, sostenimiento):
    mascara = pd.Series(True, index=df.index)

    filtros = [
        ("Cod_Canton", canton, "Todos"),
        ("Cod_Parroquia", parroquia, "Todas"),
        ("Area", area, "Todas"),
        ("Sostenimiento", sostenimiento, "Todos")
    ]

    for columna, valor, general in filtros:
        if valor != general:
            mascara &= df[columna].eq(valor)

    return df.loc[mascara].copy()

filtrado = filtrar_datos(
    datos, canton, parroquia, area, sostenimiento
)

n = len(filtrado)

columnas_exportar = [
    col for col in columnas_originales
    if col not in MODELOS.values()
] + columnas_modelos

c.download_button(
    "Descargar resultados CSV",
    filtrado[columnas_exportar].to_csv(
        index=False
    ).encode("utf-8-sig"),
    "resultados_abandono.csv",
    "text/csv",
    use_container_width=True
)

ambito = (
    f'{cantones.get(canton,"Todos los cantones")} · '
    f'{etiquetas_parroquias.get(parroquia,"Todas las parroquias")} · '
    f'Área: {area} · Sostenimiento: {sostenimiento}'
)

st.session_state["actualizaciones"] = (
    st.session_state.get("actualizaciones", 0) + 1
)

st.caption(
    f"**Consulta aplicada:** {ambito} | "
    f"**{numero(n)} instituciones ({porcentaje(n,len(datos))})** | "
    f"Actualización: {st.session_state['actualizaciones']}"
)

# Navegación principal

modulos = [
    "Resumen general",
    "Análisis territorial",
    "Consulta institucional",
    "Comparación de modelos",
    "Metodología"
]

modulo = st.radio(
    "Módulo de consulta",
    modulos,
    horizontal=True,
    label_visibility="collapsed",
    key="modulo"
)

if filtrado.empty and modulo != "Metodología":
    st.warning(
        "No existen instituciones con esta combinación de filtros."
    )
    st.stop()

# Indicadores educativos y predictivos

def indicadores_educativos(df):
    s = df.sum(numeric_only=True)

    estudiantes = s["Total_Estudiantes"]
    docentes = s["Total_Docentes"]

    razon = (
        decimal(estudiantes / docentes)
        if docentes else "No definido"
    )

    instituciones_html = panel_html(
        icono("school") + " Instituciones educativas",
        numero(len(df)),
        f'{df["Cod_Canton"].nunique()} cantones · '
        f'{df["Cod_Parroquia"].nunique()} códigos parroquiales'
        f'<br>{razon} estudiantes por docente'
    )

    estudiantes_html = panel_html(
        icono("users") + " Estudiantes",
        numero(estudiantes),
        fila_demografica(
            "boy", s["Estudiantes_Hombres"],
            "Hombres", estudiantes, COLORES_SEXO["Hombres"]
        )
        + fila_demografica(
            "girl", s["Estudiantes_Mujeres"],
            "Mujeres", estudiantes, COLORES_SEXO["Mujeres"]
        )
        + fila_demografica(
            "flag", s["Estudiantes_Ecuatorianos"],
            "Ecuatorianos", estudiantes, "#2DD4BF"
        )
        + fila_demografica(
            "globe", s["Estudiantes_Extranjeros"],
            "Extranjeros", estudiantes, "#FACC15"
        )
    )

    docentes_html = panel_html(
        icono("teacher") + " Docentes",
        numero(docentes),
        fila_demografica(
            "teacher", s["Docentes_Hombres"],
            "Hombres", docentes, COLORES_SEXO["Hombres"]
        )
        + fila_demografica(
            "teacher", s["Docentes_Mujeres"],
            "Mujeres", docentes, COLORES_SEXO["Mujeres"]
        )
    )

    st.markdown(
        '<div class="panel-stack">'
        + instituciones_html
        + estudiantes_html
        + docentes_html
        + '</div>',
        unsafe_allow_html=True
    )

def tarjetas_modelos(df):
    tarjetas = []

    for modelo in activos:
        valores = df[MODELOS[modelo]]
        elevados = int(valores.gt(10).sum())
        color = COLORES[modelo]

        tarjetas.append(
            f'<div class="modelo-card" '
            f'style="border-left:4px solid {color}">'
            f'<div class="modelo-titulo" style="color:{color}">'
            f'{nombre_modelo(modelo)}</div>'
            f'<div class="modelo-valor">{tasa(valores.mean())}</div>'
            '<div class="modelo-detalle">'
            'Tasa media institucional estimada</div>'
            '<div class="modelo-elevado">'
            f'<strong>{numero(elevados)}</strong> instituciones '
            f'por encima del 10 % '
            f'({porcentaje(elevados,len(df))})</div></div>'
        )

    st.markdown(
        '<div class="modelo-stack">'
        + "".join(tarjetas)
        + '</div>',
        unsafe_allow_html=True
    )

def conteos_elevados(df):
    return {
        m: int(df[MODELOS[m]].gt(10).sum())
        for m in activos
    }

def texto_medias(df):
    return "; ".join(
        f"{nombre_modelo(m)}: {tasa(df[MODELOS[m]].mean())}"
        for m in activos
    )

def texto_elevados(df):
    elevados = conteos_elevados(df)

    if not any(elevados.values()):
        return (
            "Ninguno de los modelos activos presenta "
            "estimaciones superiores al 10 %."
        )

    return (
        "Instituciones con estimaciones superiores al 10 %: "
        + "; ".join(
            f"{m}: {numero(v)} ({porcentaje(v,len(df))})"
            for m, v in elevados.items()
        ) + "."
    )

# Cartografía interactiva

@st.cache_data
def cargar_cartografia(archivo, version):
    contenido = json.loads(
        Path(archivo).read_text(encoding="utf-8")
    )

    elementos = []

    for elemento in contenido["features"]:
        codigo = str(elemento["properties"]["codigo"])

        if (
            not codigo.startswith("17")
            or not elemento.get("geometry")
        ):
            continue

        geometria = shape(elemento["geometry"]).simplify(
            0.00025,
            preserve_topology=True
        )

        if (
            not geometria.is_empty
            and geometria.geom_type in ("Polygon", "MultiPolygon")
        ):
            elementos.append({
                "type": "Feature",
                "properties": {
                    "codigo": codigo,
                    "nombre": elemento["properties"].get(
                        "nombre", codigo
                    )
                },
                "geometry": mapping(geometria)
            })

    return elementos

def mapa_pichincha(df, prefijo, altura=310):
    archivo = RUTA / "pichincha_parroquias.geojson"

    if not archivo.exists():
        st.info("La cartografía todavía no está disponible.")
        return

    try:
        elementos = cargar_cartografia(
            str(archivo), archivo.stat().st_mtime_ns
        )
    except Exception as error:
        st.warning(f"No se pudo cargar la cartografía: {error}")
        return

    if not elementos:
        st.warning("No se encontraron geometrías válidas.")
        return

    c1, c2 = st.columns(2)

    clave_modelo = prefijo + "_modelo"

    if st.session_state.get(
        clave_modelo, activos[0]
    ) not in activos:
        st.session_state[clave_modelo] = activos[0]

    modelo = c1.selectbox(
        "Modelo cartográfico",
        activos,
        key=clave_modelo
    )

    indicadores = {
        "Tasa media (%)": "Media",
        "Sobre 10 % (%)": "Elevado",
        "Instituciones": "Instituciones",
        "Estudiantes": "Estudiantes"
    }

    indicador = c2.selectbox(
        "Indicador",
        list(indicadores),
        key=prefijo + "_indicador"
    )

    grupos = df.groupby("Cod_Parroquia")

    resumen = grupos.agg(
        Instituciones=("AMIE", "nunique"),
        Estudiantes=("Total_Estudiantes", "sum"),
        Media=(MODELOS[modelo], "mean")
    )

    resumen["Elevado"] = grupos[MODELOS[modelo]].apply(
        lambda x: x.gt(10).mean() * 100
    )

    disponibles = {
        f["properties"]["codigo"] for f in elementos
    }

    seleccion = set(resumen.index)
    representados = seleccion & disponibles

    maximo = (
        max(float(
            resumen.loc[
                sorted(representados), indicadores[indicador]
            ].max()
        ), 0.000001)
        if representados else 1
    )

    figura = go.Figure()

    def geojson_subconjunto(codigos):
        return {
            "type": "FeatureCollection",
            "features": [
                f for f in elementos
                if f["properties"]["codigo"] in codigos
            ]
        }

    def resaltado(codigo):
        if parroquia != "Todas":
            return codigo == parroquia

        if canton != "Todos":
            return codigo.startswith(canton)

        return False

    for con_datos in [False, True]:

        codigos_base = (
            representados if con_datos
            else disponibles - representados
        )

        for destacar in [False, True]:

            codigos = sorted(
                c for c in codigos_base
                if resaltado(c) == destacar
            )

            if not codigos:
                continue

            borde = "#FACC15" if destacar else "#77889D"
            ancho = 2.5 if destacar else 0.65

            if con_datos:
                t = resumen.loc[codigos]

                figura.add_trace(go.Choropleth(
                    geojson=geojson_subconjunto(codigos),
                    featureidkey="properties.codigo",
                    locations=codigos,
                    z=t[indicadores[indicador]],
                    coloraxis="coloraxis",
                    marker_line_color=borde,
                    marker_line_width=ancho,
                    customdata=list(zip(
                        [etiquetas_parroquias.get(c,c) for c in codigos],
                        t["Instituciones"],
                        t["Estudiantes"],
                        t["Media"],
                        t["Elevado"]
                    )),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Instituciones: %{customdata[1]}<br>"
                        "Estudiantes: %{customdata[2]}<br>"
                        "Tasa media: %{customdata[3]:.4f} %<br>"
                        "Sobre 10 %: %{customdata[4]:.2f} %"
                        "<extra></extra>"
                    )
                ))

            else:
                figura.add_trace(go.Choropleth(
                    geojson=geojson_subconjunto(codigos),
                    featureidkey="properties.codigo",
                    locations=codigos,
                    z=[0] * len(codigos),
                    zmin=0,
                    zmax=1,
                    colorscale=[
                        [0, "#25354A"],
                        [1, "#25354A"]
                    ],
                    showscale=False,
                    marker_line_color=borde,
                    marker_line_width=ancho,
                    customdata=[
                        etiquetas_parroquias.get(c,c)
                        for c in codigos
                    ],
                    hovertemplate=(
                        "%{customdata}<br>"
                        "Fuera de la selección o sin datos"
                        "<extra></extra>"
                    )
                ))

    figura.update_layout(
        coloraxis=dict(
            cmin=0,
            cmax=maximo,
            colorscale=[
                [0, "#247B85"],
                [0.5, "#38BDF8"],
                [1, "#FACC15"]
            ],
            colorbar=dict(
                title=indicador,
                thickness=10,
                len=0.75
            )
        ),
        showlegend=False
    )

    figura.update_geos(
        fitbounds="locations",
        projection_type="mercator",
        visible=False,
        bgcolor=PANEL
    )

    grafica(figura, altura, prefijo + "_mapa")

    cobertura_total = len(
        disponibles & set(datos["Cod_Parroquia"])
    )

    st.caption(
        f"Cartografía: {cobertura_total}/"
        f"{datos['Cod_Parroquia'].nunique()} códigos totales. "
        f"Selección representada: {len(representados)}/"
        f"{len(seleccion)}. "
        "Borde dorado: territorio seleccionado."
    )

    st.caption(
        "Gris: fuera de la selección o sin datos. "
        "Escala de colores ajustada a la consulta."
    )

    sin_geometria = seleccion - disponibles

    if sin_geometria:
        with st.expander(
            f"{len(sin_geometria)} códigos sin geometría"
        ):
            st.write(", ".join(
                etiquetas_parroquias.get(c,c)
                for c in sorted(sin_geometria)
            ))

            st.caption(
                "Estos registros permanecen en todos los cálculos."
            )

# Módulo 1: Resumen general

if modulo == "Resumen general":

    izquierda, centro, derecha = st.columns(
        [1.08, 1.02, 1.50], gap="medium"
    )

    with izquierda:
        seccion("Indicadores educativos")
        indicadores_educativos(filtrado)

    with centro:
        seccion("Estimaciones por modelo predictivo")
        tarjetas_modelos(filtrado)

    with derecha:
        seccion("Mapa interactivo de Pichincha")
        mapa_pichincha(filtrado, "resumen", 310)

    seccion("Visualización de las predicciones")

    largos = filtrado.melt(
        id_vars=["AMIE"],
        value_vars=columnas_modelos,
        var_name="Modelo",
        value_name="Tasa estimada"
    ).replace({
        "Modelo": {
            v: k for k, v in MODELOS.items()
        }
    })

    largos["Nivel"] = pd.cut(
        largos["Tasa estimada"],
        bins=[-np.inf, 0, 5, 10, np.inf],
        labels=NIVELES
    )

    distribucion = (
        largos.groupby(
            ["Modelo", "Nivel"], observed=False
        ).size().rename("Instituciones").reset_index()
    )

    distribucion["Porcentaje"] = (
        distribucion["Instituciones"] / n * 100
    )

    g1, g2, g3 = st.columns([1.15, 1.1, 1])

    with g1:
        fig = px.bar(
            distribucion,
            x="Modelo",
            y="Porcentaje",
            color="Nivel",
            color_discrete_map=COLORES_NIVELES,
            category_orders={
                "Nivel": NIVELES,
                "Modelo": activos
            },
            hover_data=["Instituciones"],
            title="Distribución por nivel estimado"
        )

        fig.update_yaxes(
            range=[0,100],
            title="Instituciones (%)"
        )

        fig.update_xaxes(title=None)

        fig.update_layout(
            legend=dict(
                orientation="h",
                y=-0.20,
                font=dict(size=9)
            )
        )

        grafica(fig, 300, "resumen_distribucion")

    with g2:
        fig = px.box(
            largos,
            x="Modelo",
            y="Tasa estimada",
            color="Modelo",
            color_discrete_map=COLORES,
            category_orders={"Modelo": activos},
            points="outliers",
            title="Dispersión de las predicciones"
        )

        fig.update_yaxes(
            rangemode="tozero",
            title="Tasa estimada (%)"
        )

        fig.update_xaxes(title=None)
        fig.update_layout(showlegend=False)

        grafica(fig, 300, "resumen_dispersion")

    with g3:
        elevados = conteos_elevados(filtrado)

        if not any(elevados.values()):
            st.markdown(
                '<div class="cero">'
                + icono("chart", "#94A3B8", 35)
                + '<strong>0 instituciones</strong>'
                + 'Sin estimaciones superiores al 10 %'
                + '</div>',
                unsafe_allow_html=True
            )

        else:
            resumen_elevados = pd.DataFrame({
                "Modelo": list(elevados),
                "Instituciones": list(elevados.values())
            })

            resumen_elevados["Porcentaje"] = (
                resumen_elevados["Instituciones"] / n * 100
            )

            fig = px.bar(
                resumen_elevados,
                x="Modelo",
                y="Instituciones",
                color="Modelo",
                color_discrete_map=COLORES,
                text="Instituciones",
                hover_data={"Porcentaje": ":.2f"},
                title="Instituciones por encima del 10 %"
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False
            )

            fig.update_yaxes(
                range=[0, max(elevados.values()) * 1.3]
            )

            fig.update_xaxes(title=None)
            fig.update_layout(showlegend=False)

            grafica(fig, 300, "resumen_elevados")

    # Interpretación después de las gráficas

    comunes = (
        filtrado[MODELOS["Hurdle Model"]].gt(10)
        & filtrado[MODELOS["SVR"]].gt(10)
    ).sum()

    interpretacion(
        f"La consulta corresponde a {ambito}. "
        f"Comprende {numero(n)} instituciones educativas, "
        f"{numero(filtrado['Total_Estudiantes'].sum())} estudiantes "
        f"y {numero(filtrado['Total_Docentes'].sum())} docentes. "
        f"Las tasas medias institucionales estimadas son: "
        f"{texto_medias(filtrado)}. "
        f"{texto_elevados(filtrado)} "
        f"Hurdle Model y SVR coinciden en {numero(comunes)} "
        f"instituciones por encima del umbral experimental. "
        "Las estimaciones nulas no confirman ausencia real de abandono."
    )

    if st.checkbox(
        "Mostrar composición de la población educativa",
        key="ver_demografia"
    ):
        composiciones = [
            (
                "Estudiantes por sexo",
                ["Hombres","Mujeres"],
                ["Estudiantes_Hombres","Estudiantes_Mujeres"],
                COLORES_SEXO
            ),
            (
                "Nacionalidad estudiantil",
                ["Ecuatorianos","Extranjeros"],
                ["Estudiantes_Ecuatorianos","Estudiantes_Extranjeros"],
                COLORES_NACIONALIDAD
            ),
            (
                "Docentes por sexo",
                ["Hombres","Mujeres"],
                ["Docentes_Hombres","Docentes_Mujeres"],
                COLORES_SEXO
            )
        ]

        for contenedor, (titulo,categorias,cols,paleta) in zip(
            st.columns(3), composiciones
        ):
            with contenedor:
                tabla = pd.DataFrame({
                    "Categoría": categorias,
                    "Total": filtrado[cols].sum().tolist()
                })

                if tabla["Total"].sum() > 0:
                    fig = px.pie(
                        tabla,
                        names="Categoría",
                        values="Total",
                        color="Categoría",
                        color_discrete_map=paleta,
                        hole=0.60,
                        title=titulo
                    )

                    fig.update_traces(
                        textinfo="percent",
                        sort=False
                    )

                    grafica(fig, 260, titulo)
                else:
                    st.info(titulo + ": sin población registrada.")

# Módulo 2: Análisis territorial

elif modulo == "Análisis territorial":

    seccion("Distribución territorial e institucional")

    dimensiones = {
        "Canton": "Cantón",
        "Parroquia_Consulta": "Parroquia",
        "Area": "Área geográfica",
        "Sostenimiento": "Sostenimiento"
    }

    a, b, c = st.columns([1, 1.5, 1])

    dimension = a.selectbox(
        "Dimensión de análisis",
        list(dimensiones),
        format_func=dimensiones.get,
        key="dimension_territorial"
    )

    indicador = b.selectbox(
        "Indicador estadístico",
        [
            "Tasa media estimada",
            "Porcentaje de instituciones sobre el 10 %"
        ],
        key="indicador_territorial"
    )

    modelo_analisis = c.selectbox(
        "Modelo de interpretación",
        activos,
        key="modelo_territorial"
    )

    grupos = filtrado.groupby(dimension, observed=True)

    tabla = grupos.agg(
        Instituciones=("AMIE","nunique"),
        Estudiantes=("Total_Estudiantes","sum"),
        Docentes=("Total_Docentes","sum")
    )

    for modelo in activos:
        columna = MODELOS[modelo]

        if indicador == "Tasa media estimada":
            tabla[modelo] = grupos[columna].mean()
        else:
            tabla[modelo] = grupos[columna].apply(
                lambda x: x.gt(10).mean() * 100
            )

    territorial = tabla.reset_index().melt(
        id_vars=[dimension,"Instituciones"],
        value_vars=activos,
        var_name="Modelo",
        value_name="Porcentaje"
    )

    izq, der = st.columns([1,1.4])

    with izq:
        mapa_pichincha(filtrado, "territorial", 370)

    with der:
        fig = px.bar(
            territorial,
            x="Porcentaje",
            y=dimension,
            color="Modelo",
            barmode="group",
            orientation="h",
            color_discrete_map=COLORES,
            hover_data=["Instituciones"],
            title=indicador,
            labels={dimension: dimensiones[dimension]}
        )

        fig.update_xaxes(title="Porcentaje (%)")
        fig.update_yaxes(autorange="reversed")

        grafica(
            fig,
            max(350,min(2400,len(tabla)*36)),
            "grafica_territorial"
        )

    mayor = tabla[modelo_analisis].max()
    menores = tabla[modelo_analisis].min()

    grupos_mayores = tabla.loc[
        tabla[modelo_analisis].eq(mayor)
    ]

    if len(tabla) == 1:
        frase = (
            f"Existe un único grupo con valor de {tasa(mayor)}."
        )
    elif len(grupos_mayores) == len(tabla):
        frase = (
            f"Todos los grupos presentan el mismo valor: "
            f"{tasa(mayor)}."
        )
    else:
        nombres = ", ".join(
            map(str, grupos_mayores.index[:3])
        )

        adicionales = (
            f" y {len(grupos_mayores)-3} grupos más"
            if len(grupos_mayores) > 3 else ""
        )

        frase = (
            f"El mayor valor corresponde a {nombres}"
            f"{adicionales}, con {tasa(mayor)}. "
            f"El menor valor es {tasa(menores)}."
        )

    interpretacion(
        f"Se analizan {len(tabla)} grupos según "
        f"{dimensiones[dimension].lower()}. "
        f"Indicador seleccionado: {indicador}. "
        f"Modelo de interpretación: {modelo_analisis}. "
        f"{frase} "
        "Las diferencias deben interpretarse considerando "
        "el número de instituciones de cada grupo "
        "y no implican relaciones causales."
    )

    st.dataframe(
        tabla_porcentajes(tabla, activos),
        use_container_width=True
    )

    st.download_button(
        "Descargar resumen territorial",
        tabla.to_csv().encode("utf-8-sig"),
        "resumen_territorial.csv",
        "text/csv"
    )

# Módulo 3: Consulta institucional

elif modulo == "Consulta institucional":

    seccion("Consulta de instituciones educativas")

    a, b = st.columns(2)

    busqueda = a.text_input(
        "Buscar código AMIE",
        placeholder="Ejemplo: 17H00812",
        key="busqueda_amie"
    ).strip().upper()

    consulta = (
        filtrado.loc[
            filtrado["AMIE"].str.contains(
                busqueda, regex=False
            )
        ]
        if busqueda else filtrado
    )

    if consulta.empty:
        st.info(
            "No se encontraron instituciones para esta consulta."
        )

    else:
        amie = b.selectbox(
            "Seleccionar institución",
            sorted(consulta["AMIE"].unique().tolist()),
            key="institucion_amie"
        )

        institucion = consulta.loc[
            consulta["AMIE"].eq(amie)
        ].copy()

        x = institucion.iloc[0]

        st.caption(
            f'**AMIE: {amie}** · {x["Canton"]} · '
            f'{x["Parroquia"]} ({x["Cod_Parroquia"]}) · '
            f'{x["Area"]} · {x["Sostenimiento"]}'
        )

        c1, c2, c3 = st.columns([1.05,1,1.4])

        with c1:
            seccion("Indicadores institucionales")
            indicadores_educativos(institucion)

        with c2:
            seccion("Estimaciones predictivas")
            tarjetas_modelos(institucion)

        with c3:
            seccion("Comparación institucional")

            estimaciones = pd.DataFrame({
                "Modelo": activos,
                "Tasa estimada": [
                    x[MODELOS[m]] for m in activos
                ]
            })

            fig = px.bar(
                estimaciones,
                x="Modelo",
                y="Tasa estimada",
                color="Modelo",
                color_discrete_map=COLORES,
                text_auto=".2f",
                title="Tasas institucionales estimadas"
            )

            fig.add_hline(
                y=10,
                line_dash="dash",
                line_color="#FB7185",
                annotation_text="Umbral experimental del 10 %"
            )

            fig.update_yaxes(
                range=[
                    0,
                    max(12,estimaciones["Tasa estimada"].max()*1.25)
                ],
                title="Tasa estimada (%)"
            )

            fig.update_layout(showlegend=False)

            grafica(fig, 370, "consulta_institucional")

        interpretacion(
            f"La institución {amie}, ubicada en "
            f'{x["Parroquia"]}, registra '
            f'{numero(x["Total_Estudiantes"])} estudiantes y '
            f'{numero(x["Total_Docentes"])} docentes. '
            + "; ".join(
                f"{nombre_modelo(m)}: "
                f"{tasa(x[MODELOS[m]])} "
                f"({nivel_estimado(x[MODELOS[m]])})"
                for m in activos
            )
            + ". "
            + texto_elevados(institucion)
            + " Estos niveles son experimentales y no constituyen "
            "un diagnóstico institucional validado."
        )

        mostrar = [
            "AMIE","Canton","Parroquia",
            "Area","Sostenimiento",
            "Total_Estudiantes","Total_Docentes"
        ] + columnas_modelos

        st.dataframe(
            tabla_porcentajes(
                consulta[mostrar], columnas_modelos
            ),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Descargar ficha institucional",
            institucion[columnas_exportar].to_csv(
                index=False
            ).encode("utf-8-sig"),
            f"institucion_{amie}.csv",
            "text/csv"
        )

# Módulo 4: Comparación de modelos

elif modulo == "Comparación de modelos":

    seccion("Comportamiento estadístico de los modelos")

    series = filtrado[columnas_modelos].rename(
        columns={
            v:k for k,v in MODELOS.items()
        }
    )

    resumen = pd.DataFrame({
        "Media (%)": series.mean(),
        "Mediana (%)": series.median(),
        "Percentil 95 (%)": series.quantile(0.95),
        "Máximo (%)": series.max(),
        "Ceros (%)": series.eq(0).mean()*100,
        "Sobre 10 %": series.gt(10).sum()
    })

    st.dataframe(
        resumen.style.format({
            c:"{:.4f}" for c in resumen.columns
            if c != "Sobre 10 %"
        }),
        use_container_width=True
    )

    pearson = series.corr(method="pearson")
    spearman = series.corr(method="spearman")

    conjuntos = {
        m:set(
            filtrado.loc[
                filtrado[MODELOS[m]].gt(10),"AMIE"
            ]
        )
        for m in activos
    }

    coincidencias = pd.DataFrame(
        [
            [
                len(conjuntos[a] & conjuntos[b])
                for b in activos
            ]
            for a in activos
        ],
        index=activos,
        columns=activos
    )

    jaccard = pd.DataFrame(
        [
            [
                len(conjuntos[a] & conjuntos[b])
                / len(conjuntos[a] | conjuntos[b])
                if conjuntos[a] | conjuntos[b] else np.nan
                for b in activos
            ]
            for a in activos
        ],
        index=activos,
        columns=activos
    )

    seccion("Correlaciones y coincidencias")

    matrices = [
        [
            (pearson,"Pearson",-1,1,"RdBu_r"),
            (spearman,"Spearman",-1,1,"RdBu_r")
        ],
        [
            (
                coincidencias,"Coincidencias",0,
                max(1,int(coincidencias.max().max())),
                "Blues"
            ),
            (jaccard,"Jaccard",0,1,"Blues")
        ]
    ]

    for fila in matrices:
        for contenedor, (matriz,titulo,minimo,maximo,paleta) in zip(
            st.columns(2), fila
        ):
            with contenedor:
                fig = px.imshow(
                    matriz,
                    text_auto=True
                    if titulo == "Coincidencias" else ".4f",
                    zmin=minimo,
                    zmax=maximo,
                    color_continuous_scale=paleta,
                    title=titulo
                )

                grafica(fig, 280, "matriz_" + titulo)

    seccion("Comparación individual y mayores estimaciones")

    a, b = st.columns(2)

    with a:
        fig = px.scatter(
            filtrado,
            x=MODELOS["Hurdle Model"],
            y=MODELOS["SVR"],
            hover_name="AMIE",
            hover_data=["Parroquia"],
            labels={
                MODELOS["Hurdle Model"]: "Hurdle Model (%)",
                MODELOS["SVR"]: "SVR (%)"
            },
            title="Hurdle Model frente a SVR",
            color_discrete_sequence=["#38BDF8"]
        )

        fig.add_hline(
            y=10,
            line_dash="dot",
            line_color="#FB7185"
        )

        fig.add_vline(
            x=10,
            line_dash="dot",
            line_color="#FB7185"
        )

        grafica(fig, 320, "comparacion_dispersion")

    with b:
        modelo_ranking = st.selectbox(
            "Modelo del ranking",
            activos,
            key="modelo_ranking"
        )

        columna = MODELOS[modelo_ranking]

        ranking = (
            filtrado.loc[filtrado[columna].gt(0)]
            .sort_values(
                [columna,"AMIE"],
                ascending=[False,True]
            )
            .head(10)
        )

        st.caption(
            "Hasta diez instituciones con mayores estimaciones "
            "positivas. Clasificación exclusivamente experimental."
        )

        st.dataframe(
            tabla_porcentajes(
                ranking[["AMIE","Parroquia",columna]],
                [columna]
            ),
            hide_index=True,
            use_container_width=True
        )

    h = "Hurdle Model"
    s = "SVR"

    comunes = conjuntos[h] & conjuntos[s]

    valor_j = jaccard.loc[h,s]
    valor_p = pearson.loc[h,s]
    valor_s = spearman.loc[h,s]

    interpretacion(
        f"Se comparan las predicciones de {numero(n)} instituciones. "
        f"Las tasas medias son: {texto_medias(filtrado)}. "
        f"Hurdle Model y SVR coinciden en {numero(len(comunes))} "
        f"instituciones con estimaciones superiores al 10 %. "
        f"El índice de Jaccard es {decimal(valor_j,4)}, "
        f"la correlación de Pearson es {decimal(valor_p,4)} "
        f"y la correlación de Spearman es {decimal(valor_s,4)}. "
        "Los valores pueden no estar definidos cuando las series "
        "son constantes, las observaciones son insuficientes "
        "o no existen instituciones sobre el umbral. "
        "La coincidencia entre modelos no demuestra precisión predictiva."
    )

    if comunes:
        seccion("Instituciones coincidentes entre los modelos principales")

        st.dataframe(
            tabla_porcentajes(
                filtrado.loc[
                    filtrado["AMIE"].isin(comunes),
                    ["AMIE","Canton","Parroquia"]+columnas_modelos
                ],
                columnas_modelos
            ),
            hide_index=True,
            use_container_width=True
        )

# Módulo 5: Metodología

else:

    seccion("Fundamentación metodológica")

    st.markdown("""
**Objetivo:** Estimar experimentalmente las tasas de abandono
estudiantil de las instituciones educativas de Pichincha
mediante técnicas de Machine Learning.

**Fuente de información:** Registros administrativos históricos
del Ministerio de Educación del Ecuador.

**Diseño experimental:**

- Períodos históricos: 2009-2010 a 2023-2024.
- 28.288 registros históricos.
- 15 variables predictoras.
- Aplicación retrospectiva: período 2024-2025.
- 1.833 instituciones educativas.
- Hurdle Model y SVR como modelos principales.
- Random Forest como referencia comparativa.
    """)

    seccion("Resultados de la evaluación histórica")

    evaluacion = pd.DataFrame({
        "Modelo": list(MODELOS),
        "MAE": [2.1879,2.2258,3.1982],
        "RMSE": [6.5132,5.8868,5.6507],
        "R²": [-0.0804,0.1175,0.1868]
    })

    st.dataframe(
        evaluacion.style.format({
            "MAE":"{:.4f}",
            "RMSE":"{:.4f}",
            "R²":"{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "MAE y RMSE expresados en puntos porcentuales. "
        "Los resultados corresponden a la evaluación histórica, "
        "no al período de aplicación."
    )

    seccion("Categorías experimentales de abandono")

    st.table(pd.DataFrame({
        "Nivel": NIVELES,
        "Intervalo": [
            "0 %",
            "Mayor a 0 % hasta 5 %",
            "Mayor a 5 % hasta 10 %",
            "Mayor a 10 %"
        ]
    }))

    seccion("Identificación y cobertura cartográfica")

    ruta_informe = RUTA / "informe_cartografia.json"

    if ruta_informe.exists():
        try:
            informe = json.loads(
                ruta_informe.read_text(encoding="utf-8")
            )

            st.write(
                "Códigos parroquiales representados: "
                f'{informe["codigos_cubiertos"]}/'
                f'{informe["codigos_requeridos"]}'
            )

            st.write(
                "Cobertura cartográfica: "
                f'{decimal(informe["cobertura_porcentual"])} %'
            )

            if informe.get("faltantes"):
                st.dataframe(
                    pd.DataFrame(informe["faltantes"]),
                    hide_index=True,
                    use_container_width=True
                )

        except Exception:
            st.caption(
                "No fue posible consultar el informe cartográfico."
            )

    seccion("Alcance y limitaciones")

    st.markdown("""
- Las predicciones se generaron previamente y no se realizan
  nuevos entrenamientos durante las consultas.
- No se dispone de tasas de abandono observadas para el período
  de aplicación en el conjunto utilizado.
- Las tasas medias son promedios institucionales no ponderados.
- Los indicadores demográficos fueron reconstruidos a partir
  de proporciones disponibles y redondeados a valores enteros.
- Las interpretaciones automáticas se generan mediante reglas
  estadísticas deterministas.
- La cartografía es de referencia y no certifica la equivalencia
  histórica de los límites territoriales.
- Las categorías experimentales no constituyen una clasificación
  de riesgo validada.
- Las diferencias territoriales no implican causalidad.
    """)

    seccion("Fuentes de información")

    st.markdown("""
- [Ministerio de Educación - Datos Abiertos](https://educacion.gob.ec/datos-abiertos-minedec/)
- [INEC - Clasificador Geográfico Estadístico 2025](https://aplicaciones2.ecuadorencifras.gob.ec/SIN/descargas/cge2025.pdf)
- [INEC - Estadística de Nacidos Vivos 2024](https://anda.inec.gob.ec/anda5/index.php/catalog/1160/variable/F28/V972?name=parr_res)
- [Cartografía nacional de referencia](https://services7.arcgis.com/iFGeGXTAJXnjq0YN/ArcGIS/rest/services/Parroquias_del_Ecuador/FeatureServer/0)
- [Geoportal del Distrito Metropolitano de Quito](https://geoquito.quito.gob.ec/server/rest/services/web_service/scu_indice_de_diversidad_urbana_2022/MapServer/0)
    """)

st.divider()

st.caption(
    "Universidad Internacional del Ecuador · "
    "Trabajo de Fin de Máster · Aplicación académica experimental. "
    "Las estimaciones no representan tasas de abandono verificadas."
)
