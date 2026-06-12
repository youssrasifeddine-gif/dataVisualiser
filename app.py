"""
=============================================================================
 DataViz Studio — Application Streamlit d'analyse et visualisation de données
 Description : Dashboard interactif pour l'exploration, le nettoyage et la
               visualisation automatique de fichiers CSV / Excel.
=============================================================================
"""

import io
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG GLOBALE STREAMLIT
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DataViz Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CSS PERSONNALISÉ — fond blanc, textes foncés
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Fond général ── */
    .stApp {
        background-color: #F7F8FA;
        color: #1A1F36;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E4E7EF;
    }
    [data-testid="stSidebar"] * {
        color: #1A1F36 !important;
    }

    /* ── Titres ── */
    h1, h2, h3, h4 {
        color: #0D1B4B !important;
        font-weight: 700;
    }

    /* ── KPI Cards ── */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E4E7EF;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        color: #2563EB;
        line-height: 1.1;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-top: 4px;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #374151;
        border-left: 4px solid #2563EB;
        padding-left: 10px;
        margin: 20px 0 10px 0;
    }

    /* ── Chart container ── */
    .chart-container {
        background: #FFFFFF;
        border: 1px solid #E4E7EF;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    /* ── Dataframe ── */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Badges de type ── */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .badge-quant  { background:#DBEAFE; color:#1D4ED8; }
    .badge-qual   { background:#D1FAE5; color:#065F46; }
    .badge-date   { background:#FEF3C7; color:#92400E; }
    .badge-other  { background:#F3F4F6; color:#374151; }

    /* ── Upload zone ── */
    [data-testid="stFileUploadDropzone"] {
        background-color: #EFF6FF !important;
        border: 2px dashed #93C5FD !important;
        border-radius: 12px !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #F1F5F9; }
    ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 3px; }

    /* ── Warning/info overrides ── */
    .stAlert { border-radius: 10px; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  PALETTE PLOTLY PERSONNALISÉE
# ─────────────────────────────────────────────
PALETTE = px.colors.qualitative.Plotly          # bleus, rouges, verts vifs
PLOTLY_THEME = "plotly_white"                   # fond blanc natif Plotly

# ─────────────────────────────────────────────
#  FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    """Charge un CSV ou Excel et retourne un DataFrame."""
    name = file.name.lower()
    if name.endswith(".csv"):
        # Détection automatique du séparateur
        sample = file.read(4096).decode("utf-8", errors="replace")
        file.seek(0)
        sep = ";" if sample.count(";") > sample.count(",") else ","
        df = pd.read_csv(file, sep=sep, low_memory=False)
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file)
    else:
        st.error("Format non supporté. Veuillez charger un fichier CSV ou Excel (.xlsx).")
        st.stop()
    return df


def detect_variable_types(df: pd.DataFrame) -> dict:
    """
    Catégorise chaque colonne en :
      - 'quantitative' : numérique
      - 'qualitative'  : catégorielle / texte
      - 'temporelle'   : date/datetime
    Retourne un dict {colonne: type}.
    """
    types = {}
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            types[col] = "temporelle"
        elif pd.api.types.is_numeric_dtype(df[col]):
            types[col] = "quantitative"
        else:
            # Tentative de conversion en date
            try:
                converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="raise")
                # Si > 80 % des valeurs sont converties, on considère la col comme date
                if converted.notna().mean() > 0.8:
                    types[col] = "temporelle"
                else:
                    types[col] = "qualitative"
            except Exception:
                types[col] = "qualitative"
    return types


def suggest_chart(x_type: str | None, y_type: str | None) -> str:
    """
    Retourne le type de graphique conseillé en fonction des types de variables.
    """
    if x_type == "temporelle":
        return "Line Chart"
    if x_type == "qualitative" and y_type is None:
        return "Bar Chart"
    if x_type == "quantitative" and y_type is None:
        return "Histogramme"
    if x_type == "quantitative" and y_type == "quantitative":
        return "Scatter Plot"
    if x_type == "qualitative" and y_type == "quantitative":
        return "Boxplot"
    if x_type == "quantitative" and y_type == "qualitative":
        return "Boxplot"
    return "Bar Chart"


def build_figure(
    df: pd.DataFrame,
    x_col: str,
    y_col: str | None,
    chart_type: str,
    color_col: str | None,
    var_types: dict,
) -> go.Figure:
    """
    Construit et retourne la figure Plotly selon les paramètres choisis.
    """
    common = dict(template=PLOTLY_THEME, color_discrete_sequence=PALETTE)
    title_y = f" de {y_col}" if y_col else ""
    fig_title = f"{chart_type} — {x_col}{title_y}"

    if chart_type == "Bar Chart":
        if y_col and y_col in df.columns:
            fig = px.bar(
                df, x=x_col, y=y_col,
                color=color_col,
                title=fig_title,
                text_auto=True,
                **common,
            )
        else:
            counts = df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "Nombre"]
            fig = px.bar(
                counts, x=x_col, y="Nombre",
                color=x_col if not color_col else color_col,
                title=f"Distribution de {x_col}",
                text_auto=True,
                **common,
            )

    elif chart_type == "Histogramme":
        fig = px.histogram(
            df, x=x_col,
            color=color_col,
            title=fig_title,
            marginal="box",
            nbins=40,
            **common,
        )

    elif chart_type == "Scatter Plot":
        fig = px.scatter(
            df, x=x_col, y=y_col,
            color=color_col,
            title=fig_title,
            trendline="ols" if y_col else None,
            hover_data=df.columns.tolist()[:6],
            **common,
        )

    elif chart_type == "Boxplot":
        cat_col = x_col if var_types.get(x_col) == "qualitative" else y_col
        num_col = y_col if var_types.get(x_col) == "qualitative" else x_col
        fig = px.box(
            df, x=cat_col, y=num_col,
            color=color_col if color_col else cat_col,
            title=fig_title,
            points="outliers",
            **common,
        )

    elif chart_type == "Line Chart":
        y_col_line = y_col if y_col else (
            [c for c, t in var_types.items() if t == "quantitative" and c != x_col] or [None]
        )[0]
        if y_col_line:
            df_sorted = df.sort_values(x_col)
            fig = px.line(
                df_sorted, x=x_col, y=y_col_line,
                color=color_col,
                title=fig_title,
                markers=True,
                **common,
            )
        else:
            fig = px.line(df, x=x_col, title=fig_title, **common)

    elif chart_type == "Pie Chart":
        if y_col and var_types.get(y_col) == "quantitative":
            fig = px.pie(df, names=x_col, values=y_col, title=fig_title, **common)
        else:
            counts = df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "Nombre"]
            fig = px.pie(counts, names=x_col, values="Nombre", title=fig_title, **common)

    elif chart_type == "Violin":
        cat_col = x_col if var_types.get(x_col) == "qualitative" else (color_col or None)
        num_col = y_col if y_col else x_col
        fig = px.violin(
            df, x=cat_col, y=num_col,
            color=cat_col,
            box=True, points="all",
            title=fig_title,
            **common,
        )

    elif chart_type == "Heatmap (corrélation)":
        num_cols = [c for c, t in var_types.items() if t == "quantitative"]
        corr = df[num_cols].corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            title="Matrice de corrélation",
            template=PLOTLY_THEME,
        )
    else:
        # Fallback bar
        counts = df[x_col].value_counts().reset_index()
        counts.columns = [x_col, "Nombre"]
        fig = px.bar(counts, x=x_col, y="Nombre", title=fig_title, **common)

    # Style commun
    fig.update_layout(
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1A1F36"),
        title_font=dict(size=16, color="#0D1B4B", family="Inter, Segoe UI, sans-serif"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(bgcolor="white", bordercolor="#E4E7EF", borderwidth=1),
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F0F0F0", linecolor="#D1D5DB")
    fig.update_yaxes(showgrid=True, gridcolor="#F0F0F0", linecolor="#D1D5DB")

    return fig


def descriptive_stats(df: pd.DataFrame, col: str, var_type: str) -> pd.DataFrame:
    """Retourne un tableau de stats descriptives adapté au type de variable."""
    s = df[col].dropna()
    if var_type == "quantitative":
        stats = {
            "Observations": len(s),
            "Valeurs manquantes": df[col].isna().sum(),
            "Moyenne": round(s.mean(), 4),
            "Médiane": round(s.median(), 4),
            "Écart-type": round(s.std(), 4),
            "Min": s.min(),
            "Max": s.max(),
            "Q1 (25%)": round(s.quantile(0.25), 4),
            "Q3 (75%)": round(s.quantile(0.75), 4),
            "Skewness": round(s.skew(), 4),
        }
        return pd.DataFrame(stats.items(), columns=["Statistique", "Valeur"])
    else:
        top = s.value_counts().head(10).reset_index()
        top.columns = [col, "Fréquence"]
        top["% du total"] = (top["Fréquence"] / len(df) * 100).round(2).astype(str) + " %"
        return top


def badge_html(col: str, vtype: str) -> str:
    cls = {"quantitative": "badge-quant", "qualitative": "badge-qual", "temporelle": "badge-date"}.get(vtype, "badge-other")
    icon = {"quantitative": "🔢", "qualitative": "🔤", "temporelle": "📅"}.get(vtype, "❓")
    return f'<span class="badge {cls}">{icon} {vtype.capitalize()}</span>'


# ─────────────────────────────────────────────
#  EN-TÊTE APPLICATION
# ─────────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("<div style='font-size:3rem;margin-top:8px;'>📊</div>", unsafe_allow_html=True)
with col_title:
    st.markdown(
        "<h1 style='margin-bottom:0;padding-bottom:0;'>DataViz Studio</h1>"
        "<p style='color:#6B7280;margin-top:2px;font-size:0.95rem;'>"
        "Exploration interactive · Visualisation automatique · Statistiques descriptives"
        "</p>",
        unsafe_allow_html=True,
    )
st.divider()

# ─────────────────────────────────────────────
#  SIDEBAR — Upload & configuration
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # ── Upload
    st.markdown("### 📂 Chargement des données")
    uploaded_file = st.file_uploader(
        "Glissez-déposez votre fichier ici",
        type=["csv", "xlsx", "xls"],
        help="Formats acceptés : CSV, Excel (.xlsx / .xls)",
    )

    if uploaded_file:
        st.success(f"✅ `{uploaded_file.name}` chargé avec succès")

# ─────────────────────────────────────────────
#  ÉTAT : pas de fichier chargé
# ─────────────────────────────────────────────
if not uploaded_file:
    st.markdown(
        """
        <div style="text-align:center; padding: 80px 20px; color:#9CA3AF;">
            <div style="font-size:4rem;">📂</div>
            <h2 style="color:#6B7280;">Commencez par charger un fichier</h2>
            <p>Formats supportés : <strong>CSV</strong> et <strong>Excel (.xlsx)</strong></p>
            <p style="font-size:0.85rem;">Optimisé pour les grands tableaux (100+ lignes, 20+ colonnes)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ─────────────────────────────────────────────
#  CHARGEMENT & DÉTECTION DES TYPES
# ─────────────────────────────────────────────
with st.spinner("Chargement et analyse du fichier…"):
    df_raw = load_data(uploaded_file)

var_types = detect_variable_types(df_raw)

# Colonnes par catégorie
quant_cols = [c for c, t in var_types.items() if t == "quantitative"]
qual_cols  = [c for c, t in var_types.items() if t == "qualitative"]
date_cols  = [c for c, t in var_types.items() if t == "temporelle"]

# Conversion des colonnes temporelles détectées
for col in date_cols:
    if not pd.api.types.is_datetime64_any_dtype(df_raw[col]):
        df_raw[col] = pd.to_datetime(df_raw[col], errors="coerce")

# ─────────────────────────────────────────────
#  SIDEBAR — Filtres et sélection des variables
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔬 Variables & graphique")

    all_cols = list(df_raw.columns)

    x_col = st.selectbox(
        "Variable X (axe horizontal / principale)",
        options=all_cols,
        index=0,
        help="Sélectionnez la variable à analyser sur l'axe X",
    )
    x_type = var_types.get(x_col, "qualitative")

    y_options = ["(aucune)"] + [c for c in all_cols if c != x_col]
    y_col_raw = st.selectbox(
        "Variable Y (axe vertical, optionnelle)",
        options=y_options,
        index=0,
        help="Laissez vide pour une analyse univariée",
    )
    y_col = None if y_col_raw == "(aucune)" else y_col_raw
    y_type = var_types.get(y_col, None) if y_col else None

    # Suggestion automatique du graphique
    suggested = suggest_chart(x_type, y_type)

    chart_options = [
        "Bar Chart", "Histogramme", "Scatter Plot", "Boxplot",
        "Line Chart", "Pie Chart", "Violin", "Heatmap (corrélation)",
    ]
    chart_type = st.selectbox(
        "Type de graphique",
        options=chart_options,
        index=chart_options.index(suggested) if suggested in chart_options else 0,
        help=f"💡 Suggestion automatique : **{suggested}**",
    )
    st.info(f"💡 Suggestion : **{suggested}**")

    # Couleur (variable de regroupement)
    color_options = ["(aucune)"] + qual_cols + [c for c in quant_cols if c not in [x_col, y_col]]
    color_raw = st.selectbox(
        "Couleur / Regroupement (optionnel)",
        options=color_options,
        index=0,
        help="Colorie les points/barres selon une 3ᵉ variable",
    )
    color_col = None if color_raw == "(aucune)" else color_raw

    st.markdown("---")
    st.markdown("### 🎛️ Filtres")

    # Filtre sur variable qualitative
    active_filters = {}
    if qual_cols:
        filter_qual_col = st.selectbox(
            "Filtrer par catégorie",
            options=["(aucun filtre)"] + qual_cols,
        )
        if filter_qual_col != "(aucun filtre)":
            unique_vals = sorted(df_raw[filter_qual_col].dropna().unique().tolist())
            selected_vals = st.multiselect(
                f"Valeurs de {filter_qual_col}",
                options=unique_vals,
                default=unique_vals[:min(5, len(unique_vals))],
            )
            if selected_vals:
                active_filters[filter_qual_col] = selected_vals

    # Filtre sur variable numérique
    if quant_cols:
        filter_quant_col = st.selectbox(
            "Filtrer par plage numérique",
            options=["(aucun filtre)"] + quant_cols,
        )
        if filter_quant_col != "(aucun filtre)":
            col_min = float(df_raw[filter_quant_col].min())
            col_max = float(df_raw[filter_quant_col].max())
            if col_min < col_max:
                range_sel = st.slider(
                    f"Plage de {filter_quant_col}",
                    min_value=col_min,
                    max_value=col_max,
                    value=(col_min, col_max),
                )
                active_filters[f"__range_{filter_quant_col}"] = (filter_quant_col, range_sel)

    st.markdown("---")
    st.markdown("### 🧹 Données manquantes")
    drop_na = st.checkbox(
        "Ignorer les lignes avec valeurs manquantes",
        value=True,
        help="Exclut temporairement les NaN pour les graphiques",
    )

# ─────────────────────────────────────────────
#  APPLICATION DES FILTRES
# ─────────────────────────────────────────────
df = df_raw.copy()
for key, val in active_filters.items():
    if key.startswith("__range_"):
        num_col_name, (lo, hi) = val
        df = df[(df[num_col_name] >= lo) & (df[num_col_name] <= hi)]
    else:
        df = df[df[key].isin(val)]

if drop_na:
    cols_used = [c for c in [x_col, y_col, color_col] if c]
    df = df.dropna(subset=cols_used)

# ─────────────────────────────────────────────
#  SECTION 1 — KPI CARDS
# ─────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Vue d\'ensemble du jeu de données</div>', unsafe_allow_html=True)

total_rows, total_cols = df_raw.shape
missing_total = df_raw.isna().sum().sum()
missing_rate  = missing_total / (total_rows * total_cols) * 100
filtered_rows = len(df)

c1, c2, c3, c4, c5 = st.columns(5)
for col_widget, val, label in [
    (c1, f"{total_rows:,}", "Lignes (total)"),
    (c2, str(total_cols), "Colonnes"),
    (c3, f"{len(quant_cols)}", "Variables quantitatives"),
    (c4, f"{len(qual_cols)}", "Variables qualitatives"),
    (c5, f"{missing_rate:.1f} %", "Taux de valeurs manquantes"),
]:
    with col_widget:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-value">{val}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

if filtered_rows < total_rows:
    st.caption(f"🔍 Après filtrage : **{filtered_rows:,}** lignes affichées sur {total_rows:,}")

# ─────────────────────────────────────────────
#  SECTION 2 — TYPES DE VARIABLES (BADGES)
# ─────────────────────────────────────────────
st.markdown("")
with st.expander("🏷️ Types de variables détectés automatiquement", expanded=False):
    badges = " ".join(
        f"<span title='{col}'>{badge_html(col, vtype)}&nbsp;<small style='color:#374151'>{col}</small></span>"
        for col, vtype in var_types.items()
    )
    st.markdown(badges, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SECTION 3 — APERÇU DES DONNÉES (DATAFRAME)
# ─────────────────────────────────────────────
with st.expander("🗃️ Aperçu du tableau de données (filtré)", expanded=False):
    st.dataframe(
        df.head(500),
        use_container_width=True,
        height=300,
    )
    if len(df) > 500:
        st.caption(f"Affichage limité aux 500 premières lignes sur {len(df):,}.")

# ─────────────────────────────────────────────
#  SECTION 4 — TITRE DYNAMIQUE + GRAPHIQUE
# ─────────────────────────────────────────────
st.divider()

# Titre dynamique
if y_col:
    dynamic_title = f"Analyse de **{y_col}** en fonction de **{x_col}**"
else:
    dynamic_title = f"Distribution de **{x_col}**"
st.markdown(f"## {dynamic_title}")

# Vérifications de cohérence avant de tracer
ready = True
if len(df) == 0:
    st.warning("⚠️ Aucune donnée à afficher avec les filtres actuels. Essayez d'élargir la sélection.")
    ready = False
if chart_type == "Heatmap (corrélation)" and len(quant_cols) < 2:
    st.warning("⚠️ La heatmap nécessite au moins 2 variables quantitatives.")
    ready = False
if chart_type == "Scatter Plot" and (not y_col or var_types.get(y_col) != "quantitative"):
    st.info("ℹ️ Le Scatter Plot est optimal avec deux variables quantitatives (X et Y).")

if ready:
    with st.spinner("Génération du graphique…"):
        fig = build_figure(df, x_col, y_col, chart_type, color_col, var_types)

    # Container graphique avec style
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={
        "displayModeBar": True,
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"dataviz_{x_col}_{y_col or 'univarie'}",
            "height": 600,
            "width": 1200,
            "scale": 2,
        },
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    })
    st.markdown('</div>', unsafe_allow_html=True)

    # Astuce export
    st.caption("📥 Utilisez l'icône 📷 en haut à droite du graphique pour télécharger en PNG (haute résolution).")

# ─────────────────────────────────────────────
#  SECTION 5 — STATISTIQUES DESCRIPTIVES
# ─────────────────────────────────────────────
st.divider()
st.markdown('<div class="section-header">📐 Statistiques descriptives</div>', unsafe_allow_html=True)

tab_x, tab_y = st.tabs([
    f"Variable X — {x_col}",
    f"Variable Y — {y_col}" if y_col else "Variable Y (non sélectionnée)",
])

with tab_x:
    stats_x = descriptive_stats(df, x_col, var_types.get(x_col, "qualitative"))
    st.dataframe(stats_x, use_container_width=True, hide_index=True)

with tab_y:
    if y_col:
        stats_y = descriptive_stats(df, y_col, var_types.get(y_col, "qualitative"))
        st.dataframe(stats_y, use_container_width=True, hide_index=True)
    else:
        st.info("Sélectionnez une variable Y dans la sidebar pour voir ses statistiques.")

# ─────────────────────────────────────────────
#  SECTION 6 — VALEURS MANQUANTES (DÉTAIL)
# ─────────────────────────────────────────────
with st.expander("🔍 Détail des valeurs manquantes par colonne", expanded=False):
    na_df = (
        df_raw.isna().sum()
        .reset_index()
        .rename(columns={"index": "Colonne", 0: "Valeurs manquantes"})
    )
    na_df["% manquant"] = (na_df["Valeurs manquantes"] / len(df_raw) * 100).round(2).astype(str) + " %"
    na_df["Type"] = na_df["Colonne"].map(var_types)
    na_df = na_df[na_df["Valeurs manquantes"] > 0].sort_values("Valeurs manquantes", ascending=False)
    if na_df.empty:
        st.success("✅ Aucune valeur manquante détectée dans ce jeu de données !")
    else:
        st.dataframe(na_df, use_container_width=True, hide_index=True)
        # Mini bar chart des valeurs manquantes
        fig_na = px.bar(
            na_df, x="Colonne", y="Valeurs manquantes",
            color="Type",
            title="Valeurs manquantes par colonne",
            template=PLOTLY_THEME,
            color_discrete_sequence=PALETTE,
        )
        fig_na.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                             font=dict(color="#1A1F36"))
        st.plotly_chart(fig_na, use_container_width=True)

# ─────────────────────────────────────────────
#  SECTION 7 — TÉLÉCHARGEMENT DES DONNÉES FILTRÉES
# ─────────────────────────────────────────────
st.divider()
st.markdown('<div class="section-header">💾 Télécharger les données filtrées</div>', unsafe_allow_html=True)

col_dl1, col_dl2, _ = st.columns([1, 1, 4])

with col_dl1:
    csv_buffer = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Télécharger CSV",
        data=csv_buffer,
        file_name=f"donnees_filtrees_{uploaded_file.name.split('.')[0]}.csv",
        mime="text/csv",
    )

with col_dl2:
    xlsx_buffer = io.BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Données")
    xlsx_buffer.seek(0)
    st.download_button(
        label="⬇️ Télécharger Excel",
        data=xlsx_buffer,
        file_name=f"donnees_filtrees_{uploaded_file.name.split('.')[0]}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#9CA3AF;font-size:0.8rem;'>"
    "DataViz Studio · Propulsé par Streamlit & Plotly"
    "</p>",
    unsafe_allow_html=True,
)
