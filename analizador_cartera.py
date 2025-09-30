#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ============================================================
# Analizador de Cartera — KPIs + Clustering A/B (k-prototypes)
# 
# USO RÁPIDO
#   python analizador_cartera.py --csv data.csv [--sep ';'] [--k_a 3 --k_b 4]
#   # Auto-selección de K:
#   python analizador_cartera.py --csv data.csv --auto_k_a --auto_k_b
#
# SALIDAS
#   - kpis_convenio.json           # KPIs a nivel convenio
#   - clusters_A.json              # KPIs por cluster (Clustering A - desafiliación)
#   - clusters_B.json              # KPIs por cluster (Clustering B - mala paga)
#
# DEPENDENCIAS
#   pip install pandas numpy scikit-learn
#   # (opcional y recomendado para clustering mixto)
#   pip install kmodes
#
# NOTAS
#   - Si kmodes (k-prototypes) no está instalado, cae a KMeans + one-hot.
#   - La auto-selección de K usa:
#       (1) Costo del modelo por K (codo), y
#       (2) Silhouette con distancia de Gower (mixta).
#     Se elige el K entre 2..6 que maximiza un score combinado.
#   - La distancia de Gower se calcula sobre una muestra aleatoria (<=2000 filas)
#     para mantener buen desempeño.
# ============================================================
import os
import json
import argparse
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# Optional imports
try:
    from kmodes.kprototypes import KPrototypes
    _HAS_KPROTOTYPES = True
except Exception:
    _HAS_KPROTOTYPES = False
    warnings.warn("kmodes (k-prototypes) no está instalado. Se usará un fallback con KMeans + one-hot.", RuntimeWarning)

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

# ----------------------------
# Utils
# ----------------------------
def normalize_col(name: str) -> str:
    if name is None:
        return ""
    import unicodedata, re
    s = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode('ascii')
    s = s.lower().strip()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    s = re.sub(r'_+', '_', s).strip('_')
    return s

def ensure_columns(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df

def months_between(date_from: pd.Timestamp, date_to: pd.Timestamp) -> float:
    if pd.isna(date_from) or pd.isna(date_to):
        return np.nan
    return (date_to.to_period('M').ordinal - date_from.to_period('M').ordinal)

def safe_ratio(num, den):
    num = float(num) if pd.notna(num) else np.nan
    den = float(den) if pd.notna(den) else np.nan
    if den == 0 or pd.isna(den):
        return np.nan
    return num / den

def topn_or_other(series: pd.Series, n=20) -> pd.Series:
    if series.isna().all():
        return series
    top = series.value_counts(dropna=True).nlargest(n).index
    return series.where(series.isin(top), other="OTRAS")

# ----------------------------
# Loading & normalization
# ----------------------------
COL_RENAMES = {
    "credito_id": "credito_id",
    "fecha_nacimiento": "fecha_nacimiento",
    "sexo": "sexo",
    "nacionalidad": "nacionalidad",
    "estado_civil": "estado_civil",
    "dependientes_economicos": "dependientes_economicos",
    "antiguedad_empleo": "antiguedad_empleo",
    "escolaridad": "escolaridad",
    "capital": "capital",
    "plazo": "plazo",
    "cuota": "cuota",
    "periodos_por_ano": "periodos_por_ano",
    "periodos_por_anio": "periodos_por_ano",
    "periodos_por_a_o": "periodos_por_ano",
    "periodos_por_ano_": "periodos_por_ano",
    "periodos_por_ano1": "periodos_por_ano",
    "periodos_por_a\u00f1o": "periodos_por_ano",
    "fecha_apertura": "fecha_apertura",
    "compra_deuda": "compra_deuda",
    "compra_deuda_pct": "compra_deuda_pct",
    "reestructura_renovacion": "tipo_operacion",
    "tipo_operacion": "tipo_operacion",
    "sucursal": "sucursal",
    "id_vendedor": "id_vendedor",
    "dependencia": "dependencia",
    "antiguedad": "antiguedad_credito",
    "antiguedad_credito": "antiguedad_credito",
    "desafiliado": "desafiliado",
    "activo": "activo",
    "numero_retenciones": "numero_retenciones",
    "retenciones_reales": "retenciones_reales",
    "periodos_instalacion": "periodos_instalacion",
    "periodos_para_instalacion": "periodos_instalacion",
    "ingreso_mensual": "ingreso_mensual",
    "convenio_id": "convenio_id",
    "monto_recibido_total": "monto_recibido_total",
    "monto_retenido_total": "monto_recibido_total",  # sinonimo comun
    "monto_recibido": "monto_recibido_total",
    "monto_retenciones": "monto_recibido_total"
}

def load_and_normalize(csv_path: str, sep: Optional[str]=None) -> pd.DataFrame:
    seps = [sep] if sep else [",",";","|","\t"]
    last_err = None
    df = None
    for s in seps:
        try:
            df = pd.read_csv(csv_path, sep=s)
            break
        except Exception as e:
            last_err = e
    if df is None:
        raise RuntimeError(f"No se pudo leer el CSV: {last_err}")

    # Normalize column names
    df.columns = [normalize_col(c) for c in df.columns]

    # Map to canonical names
    mapped_cols = {}
    for c in df.columns:
        mapped_cols[c] = COL_RENAMES.get(c, c)
    df = df.rename(columns=mapped_cols)

    # Ensure expected columns exist (create if missing)
    expected = list(set(COL_RENAMES.values()))
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan

    # If convenio_id missing, assume 'UNICO'
    if "convenio_id" not in df.columns:
        df["convenio_id"] = "UNICO"
    df["convenio_id"] = df["convenio_id"].fillna("UNICO").astype(str)

    # Numeric types
    num_cols = ["capital","plazo","cuota","periodos_por_ano","compra_deuda_pct",
                "antiguedad_empleo","antiguedad_credito","numero_retenciones",
                "retenciones_reales","periodos_instalacion","ingreso_mensual",
                "dependientes_economicos","monto_recibido_total"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Dates
    for c in ["fecha_nacimiento","fecha_apertura"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Flags
    for c in ["compra_deuda","desafiliado","activo"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()
            df[c] = df[c].replace({"si":"true","sí":"true","1":"true","true":"true",
                                   "no":"false","0":"false","false":"false"})
            df[c] = df[c].map(lambda x: True if x=="true" else (False if x=="false" else np.nan))

    # Derivadas: edad
    if "edad" not in df.columns and "fecha_nacimiento" in df.columns:
        today = pd.Timestamp("today").normalize()
        birth_year  = df["fecha_nacimiento"].dt.year
        birth_month = df["fecha_nacimiento"].dt.month
        birth_day   = df["fecha_nacimiento"].dt.day

    # ¿Aún no cumple años este año?
        before_birthday = (birth_month > today.month) | (
            (birth_month == today.month) & (birth_day > today.day)
    )

        df["edad"] = (today.year - birth_year) - before_birthday.fillna(False).astype(int)
        df.loc[df["fecha_nacimiento"].isna(), "edad"] = np.nan

    # Derivadas: meses_desde_apertura
    if "fecha_apertura" in df.columns:
        today = pd.Timestamp("today").normalize()
        df["meses_desde_apertura"] = df["fecha_apertura"].apply(lambda d: months_between(d, today) if pd.notna(d) else np.nan)

    # retenciones_esperadas ~= (antiguedad_credito/12)*periodos_por_ano - periodos_instalacion
    if "antiguedad_credito" in df.columns and "periodos_por_ano" in df.columns:
        exp = (df["antiguedad_credito"] / 12.0) * df["periodos_por_ano"]
        if "periodos_instalacion" in df.columns:
            exp = exp - df["periodos_instalacion"].fillna(0)
        df["retenciones_esperadas"] = exp.clip(lower=0)
    else:
        df["retenciones_esperadas"] = np.nan

    return df

# ----------------------------
# KPI calculations
# ----------------------------
def compute_kpis_convenio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["retencion_real_pct_indiv"] = df.apply(
        lambda r: safe_ratio(r.get("retenciones_reales"), r.get("retenciones_esperadas")),
        axis=1
    )
    thresholds = [0.3, 0.6, 0.8]
    for t in thresholds:
        df[f"ratio_menor_{int(t*100)}"] = df["retencion_real_pct_indiv"] < t

    g = df.groupby(["convenio_id"], dropna=False)
    out = g.apply(lambda x: pd.Series({
        "clientes": x["credito_id"].nunique(),
        "activos": int(np.nansum(x["activo"] == True)),
        "cerrados": int(np.nansum(x["activo"] == False)),
        "desafiliados": int(np.nansum(x["desafiliado"] == True)),
        "desafiliacion_pct": safe_ratio(np.nansum(x["desafiliado"] == True), len(x)),
        "retenciones_real_pct_cartera": safe_ratio(np.nansum(x["monto_recibido_total"]), np.nansum(x["capital"])),
        "acreditados_ratio_recibido_lt_30": int(np.nansum(x["retencion_real_pct_indiv"] < 0.3)),
        "acreditados_ratio_recibido_lt_60": int(np.nansum(x["retencion_real_pct_indiv"] < 0.6)),
        "acreditados_ratio_recibido_lt_80": int(np.nansum(x["retencion_real_pct_indiv"] < 0.8)),
        "ticket_promedio_capital": float(np.nanmean(x["capital"])),
        "cuota_promedio": float(np.nanmean(x["cuota"])),
        "plazo_promedio": float(np.nanmean(x["plazo"]))
    })).reset_index()
    return out

# ----------------------------
# Clustering helpers
# ----------------------------
def prepare_features(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str], topn_cat: int=20) -> Tuple[pd.DataFrame, List[int]]:
    X = df[num_cols + cat_cols].copy()

    for c in num_cols:
        if c not in X.columns:
            X[c] = np.nan
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median())

    for c in cat_cols:
        if c not in X.columns:
            X[c] = np.nan
        X[c] = X[c].astype(object).where(~X[c].isna(), other="DESCONOCIDO").astype(str)
        X[c] = topn_or_other(X[c], n=topn_cat)

    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    return X, cat_idx

def run_kprototypes_or_fallback(X: pd.DataFrame, cat_idx: List[int], k: int=3, random_state: int=42) -> np.ndarray:
    if _HAS_KPROTOTYPES:
        print(f"[clustering] Usando K-Prototypes (k={k}, cat_idx={cat_idx})")
        model = KPrototypes(n_clusters=k, init='Huang', n_init=5, verbose=0, random_state=random_state)
        labels = model.fit_predict(X.to_numpy(), categorical=cat_idx)
        return labels
    else:
        print(f"[clustering] Fallback: KMeans + one-hot (k={k}, cat_idx={cat_idx})")
        if KMeans is None:
            raise RuntimeError("No hay ni kmodes (kprototypes) ni sklearn KMeans disponible.")
        X_enc = pd.get_dummies(X, columns=[X.columns[i] for i in cat_idx], dummy_na=False)
        k = min(k, max(1, len(X_enc)))
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        return km.fit_predict(X_enc.values)

def kpis_por_cluster(df_join: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    x = df_join.copy()
    x["retencion_real_pct_indiv"] = x.apply(
        lambda r: safe_ratio(r.get("retenciones_reales"), r.get("retenciones_esperadas")),
        axis=1
    )
    out = x.groupby(group_cols, dropna=False).apply(lambda g: pd.Series({
        "clientes": g["credito_id"].nunique(),
        "activos": int(np.nansum(g["activo"] == True)),
        "cerrados": int(np.nansum(g["activo"] == False)),
        "desafiliados": int(np.nansum(g["desafiliado"] == True)),
        "desafiliacion_pct": safe_ratio(np.nansum(g["desafiliado"] == True), len(g)),
        "retenciones_real_pct_cartera": safe_ratio(np.nansum(g["monto_recibido_total"]), np.nansum(g["capital"])),
        "acreditados_ratio_recibido_lt_30": int(np.nansum(g["retencion_real_pct_indiv"] < 0.3)),
        "acreditados_ratio_recibido_lt_60": int(np.nansum(g["retencion_real_pct_indiv"] < 0.6)),
        "acreditados_ratio_recibido_lt_80": int(np.nansum(g["retencion_real_pct_indiv"] < 0.8)),
        "ticket_promedio_capital": float(np.nanmean(g["capital"])),
        "cuota_promedio": float(np.nanmean(g["cuota"])),
        "plazo_promedio": float(np.nanmean(g["plazo"]))
    })).reset_index()
    return out

# ----------------------------
# Perfiles + Δpp vs convenio
# ----------------------------

def _pp(delta):
    """Convierte diferencia (fracción) a puntos porcentuales.
    Soporta escalar o Series.
    """
    if isinstance(delta, (pd.Series, np.ndarray, list)):
        s = pd.to_numeric(delta, errors="coerce")
        return s * 100.0
    return np.nan if pd.isna(delta) else float(delta) * 100.0


def _ratio(x, y):
    x = float(x) if pd.notna(x) else np.nan
    y = float(y) if pd.notna(y) else np.nan
    if y == 0 or pd.isna(y):
        return np.nan
    return x / y

def perfil_por_cluster(df, cluster_col, num_cols, cat_cols, topk=3):
    """
    Devuelve siempre un DataFrame con la col del cluster (cluster_col),
    aunque no haya num_cols o cat_cols. Usa crosstab para categorías
    (robusto; sin conflictos de índice/columnas).
    """
    # base: todos los clusters existentes
    base = df[[cluster_col]].drop_duplicates().reset_index(drop=True)

    # -------- numéricas: medianas por cluster --------
    perf_num = pd.DataFrame()
    if num_cols:
        cols_present = [c for c in num_cols if c in df.columns]
        if cols_present:
            perf_num = (
                df.groupby(cluster_col, dropna=False)[cols_present]
                  .median()
                  .add_suffix("_mediana")
                  .reset_index()
            )

    # -------- categóricas: % top-k (resto = OTRAS) por cluster --------
    def _cat_pct_table(frame: pd.DataFrame, clus_col: str, col: str, k: int) -> pd.DataFrame:
        s = frame[col].astype(object)
        s = s.where(s.notna(), other="DESCONOCIDO").astype(str)
        top = s.value_counts(dropna=False).nlargest(k).index
        s2 = s.where(s.isin(top), other="OTRAS")
        # crosstab: filas = cluster, columnas = categorías
        ct = pd.crosstab(frame[clus_col], s2, normalize="index", dropna=False)
        ct = ct.reset_index()
        ct.columns = [clus_col] + [f"{col}__{v}_pct" for v in ct.columns[1:]]
        return ct

    perf_cat = None
    if cat_cols:
        cols_present = [c for c in cat_cols if c in df.columns]
        if cols_present:
            # arrancamos del primero y vamos fusionando
            perf_cat = _cat_pct_table(df, cluster_col, cols_present[0], topk)
            for c in cols_present[1:]:
                perf_cat = perf_cat.merge(_cat_pct_table(df, cluster_col, c, topk),
                                          on=cluster_col, how="outer")

    # -------- merge robusto --------
    out = base.copy()
    if not perf_num.empty:
        out = out.merge(perf_num, on=cluster_col, how="left")
    if perf_cat is not None and not perf_cat.empty:
        out = out.merge(perf_cat, on=cluster_col, how="left")

    return out

def tabla_perfil_kpis(df_join, kpis_cluster, kpis_convenio, cluster_col, which="A"):
    """
    df_join: df base + columna cluster (cluster_a o cluster_b)
    kpis_cluster: salida de kpis_por_cluster para ese cluster
    kpis_convenio: salida de compute_kpis_convenio (una fila por convenio)
    which: "A" o "B" para saber qué num/cat usar en perfil
    """
    # elegir set de columnas para perfil
    if which == "A":
        num_cols = ["edad","antiguedad_empleo","dependientes_economicos"]
        cat_cols = ["sexo","nacionalidad","estado_civil","escolaridad"]
    else:
        num_cols = ["edad","antiguedad_empleo","capital","plazo","cuota","periodos_por_ano",
                    "antiguedad_credito","periodos_instalacion","dependientes_economicos"]
        cat_cols = ["sexo","estado_civil","escolaridad","compra_deuda","nacionalidad"]

    # perfil
    perfil = perfil_por_cluster(df_join, cluster_col, [c for c in num_cols if c in df_join.columns],
                                [c for c in cat_cols if c in df_join.columns])

    # KPIs por cluster
    k = kpis_cluster.copy()

    # Si vienen los conteos originales, los renombramos a count_*
    if "acreditados_ratio_recibido_lt_30" in k.columns:
        k["count_lt30"] = k["acreditados_ratio_recibido_lt_30"]
    if "acreditados_ratio_recibido_lt_60" in k.columns:
        k["count_lt60"] = k["acreditados_ratio_recibido_lt_60"]
    if "acreditados_ratio_recibido_lt_80" in k.columns:
        k["count_lt80"] = k["acreditados_ratio_recibido_lt_80"]

    # tasas “<X” convertir a % dentro del cluster
    for col_c, newcol in [
        ("acreditados_ratio_recibido_lt_30", "pct_lt30"),
        ("acreditados_ratio_recibido_lt_60", "pct_lt60"),
        ("acreditados_ratio_recibido_lt_80", "pct_lt80"),
    ]:
        if col_c in k.columns and "clientes" in k.columns:
            k[newcol] = k.apply(lambda r: _ratio(r[col_c], r["clientes"]), axis=1)

    # baseline convenio (por convenio_id)
    base = (
        kpis_convenio
        .loc[:, ["convenio_id","desafiliacion_pct","retenciones_real_pct_cartera"]]
        .rename(columns=lambda c: f"baseline__{c}" if c in ["desafiliacion_pct","retenciones_real_pct_cartera"] else c)
    )

    # Arranca de k (ya tiene convenio_id si kpis_por_cluster se llamó con ["convenio_id", cluster_col])
    x = k.copy()

    # Si por alguna razón k no trae 'convenio_id', lo traemos del df_join
    if "convenio_id" not in x.columns:
        mapping = df_join[["convenio_id", cluster_col]].drop_duplicates()
        x = x.merge(mapping, on=cluster_col, how="left")

    # Merge con baseline
    x = x.merge(base, on="convenio_id", how="left")

    # deltas en pp
    x["delta_pp__desafiliacion"] = _pp(x["desafiliacion_pct"] - x["baseline__desafiliacion_pct"])
    x["delta_pp__retenciones_real"] = _pp(x["retenciones_real_pct_cartera"] - x["baseline__retenciones_real_pct_cartera"])

    # seleccionar columnas finales “de negocio”
    cols_kpi = [
        "convenio_id", cluster_col, "clientes", "activos", "cerrados", "ticket_promedio_capital", "cuota_promedio", "plazo_promedio",
        "desafiliacion_pct","delta_pp__desafiliacion",
        "retenciones_real_pct_cartera","delta_pp__retenciones_real",
        # counts y porcentajes de los umbrales
        "count_lt30", "pct_lt30",
        "count_lt60", "pct_lt60",
        "count_lt80", "pct_lt80",
    ]
    keep_kpi = [c for c in cols_kpi if c in x.columns]
    # Asegura que 'perfil' trae la columna del cluster
    if cluster_col not in perfil.columns:
        # Como respaldo, intenta resetear índice si viniera como índice
        if perfil.index.name == cluster_col:
            perfil = perfil.reset_index()
        else:
            # crea un esqueleto vacío para no tronar
            perfil = df_join[[cluster_col]].drop_duplicates().reset_index(drop=True)

    tabla = x[keep_kpi].merge(perfil, on=cluster_col, how="left")

    # ordenar un poco
    orden = [c for c in [
        "convenio_id", cluster_col,
        "clientes", "activos", "cerrados",
        "ticket_promedio_capital", "cuota_promedio", "plazo_promedio",
        "desafiliacion_pct","delta_pp__desafiliacion",
        "retenciones_real_pct_cartera","delta_pp__retenciones_real",
        "count_lt30","pct_lt30",
        "count_lt60","pct_lt60",
        "count_lt80","pct_lt80",
    ] if c in tabla.columns]

    otras = [c for c in tabla.columns if c not in orden]
    tabla = tabla[orden + otras]

    return tabla

# ----------------------------
# Distancia de Gower y selección automática de K
# ----------------------------
from sklearn.metrics import silhouette_score

def _min_max_scale(col: np.ndarray) -> np.ndarray:
    c = col.astype(float)
    mn = np.nanmin(c)
    mx = np.nanmax(c)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx == mn:
        return np.zeros_like(c, dtype=float)
    c = (c - mn) / (mx - mn)
    c[np.isnan(c)] = 0.0
    return c

def gower_distance_matrix(X: pd.DataFrame, num_cols: List[str], cat_cols: List[str], sample_size: int = 2000, random_state: int = 42) -> Tuple[np.ndarray, pd.DataFrame]:
    """Calcula matriz de distancia de Gower sobre submuestra hasta sample_size.
    Devuelve (D, Xs) donde D es (m x m) y Xs la submuestra usada.
    """
    rng = np.random.default_rng(random_state)
    if len(X) > sample_size:
        idx = rng.choice(len(X), size=sample_size, replace=False)
        Xs = X.iloc[idx].reset_index(drop=True)
    else:
        Xs = X.reset_index(drop=True)

    num = Xs[num_cols].copy() if num_cols else pd.DataFrame(index=Xs.index)
    cat = Xs[cat_cols].copy() if cat_cols else pd.DataFrame(index=Xs.index)

    if not num.empty:
        for c in num.columns:
            num[c] = _min_max_scale(pd.to_numeric(num[c], errors="coerce").values)
        num_vals = num.values
    else:
        num_vals = None

    if not cat.empty:
        cat_vals = cat.astype(str).values
    else:
        cat_vals = None

    m = len(Xs)
    D = np.zeros((m, m), dtype=float)
    for i in range(m):
        if not num.empty:
            diff = np.abs(num_vals[i] - num_vals)
            num_sim = 1.0 - diff.mean(axis=1)
        else:
            num_sim = np.zeros(m)

        if not cat.empty:
            cat_sim = (cat_vals[i] == cat_vals).mean(axis=1)
        else:
            cat_sim = np.zeros(m)

        if not num.empty and not cat.empty:
            sim = 0.5 * num_sim + 0.5 * cat_sim
        elif not num.empty:
            sim = num_sim
        elif not cat.empty:
            sim = cat_sim
        else:
            sim = np.ones(m)

        D[i, :] = 1.0 - sim

    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2.0
    return D, Xs

def auto_select_k(X: pd.DataFrame, cat_idx: List[int], k_range: List[int], use_kprototypes: bool, random_state: int = 42) -> int:
    """Elige K usando costo (codo) + silhouette(Gower)."""
    cols = list(X.columns)
    cat_cols = [cols[i] for i in cat_idx]
    num_cols = [c for i, c in enumerate(cols) if i not in cat_idx]

    results = []

    # Precompute Gower distance on a sample
    try:
        Dg, Xs = gower_distance_matrix(X[num_cols + cat_cols], num_cols, cat_cols, sample_size=2000, random_state=random_state)
        gower_ready = True
    except Exception:
        gower_ready = False
        Dg, Xs = None, None

    X_enc = None
    if not use_kprototypes and KMeans is not None:
        X_enc = pd.get_dummies(X, columns=cat_cols, dummy_na=False)

    for k in k_range:
        if len(X) < k or k < 2:
            continue
        try:
            if use_kprototypes and _HAS_KPROTOTYPES:
                model = KPrototypes(n_clusters=k, init='Huang', n_init=3, verbose=0, random_state=random_state)
                labels = model.fit_predict(X.to_numpy(), categorical=cat_idx)
                cost = float(getattr(model, 'cost_', np.nan))
            else:
                if KMeans is None:
                    continue
                km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
                labels = km.fit_predict(X_enc.values if X_enc is not None else X.values)
                cost = float(getattr(km, 'inertia_', np.nan))

            sil = np.nan
            if gower_ready:
                # recompute smaller Gower over random subset to align shapes
                m = min(len(X), len(Xs), 1000)
                X_subset = X.sample(n=m, random_state=random_state)
                D_small, X_small = gower_distance_matrix(X_subset[num_cols + cat_cols], num_cols, cat_cols, sample_size=m, random_state=random_state)
                labels_small = pd.Series(labels, index=X.index).loc[X_subset.index].values
                if len(np.unique(labels_small)) > 1:
                    sil = float(silhouette_score(D_small, labels_small, metric="precomputed"))
            results.append((k, cost, sil))
        except Exception:
            continue

    if not results:
        return 3

    ks, costs, sils = zip(*results)
    costs = np.array(costs, dtype=float)
    sils = np.array([np.nan if s is None else s for s in sils], dtype=float)

    # ---- normalización de coste (↓) a score (↑) ----
    c_min, c_max = np.nanmin(costs), np.nanmax(costs)
    cost_score = 1.0 - (costs - c_min) / (c_max - c_min + 1e-9)

    # ---- normalización de silhouette (↑ mejor) ----
    s_valid = np.where(np.isnan(sils), 0.0, sils)  # si todo es NaN, queda todo 0
    s_min, s_max = np.nanmin(s_valid), np.nanmax(s_valid)
    if s_max - s_min < 1e-12:
        sil_score = np.zeros_like(s_valid)
    else:
        sil_score = (s_valid - s_min) / (s_max - s_min + 1e-9)

    # ---- score combinado ----
    combined = 0.5 * cost_score + 0.5 * sil_score
    best_idx = int(np.nanargmax(combined))

    # --- DEBUG opcional: imprime tabla de evaluación por K ---
    print("\n[K auto] resumen:")
    print("K | cost(norm ↑=mejor) | silhouette | combinado")
    for k, csc, s, cs in zip(ks, cost_score, sils, combined):
        s_show = "nan" if np.isnan(s) else f"{s:.4f}"
        print(f"{k:>1} | {csc:.4f}             | {s_show:>7}   | {cs:.4f}")
    print(f"→ K elegido: {ks[best_idx]}\n")
    # ---------------------------------------------------------

    return int(ks[best_idx])


# ----------------------------
# Clustering A — desafiliación
# ----------------------------
# Numéricas: edad, antiguedad_empleo, dependientes_economicos
# Categóricas: sexo, nacionalidad, estado_civil, escolaridad
CLUST_A_NUM = ["edad","antiguedad_empleo","dependientes_economicos"]
CLUST_A_CAT = ["sexo","nacionalidad","estado_civil","escolaridad"]

def clustering_A(df: pd.DataFrame, k: int=3) -> pd.DataFrame:
    X, cat_idx = prepare_features(df,
                                  num_cols=[c for c in CLUST_A_NUM if c in df.columns],
                                  cat_cols=[c for c in CLUST_A_CAT if c in df.columns])
    labels = run_kprototypes_or_fallback(X, cat_idx, k=k)
    res = df[["convenio_id","credito_id"]].copy()
    res["cluster_a"] = labels
    return res

# ----------------------------
# Clustering B — mala paga
# ----------------------------
# Numéricas: edad, antiguedad_empleo, capital, plazo, cuota, periodos_por_ano,
#            antiguedad_credito, compra_deuda_pct, periodos_instalacion, dependientes_economicos
# Categóricas: sexo, estado_civil, escolaridad, compra_deuda, sucursal, dependencia, nacionalidad
CLUST_B_NUM = ["edad","antiguedad_empleo","capital","plazo","cuota","periodos_por_ano","antiguedad_credito","periodos_instalacion","dependientes_economicos"]
CLUST_B_CAT = ["sexo","estado_civil","escolaridad","compra_deuda","nacionalidad"]

def clustering_B(df: pd.DataFrame, k: int=3) -> pd.DataFrame:
    X, cat_idx = prepare_features(df,
                                  num_cols=[c for c in CLUST_B_NUM if c in df.columns],
                                  cat_cols=[c for c in CLUST_B_CAT if c in df.columns])
    labels = run_kprototypes_or_fallback(X, cat_idx, k=k)
    res = df[["convenio_id","credito_id"]].copy()
    res["cluster_b"] = labels
    return res

# ----------------------------
# Radar (diagrama de araña) — desempeño vs baseline
# ----------------------------
def _ensure_pct_cols(df):
    """Si no existen pct_lt30/60/80, los crea a partir de conteos / clientes."""
    if df is None or df.empty or "clientes" not in df.columns:
        return df
    out = df.copy()
    mapping = [
        ("acreditados_ratio_recibido_lt_30", "pct_lt30"),
        ("acreditados_ratio_recibido_lt_60", "pct_lt60"),
        ("acreditados_ratio_recibido_lt_80", "pct_lt80"),
    ]
    for c_count, c_pct in mapping:
        if c_pct not in out.columns and c_count in out.columns:
            out[c_pct] = out[c_count] / out["clientes"].replace(0, np.nan)
    return out

def _norm_with_ref(series, ref_min, ref_max, invert=False):
    s = pd.Series(series, dtype=float)
    if invert:
        s = 1.0 - s
    mn, mx = ref_min, ref_max
    if not np.isfinite(mn) or not np.isfinite(mx) or mx == mn:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return (s - mn) / (mx - mn)

def save_radar_images(kpis_df, cluster_col, kpis_convenio,
                      metrics, invert=None, title_prefix="Clusters",
                      out_dir="radars"):
    """
    Guarda un PNG por cluster con radar de KPIs normalizados [0..1] (más afuera = mejor).
    - metrics: columnas a graficar (ej: ["retenciones_real_pct_cartera","desafiliacion_pct","pct_lt30","pct_lt60","pct_lt80"])
    - invert: set/list de columnas de "riesgo" a invertir para que afuera sea mejor.
    """
    invert = set(invert or [])
    kdf = _ensure_pct_cols(kpis_df).copy()
    base = _ensure_pct_cols(kpis_convenio.copy())

    # preparar ref min/max por métrica (incluye baseline)
    ref = {}
    for m in metrics:
        vals = []
        if m in kdf.columns:
            vals += list(kdf[m].astype(float))
        if m in base.columns:
            vals += list(base[m].astype(float))
        v = pd.Series(vals, dtype=float)
        if m in invert:
            v = 1.0 - v
        if v.notna().any():
            ref[m] = (np.nanmin(v), np.nanmax(v))
        else:
            ref[m] = (0.0, 1.0)  # placeholder

    # preparar ángulos
    import matplotlib.pyplot as plt  # import local para no requerirlo si no se usa
    labels = metrics
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    os.makedirs(out_dir, exist_ok=True)

    clusters = sorted(kdf[cluster_col].dropna().unique().tolist())
    for cl in clusters:
        row = kdf[kdf[cluster_col] == cl].iloc[0]
        # baseline: si hay un solo convenio, usa ese; si hay varios, toma el primero (o podrías filtrar por convenio del cluster)
        base_row = base.iloc[0] if len(base) else None

        vals = []
        bvals = []
        for m in metrics:
            # normaliza con ref
            rmin, rmax = ref[m]
            val_norm = _norm_with_ref(pd.Series([row.get(m, np.nan)]), rmin, rmax, invert=(m in invert)).iloc[0]
            vals.append(val_norm)
            if base_row is not None:
                bval_norm = _norm_with_ref(pd.Series([base_row.get(m, np.nan)]), rmin, rmax, invert=(m in invert)).iloc[0]
            else:
                bval_norm = np.nan
            bvals.append(bval_norm)

        vals = np.array(vals, dtype=float)
        bvals = np.array(bvals, dtype=float)
        vals = np.concatenate([vals, vals[:1]])
        bvals = np.concatenate([bvals, bvals[:1]])

        fig = plt.figure()
        ax = plt.subplot(111, polar=True)

        # baseline (dashed)
        ax.plot(angles, bvals, linewidth=2, linestyle='dashed')
        ax.fill(angles, bvals, alpha=0.10)

        # cluster
        ax.plot(angles, vals, linewidth=2)
        ax.fill(angles, vals, alpha=0.25)

        ax.set_thetagrids(angles[:-1] * 180/np.pi, labels)
        ax.set_ylim(0, 1)
        title = f"{title_prefix} | {cluster_col}={cl}"
        if "convenio_id" in kdf.columns:
            convs = kdf.loc[kdf[cluster_col]==cl, "convenio_id"].astype(str).unique()
            if len(convs):
                title = f"{title} | convenio={convs[0]}"
        ax.set_title(title)
        plt.tight_layout()

        out_path = os.path.join(out_dir, f"radar_{cluster_col}_{cl}.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

# ----------------------------
# Scatter 2D de clusters (A/B) con reducción de dimensionalidad
# ----------------------------
def _build_matrix_for_embed(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]):
    """Devuelve matriz numérica lista para embed: num (escaladas) + cat (one-hot)."""
    from sklearn.preprocessing import OneHotEncoder, RobustScaler
    from sklearn.compose import ColumnTransformer
    from packaging import version
    import sklearn

    cols_present_num = [c for c in num_cols if c in df.columns]
    cols_present_cat = [c for c in cat_cols if c in df.columns]

    # convertir categóricas a string (sin NaN)
    X = df[cols_present_num + cols_present_cat].copy()
    for c in cols_present_cat:
        X[c] = X[c].astype(object).where(X[c].notna(), other="DESCONOCIDO").astype(str)

    # pipeline columnas
    transformers = []
    if cols_present_num:
        transformers.append(("num", RobustScaler(), cols_present_num))
    if cols_present_cat:
            try:
                # scikit-learn >= 1.2
                ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                # scikit-learn < 1.2
                ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
            transformers.append(("cat", ohe, cols_present_cat))

    if not transformers:
        raise RuntimeError("No hay columnas válidas para generar el embedding (numéricas ni categóricas).")

    ct = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
    Z = ct.fit_transform(X)   # matriz densa
    return Z

def _reduce_2d(Z: np.ndarray, random_state: int = 42):
    """Intenta UMAP → t-SNE → PCA y regresa embedding 2D."""
    # 1) UMAP
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=random_state, n_neighbors=30, min_dist=0.1)
        return reducer.fit_transform(Z), "umap"
    except Exception:
        pass
    # 2) t-SNE
    try:
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, random_state=random_state, init="random", learning_rate="auto", perplexity=30)
        return tsne.fit_transform(Z), "tsne"
    except Exception:
        pass
    # 3) PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=random_state)
    return pca.fit_transform(Z), "pca"

def save_cluster_scatter(df_join: pd.DataFrame,
                         cluster_col: str,
                         num_cols: List[str],
                         cat_cols: List[str],
                         out_path: str,
                         sample: int = 2000,
                         random_state: int = 42,
                         title: str = ""):
    """
    Genera un scatter 2D (PNG) coloreado por cluster.
    - df_join: df base + columna de cluster (cluster_a o cluster_b)
    - num_cols / cat_cols: mismas features que usaste en el clustering
    - sample: submuestreo para datasets grandes
    """
    import matplotlib.pyplot as plt
    import os

    if cluster_col not in df_join.columns:
        raise RuntimeError(f"No se encontró la columna {cluster_col} en df_join.")

    # Submuestra (para velocidad)
    df_plot = df_join.copy()
    if len(df_plot) > sample:
        df_plot = df_plot.sample(n=sample, random_state=random_state)

    # Construir matriz y reducir a 2D
    Z = _build_matrix_for_embed(df_plot, num_cols, cat_cols)
    emb, how = _reduce_2d(Z, random_state=random_state)

    # Plot
    fig, ax = plt.subplots()
    clusters = sorted(pd.Series(df_plot[cluster_col]).dropna().unique().tolist())
    for cl in clusters:
        m = df_plot[cluster_col] == cl
        ax.scatter(emb[m, 0], emb[m, 1], s=15, alpha=0.6, label=f"{cluster_col}={cl}")

    ax.set_xlabel(f"comp-1 ({how})")
    ax.set_ylabel(f"comp-2 ({how})")
    if not title:
        title = f"Distribución 2D — {cluster_col} ({how})"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, markerscale=1.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

# ----------------------------
# Orchestrator
# ----------------------------
def run_pipeline(csv_path: str, sep: Optional[str], k_a: int, k_b: int,
                 out_kpis_path: str, out_clusters_a_path: str, out_clusters_b_path: str,
                 auto_k_a: bool=False, auto_k_b: bool=False) -> None:
    df = load_and_normalize(csv_path, sep=sep)

    # KPIs por convenio (monetarios)
    kpis_conv = compute_kpis_convenio(df)

    # Clustering A
    if auto_k_a:
        Xa, cat_idx_a = prepare_features(df, [c for c in CLUST_A_NUM if c in df.columns], [c for c in CLUST_A_CAT if c in df.columns])
        k_a = auto_select_k(Xa, cat_idx_a, list(range(2,7)), use_kprototypes=_HAS_KPROTOTYPES)
        print(f"[auto_k_a] K seleccionado: {k_a}")
    cl_a = clustering_A(df, k=k_a)
    df_a = df.merge(cl_a, on=["convenio_id","credito_id"], how="left")
    kpis_a = kpis_por_cluster(df_a, group_cols=["convenio_id","cluster_a"])

    # Clustering B
    if auto_k_b:
        Xb, cat_idx_b = prepare_features(df, [c for c in CLUST_B_NUM if c in df.columns], [c for c in CLUST_B_CAT if c in df.columns])
        k_b = auto_select_k(Xb, cat_idx_b, list(range(2,7)), use_kprototypes=_HAS_KPROTOTYPES)
        print(f"[auto_k_b] K seleccionado: {k_b}")
    cl_b = clustering_B(df, k=k_b)
    df_b = df.merge(cl_b, on=["convenio_id","credito_id"], how="left")
    kpis_b = kpis_por_cluster(df_b, group_cols=["convenio_id","cluster_b"])

    # Export JSONs
    kpis_conv.to_json(out_kpis_path, orient="records", force_ascii=False, indent=2)
    kpis_a.to_json(out_clusters_a_path, orient="records", force_ascii=False, indent=2)
    kpis_b.to_json(out_clusters_b_path, orient="records", force_ascii=False, indent=2)

    # Exportar perfiles con KPIs y deltas (A y B)
    perfilA = tabla_perfil_kpis(df_a, kpis_a, kpis_conv, "cluster_a", which="A")
    perfilB = tabla_perfil_kpis(df_b, kpis_b, kpis_conv, "cluster_b", which="B")
    perfilA.to_json("perfil_A.json", orient="records", force_ascii=False, indent=2)
    perfilB.to_json("perfil_B.json", orient="records", force_ascii=False, indent=2)
    print("- Perfil A: perfil_A.json")
    print("- Perfil B: perfil_B.json")



    # --- Asignación crédito -> cluster (A y B) ---
    asignacion = df[["convenio_id","credito_id"]].drop_duplicates() \
        .merge(cl_a, on=["convenio_id","credito_id"], how="left") \
        .merge(cl_b, on=["convenio_id","credito_id"], how="left")
    asignacion["fecha_reporte"] = pd.Timestamp("today").normalize().strftime("%Y-%m-%d")
    asignacion["k_a"] = k_a; asignacion["k_b"] = k_b
    asignacion.to_json("asignacion_clusters.json", orient="records", force_ascii=False, indent=2)
    print("- Asignación crédito→cluster: asignacion_clusters.json")
# --- Radars por cluster (A y B) ---
    metrics = ["retenciones_real_pct_cartera", "desafiliacion_pct", "pct_lt30", "pct_lt60", "pct_lt80"]
    invert = {"desafiliacion_pct", "pct_lt30", "pct_lt60", "pct_lt80"}  # métricas de “riesgo”: más chico = mejor

    # Asegura que los %ltX se calculen si vienen como conteos
    # (save_radar_images ya los calcula con _ensure_pct_cols, así que no necesitas nada extra)

# Ejercicio A
    save_radar_images(
        kpis_df=kpis_a,
        cluster_col="cluster_a",
        kpis_convenio=kpis_conv,
        metrics=metrics,
        invert=invert,
        title_prefix="Ejercicio A (Desafiliación)",
        out_dir="radars_A"
    )

    # Ejercicio B
    save_radar_images(
        kpis_df=kpis_b,
        cluster_col="cluster_b",
        kpis_convenio=kpis_conv,
        metrics=metrics,
        invert=invert,
        title_prefix="Ejercicio B (Mala paga)",
        out_dir="radars_B"
    )

 # ---------------- Scatter 2D de clusters (A y B) -------------
    try:
        save_cluster_scatter(
            df_join=df_a,
            cluster_col="cluster_a",
            num_cols=[c for c in CLUST_A_NUM if c in df_a.columns],
            cat_cols=[c for c in CLUST_A_CAT if c in df_a.columns],
            out_path="plots/scatter_clusters_A.png",
            sample=2000,
            title="Clusters A (Desafiliación)"
        )
        print("- Scatter clusters A: plots/scatter_clusters_A.png")
    except Exception as e:
        print(f"[WARN] No se pudo generar scatter A: {e}")

    try:
        save_cluster_scatter(
            df_join=df_b,
            cluster_col="cluster_b",
            num_cols=[c for c in CLUST_B_NUM if c in df_b.columns],
            cat_cols=[c for c in CLUST_B_CAT if c in df_b.columns],
            out_path="plots/scatter_clusters_B.png",
            sample=2000,
            title="Clusters B (Mala paga)"
        )
        print("- Scatter clusters B: plots/scatter_clusters_B.png")
    except Exception as e:
        print(f"[WARN] No se pudo generar scatter B: {e}")

    # ---------------- Asignación crédito -> cluster --------------
    asignacion = df[["convenio_id","credito_id"]].drop_duplicates() \
        .merge(cl_a, on=["convenio_id","credito_id"], how="left") \
        .merge(cl_b, on=["convenio_id","credito_id"], how="left")
    asignacion["fecha_reporte"] = pd.Timestamp("today").normalize().strftime("%Y-%m-%d")
    asignacion["k_a"] = k_a
    asignacion["k_b"] = k_b
    asignacion.to_json("asignacion_clusters.json", orient="records", force_ascii=False, indent=2)
    print("- Asignación crédito→cluster: asignacion_clusters.json")

    print("Listo ✅")
    print(f"- KPIs convenio: {out_kpis_path}")
    print(f"- Clusters A (KPIs por cluster): {out_clusters_a_path}")
    print(f"- Clusters B (KPIs por cluster): {out_clusters_b_path}")

def main():
    parser = argparse.ArgumentParser(description="Analizador de cartera (KPIs y clusterings A/B) desde CSV.")
    parser.add_argument("--csv", required=True, help="Ruta al CSV de cartera")
    parser.add_argument("--sep", default=None, help="Separador del CSV (opcional). Si no se indica, se intentan varios.")
    parser.add_argument("--k_a", type=int, default=3, help="Número de clusters para A (desafiliación)")
    parser.add_argument("--k_b", type=int, default=3, help="Número de clusters para B (mala paga)")
    parser.add_argument("--auto_k_a", action="store_true", help="Seleccionar K automáticamente para A")
    parser.add_argument("--auto_k_b", action="store_true", help="Seleccionar K automáticamente para B")
    parser.add_argument("--out_kpis", default="kpis_convenio.json", help="Archivo JSON de salida KPIs convenio")
    parser.add_argument("--out_a", default="clusters_A.json", help="Archivo JSON de salida KPIs por cluster A")
    parser.add_argument("--out_b", default="clusters_B.json", help="Archivo JSON de salida KPIs por cluster B")
    args = parser.parse_args()

    run_pipeline(args.csv, args.sep, args.k_a, args.k_b, args.out_kpis, args.out_a, args.out_b,
                 auto_k_a=args.auto_k_a, auto_k_b=args.auto_k_b)

if __name__ == "__main__":
    main()