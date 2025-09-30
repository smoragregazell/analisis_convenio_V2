#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generador *fuerte* de data sintética con arquetipos muy marcados.

Uso:
  python sintetico_convenio_strong.py --out data/synthetic_cartera_strong.csv --n 500 --convenio COBATAB --seed 42
"""

import argparse
import numpy as np
import pandas as pd

# ----------------------------
# Utils
# ----------------------------
def months_between(date_from: pd.Timestamp, date_to: pd.Timestamp) -> int:
    if pd.isna(date_from) or pd.isna(date_to):
        return 0
    return int(date_to.to_period('M').ordinal - date_from.to_period('M').ordinal)

def _draw_from_list(rng, n, values, probs):
    p = np.array(probs, dtype=float); p = p / p.sum()
    return rng.choice(values, size=n, p=p)

def _dep_draw(rng, n, probs):
    # probs: P(0),P(1),P(2),P(>=3)
    vals = rng.choice([0,1,2,3], size=n, p=probs)
    vals = np.where(vals==3, rng.choice([3,4], size=n, p=[0.7,0.3]), vals)
    return vals.astype(float)

def _retencion_y_monto(rng, antig_m, periodos_ano, periodos_inst, capital):
    """
    Regla pedida:
      - Si antiguedad_credito <= 3, 5% de veces monto=0
      - 35% entre 40–74%, 35% entre 75–95%, 25% = 100%
    """
    n = len(capital)
    # esperadas
    ret_esp = ((antig_m / 12.0) * periodos_ano) - periodos_inst
    ret_esp = np.clip(ret_esp, 0, None)

    pct = np.zeros(n, dtype=float)

    young = antig_m <= 3
    choose_zero = (rng.random(n) < 0.05) & young
    pct = np.where(choose_zero, 0.0, pct)

    rem = ~choose_zero
    # categorías de no-cero: 0=40-74, 1=75-95, 2=100
    cats = rng.choice([0,1,2], size=rem.sum(), p=[0.35, 0.35, 0.30])
    pct_vals = np.zeros(rem.sum())
    pct_vals[cats==0] = rng.uniform(0.40, 0.74, size=(cats==0).sum())
    pct_vals[cats==1] = rng.uniform(0.75, 0.95, size=(cats==1).sum())
    pct_vals[cats==2] = 1.00
    pct[rem] = pct_vals

    ret_real = np.floor(np.maximum(0, ret_esp * pct)).astype(float)
    monto_retenido_total = np.minimum(capital, capital * pct).round(0).astype(float)
    return ret_esp.astype(float), ret_real, monto_retenido_total

# ----------------------------
# Generación fuerte (4 arquetipos)
# ----------------------------
def make_strong_dataset(n, convenio_id, seed=42):
    rng = np.random.default_rng(seed)
    today = pd.Timestamp("today").normalize()

    # Reparto por arquetipo
    pesos = np.array([0.25, 0.25, 0.25, 0.25])
    counts = (pesos * n).astype(int)
    while counts.sum() < n:
        counts[rng.integers(0, len(counts))] += 1

    sucursales = [f"SUC_{i:02d}" for i in range(1, 9)]
    dependencias = [f"DEP_{i:02d}" for i in range(1, 9)]
    vendedores = [f"VEN_{i:03d}" for i in range(1, 51)]

    # Definición de 4 arquetipos muy separados
    # (edad, antig_empleo en meses, capital, plazo, periodos, compra_deuda, etc.)
    ARCHES = [
        dict(  # 0: joven, empleo reciente, capital bajo-med, plazos 24–36
            edad=(24, 3, 20, 30),
            antig_emp=(8, 4, 0, 24),
            dep_probs=[0.45,0.35,0.15,0.05],
            estado_civil={"soltero":0.75,"casado":0.15,"union_libre":0.08,"divorciado":0.01,"viudo":0.01},
            escolaridad={"preparatoria":0.60,"licenciatura":0.30,"secundaria":0.08,"posgrado":0.02},
            periodos=( [12,24,26,52], [0.65,0.25,0.03,0.07] ),
            capital=(90000, 15000, 40000, 140000),
            plazos=( [24,30,36], [0.4,0.35,0.25] ),
            cd_prob=0.35, cd_rng=(0.20,0.60),
        ),
        dict(  # 1: adulto medio, empleo estable, capital medio, plazos 30–42
            edad=(38, 4, 30, 46),
            antig_emp=(60, 20, 24, 120),
            dep_probs=[0.25,0.40,0.25,0.10],
            estado_civil={"soltero":0.25,"casado":0.60,"union_libre":0.10,"divorciado":0.04,"viudo":0.01},
            escolaridad={"preparatoria":0.35,"licenciatura":0.50,"secundaria":0.10,"posgrado":0.05},
            periodos=( [12,24,26,52], [0.55,0.30,0.05,0.10] ),
            capital=(150000, 20000, 80000, 230000),
            plazos=( [30,36,42], [0.35,0.45,0.20] ),
            cd_prob=0.18, cd_rng=(0.10,0.40),
        ),
        dict(  # 2: senior, muy estable, capital alto, plazos 36–48
            edad=(58, 3, 50, 65),
            antig_emp=(150, 30, 84, 300),
            dep_probs=[0.55,0.30,0.12,0.03],
            estado_civil={"soltero":0.18,"casado":0.70,"union_libre":0.07,"divorciado":0.04,"viudo":0.01},
            escolaridad={"preparatoria":0.25,"licenciatura":0.50,"secundaria":0.10,"posgrado":0.15},
            periodos=( [12,24,26,52], [0.70,0.22,0.03,0.05] ),
            capital=(230000, 25000, 140000, 300000),
            plazos=( [36,42,48], [0.45,0.35,0.20] ),
            cd_prob=0.10, cd_rng=(0.10,0.30),
        ),
        dict(  # 3: mixto con compra de deuda frecuente, capital medio, plazos 18–36
            edad=(33, 5, 24, 45),
            antig_emp=(24, 10, 0, 72),
            dep_probs=[0.30,0.35,0.25,0.10],
            estado_civil={"soltero":0.40,"casado":0.40,"union_libre":0.15,"divorciado":0.04,"viudo":0.01},
            escolaridad={"preparatoria":0.40,"licenciatura":0.40,"secundaria":0.15,"posgrado":0.05},
            periodos=( [12,24,26,52], [0.50,0.35,0.05,0.10] ),
            capital=(130000, 20000, 70000, 220000),
            plazos=( [18,24,30,36], [0.20,0.35,0.25,0.20] ),
            cd_prob=0.45, cd_rng=(0.20,0.60),
        ),
    ]

    frames = []
    for k, cnt in enumerate(counts):
        sp = ARCHES[k]
        n_k = int(cnt)

        # edad y nacimiento
        edad = np.clip(np.round(rng.normal(sp["edad"][0], sp["edad"][1], size=n_k)).astype(int),
                       sp["edad"][2], sp["edad"][3])
        fecha_nacimiento = pd.to_datetime([
            pd.Timestamp(today.year - int(e), rng.integers(1,13), rng.integers(1,28)) for e in edad
        ])

        sexo = rng.choice(["M","F"], size=n_k, p=[0.5,0.5])

        def _draw_cat(dist):
            keys = list(dist.keys())
            p = np.array([dist[k] for k in keys], dtype=float)
            p /= p.sum()
            return rng.choice(keys, size=n_k, p=p)

        estado_civil = _draw_cat(sp["estado_civil"])
        escolaridad = _draw_cat(sp["escolaridad"])
        nacionalidad = rng.choice(["mx","otras"], size=n_k, p=[0.98,0.02])
        dependientes_economicos = _dep_draw(rng, n_k, sp["dep_probs"])

        antiguedad_empleo = np.clip(
            rng.normal(sp["antig_emp"][0], sp["antig_emp"][1], size=n_k),
            sp["antig_emp"][2], sp["antig_emp"][3]
        ).round(0).astype(float)

        # fechas apertura últimos 36 meses
        meses_atras = rng.integers(0, 36, size=n_k)
        fecha_apertura = pd.to_datetime([
            today - pd.DateOffset(months=int(m), days=int(rng.integers(0, 27)))
            for m in meses_atras
        ])
        antiguedad_credito = np.array([months_between(a, today) for a in fecha_apertura]).astype(float)

        # periodicidad
        periodos_vals, periodos_probs = sp["periodos"]
        periodos_por_ano = _draw_from_list(rng, n_k, periodos_vals, periodos_probs).astype(float)

        # capital / plazo / cuota
        capital = np.clip(rng.normal(sp["capital"][0], sp["capital"][1], size=n_k),
                          sp["capital"][2], sp["capital"][3]).round(0).astype(float)

        plazos_vals, plazos_probs = sp["plazos"]
        plazo = _draw_from_list(rng, n_k, plazos_vals, plazos_probs).astype(float)

        cuota = np.clip(capital / np.maximum(plazo, 1) * rng.uniform(1.03, 1.07, size=n_k),
                        1000, 20000).round(0).astype(float)

        periodos_instalacion = rng.choice([0,1,2], size=n_k, p=[0.8,0.17,0.03]).astype(float)

        # compra deuda
        compra_deuda = rng.random(n_k) < sp["cd_prob"]
        compra_deuda_pct = np.where(compra_deuda, rng.uniform(sp["cd_rng"][0], sp["cd_rng"][1], size=n_k), 0.0)
        compra_deuda_pct = np.round(compra_deuda_pct, 2)

        sucursal = rng.choice(sucursales, size=n_k)
        dependencia = rng.choice(dependencias, size=n_k)
        id_vendedor = rng.choice(vendedores, size=n_k)

        # desafiliado/activo (un poco más alto en el arquetipo 0 y 3)
        base_desaf = {0:0.08, 1:0.05, 2:0.03, 3:0.07}[k]
        desafiliado = rng.random(n_k) < base_desaf
        activo = ~desafiliado

        # reglas de retención + monto retenido total (como pediste)
        ret_esp, ret_real, monto_retenido_total = _retencion_y_monto(
            rng, antiguedad_credito, periodos_por_ano, periodos_instalacion, capital
        )
        numero_retenciones = ret_real.copy()

        df_k = pd.DataFrame({
            "convenio_id": np.array([convenio_id]*n_k),
            "credito_id": [f"CRED_{k+1:01d}_{i:06d}" for i in range(1, n_k+1)],
            "true_arquetipo": np.array([k]*n_k),

            "fecha_nacimiento": fecha_nacimiento,
            "sexo": sexo,
            "nacionalidad": nacionalidad,
            "estado_civil": estado_civil,
            "dependientes_economicos": dependientes_economicos,
            "antiguedad_empleo": antiguedad_empleo,
            "escolaridad": escolaridad,

            "capital": capital,
            "plazo": plazo,
            "cuota": cuota,
            "periodos_por_ano": periodos_por_ano,
            "fecha_apertura": fecha_apertura,

            "compra_deuda": compra_deuda,
            "compra_deuda_pct": compra_deuda_pct,

            "sucursal": sucursal,
            "id_vendedor": id_vendedor,
            "dependencia": dependencia,

            "antiguedad": antiguedad_credito,  # alias para el analizador
            "desafiliado": desafiliado,
            "activo": activo,

            "numero_retenciones": numero_retenciones,
            "retenciones_reales": ret_real,
            "periodos_instalacion": periodos_instalacion,

            "monto_retenido_total": monto_retenido_total
        })
        frames.append(df_k)

    df = pd.concat(frames, ignore_index=True)
    return df

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_cartera_strong.csv", help="Ruta de salida CSV")
    ap.add_argument("--n", type=int, default=500, help="Número de filas a generar (≈ múltiplo de 4)")
    ap.add_argument("--convenio", default="COBATAB", help="ID del convenio")
    ap.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    args = ap.parse_args()

    df = make_strong_dataset(args.n, args.convenio, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"✅ Data sintética *strong* generada: {args.out}")
    print(df.head(6))

if __name__ == "__main__":
    main()
