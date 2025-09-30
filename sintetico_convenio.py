#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generador de data sintética para un convenio (compatible con analizador_cartera.py)
- retenciones_reales = CONTEO de retenciones
- monto_retenido_total = MONTO cobrado con regla:
    * si antiguedad_credito <= 3 meses: 5% de casos en 0
    * resto (y todos >3m): ratio sobre capital con:
        - 35% ~ U[0.40, 0.74]
        - 35% ~ U[0.75, 0.95]
        - 25% = 1.00 (100%)
  (Las proporciones 35/35/25 se NORMALIZAN para sumar 1.0 al muestrear.)
- cuota = monto por PERIODO de pago (según periodos_por_ano)

Uso:
  python sintetico_convenio.py --out data/synthetic_cartera.csv --n 1200 --convenio COBATAB --seed 42
"""

import argparse
import numpy as np
import pandas as pd

def months_between(date_from: pd.Timestamp, date_to: pd.Timestamp) -> int:
    if pd.isna(date_from) or pd.isna(date_to):
        return 0
    return int(date_to.to_period('M').ordinal - date_from.to_period('M').ordinal)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="synthetic_cartera.csv", help="Ruta de salida CSV")
    parser.add_argument("--n", type=int, default=1200, help="Número de filas a generar")
    parser.add_argument("--convenio", default="COBATAB", help="ID del convenio")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n = args.n
    today = pd.Timestamp("today").normalize()

    # Catálogos básicos
    sexos = ["M","F"]
    estados_civiles = ["soltero","casado","divorciado","union_libre","viudo"]
    escolaridades = ["secundaria","preparatoria","licenciatura","posgrado"]
    nacionalidades = ["mx","otras"]
    sucursales = [f"SUC_{i:02d}" for i in range(1, 26)]
    dependencias = [f"DEP_{i:02d}" for i in range(1, 31)]
    vendedores = [f"VEN_{i:03d}" for i in range(1, 201)]
    periodos_anuales = np.array([12, 24, 26, 52])  # mensual, quincenal, catorcenal, semanal

    # ---- Variables base por persona ----
    edad = rng.integers(22, 66, size=n)
    edad = np.where(rng.random(n) < 0.6, rng.integers(28, 46, size=n), edad)
    fecha_nacimiento = pd.to_datetime(
        [pd.Timestamp(today.year - int(e), rng.integers(1,13), rng.integers(1,28)) for e in edad]
    )

    sexo = rng.choice(sexos, size=n, p=[0.5, 0.5])
    estado_civil = rng.choice(estados_civiles, size=n, p=[0.4, 0.45, 0.05, 0.08, 0.02])
    escolaridad = rng.choice(escolaridades, size=n, p=[0.15, 0.35, 0.40, 0.10])
    nacionalidad = rng.choice(nacionalidades, size=n, p=[0.97, 0.03])
    dependientes_economicos = rng.choice([0,1,2,3,4], size=n, p=[0.35,0.30,0.22,0.10,0.03]).astype(float)

    # Antigüedad en empleo (meses)
    antiguedad_empleo = np.clip(rng.gamma(shape=4.0, scale=12.0, size=n), 0, 360).round(0)

    # ---- Producto / crédito ----
    meses_atras = rng.integers(0, 36, size=n)
    fecha_apertura = pd.to_datetime([
        today - pd.DateOffset(months=int(m), days=int(rng.integers(0, 27)))
        for m in meses_atras
    ])

    antiguedad_credito = np.array([months_between(a, today) for a in fecha_apertura]).astype(float)
    periodos_por_ano = rng.choice(periodos_anuales, size=n, p=[0.55, 0.30, 0.05, 0.10]).astype(float)

    # capital (monto) — distribución lognormal acotada
    capital = np.exp(rng.normal(np.log(120000), 0.6, size=n))
    capital = np.clip(capital, 30000, 300000).round(0)

    # plazo (meses)
    plazo = rng.choice([12, 18, 24, 30, 36, 42, 48], size=n,
                       p=[0.08,0.12,0.25,0.20,0.22,0.08,0.05]).astype(float)

    # cuota por PERIODO de pago:
    cuota_mensual_aprox = capital / np.maximum(plazo, 1) * rng.uniform(1.02, 1.08, size=n)
    cuota = (cuota_mensual_aprox * (12.0 / periodos_por_ano))
    cuota = np.clip(cuota, 500, 20000).round(0)

    # periodos de instalación (0-2)
    periodos_instalacion = rng.choice([0,1,2], size=n, p=[0.7, 0.25, 0.05]).astype(float)

    # compra de deuda
    compra_deuda = rng.choice([True, False], size=n, p=[0.22, 0.78])
    compra_deuda_pct = np.where(compra_deuda, rng.uniform(0.10, 0.60, size=n), 0.0)
    compra_deuda_pct = np.round(compra_deuda_pct, 2)

    # Sucursal / dependencia / vendedor
    sucursal = rng.choice(sucursales, size=n)
    dependencia = rng.choice(dependencias, size=n)
    id_vendedor = rng.choice(vendedores, size=n)

    # Activo / desafiliado (simplificado)
    base_p_desaf = 0.05 + 0.07*(antiguedad_empleo < 12) + 0.04*(edad < 26)
    base_p_desaf = np.clip(base_p_desaf, 0.02, 0.25)
    desafiliado = rng.random(n) < base_p_desaf
    activo = ~(desafiliado)

    # Retenciones esperadas (CONTEO)
    ret_esp = ((antiguedad_credito / 12.0) * periodos_por_ano) - periodos_instalacion
    ret_esp = np.clip(ret_esp, 0, None)

    # Retenciones reales (CONTEO) con bandas de cumplimiento
    band = rng.choice([0,1,2], size=n, p=[0.20, 0.55, 0.25])
    coef = np.where(band==0, rng.uniform(0.4, 0.7, size=n),
             np.where(band==1, rng.uniform(0.7, 0.95, size=n),
                                 rng.uniform(0.95, 1.05, size=n)))
    coef *= (1.0 - 0.2*(compra_deuda_pct > 0.4))  # penaliza compras de deuda altas

    retenciones_reales = np.floor(np.maximum(0, ret_esp * coef)).astype(float)
    numero_retenciones = retenciones_reales.copy()

    # ------------------------
    # MONTO cobrado con reglas
    # ------------------------
    ratio = np.empty(n, dtype=float)

    mask_young = antiguedad_credito <= 3.0
    idx_young = np.where(mask_young)[0]
    idx_other = np.where(~mask_young)[0]

    # 1) En jóvenes (<=3m): 5% en 0 (redondeo seguro)
    zero_count = int(round(0.05 * len(idx_young)))
    zero_count = min(zero_count, len(idx_young))
    zero_idx = rng.choice(idx_young, size=zero_count, replace=False) if zero_count > 0 else np.array([], dtype=int)
    ratio[zero_idx] = 0.0

    # helper: asignar categorías 35/35/25 normalizadas a 1.0 y muestrear
    def assign_nonzero(sub_idx):
        m = len(sub_idx)
        if m == 0:
            return
        base_p = np.array([0.35, 0.35, 0.25], dtype=float)
        p = base_p / base_p.sum()  # normaliza a 1.0
        cats = rng.choice([0, 1, 2], size=m, p=p)
        vals = np.empty(m, dtype=float)
        low = cats == 0
        mid = cats == 1
        full = cats == 2
        vals[low] = rng.uniform(0.40, 0.74, size=low.sum())
        vals[mid] = rng.uniform(0.75, 0.95, size=mid.sum())
        vals[full] = 1.00
        ratio[sub_idx] = vals

    # 2) Jóvenes no-zero → 35/35/25 normalizado sobre el 95% restante
    idx_young_nonzero = np.setdiff1d(idx_young, zero_idx, assume_unique=False)
    assign_nonzero(idx_young_nonzero)

    # 3) Mayores de 3m → 35/35/25 normalizado
    assign_nonzero(idx_other)

    # monto = ratio * capital (capado por seguridad)
    monto_retenido_total = (ratio * capital).astype(float)
    monto_retenido_total = np.minimum(monto_retenido_total, capital).astype(float)

    # IDs
    credito_id = [f"CRED_{i:06d}" for i in range(1, n+1)]
    convenio_id = np.array([args.convenio]*n)

    # DataFrame final
    df = pd.DataFrame({
        "convenio_id": convenio_id,
        "credito_id": credito_id,
        "fecha_nacimiento": fecha_nacimiento,
        "sexo": sexo,
        "nacionalidad": nacionalidad,
        "estado_civil": estado_civil,
        "dependientes_economicos": dependientes_economicos,
        "antiguedad_empleo": antiguedad_empleo,
        "escolaridad": escolaridad,
        "capital": capital,
        "plazo": plazo,
        "cuota": cuota,  # por periodo de pago
        "periodos_por_ano": periodos_por_ano,
        "fecha_apertura": fecha_apertura,
        "compra_deuda": compra_deuda,
        "compra_deuda_pct": compra_deuda_pct,
        # "tipo_operacion": rng.choice(["nuevo","renovacion","reestructura"], size=n, p=[0.75,0.15,0.10]),
        "sucursal": sucursal,
        "id_vendedor": id_vendedor,
        "dependencia": dependencia,
        "antiguedad": antiguedad_credito,  # alias que mapea a antiguedad_credito
        "desafiliado": desafiliado,
        "activo": activo,
        "numero_retenciones": numero_retenciones,   # CONTEO
        "retenciones_reales": retenciones_reales,   # CONTEO
        "monto_retenido_total": monto_retenido_total,  # MONTO (cumple reglas)
        "periodos_instalacion": periodos_instalacion
    })

    df.to_csv(args.out, index=False)
    print(f"✅ Data sintética generada: {args.out}")
    print(df.head(5))

if __name__ == "__main__":
    main()
