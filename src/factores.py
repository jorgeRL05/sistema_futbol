"""
Factores adicionales de fuerza: valor de mercado, meteorologia, altitud e
incertidumbre de los ratings.

1) VALOR DE MERCADO
   La literatura (p. ej. Peeters 2018, "Testing the Wisdom of Crowds";
   Muller/Simons/Weinmann 2017) muestra que el (log del) valor de mercado de
   la plantilla es un predictor de resultados comparable a los ratings.
   En lugar de fijar un peso a ojo:
     - se ajusta por MINIMOS CUADRADOS la regresion  Elo ~ a + b*log(VM)
       sobre los 16 equipos vivos (se calcula en codigo y se reporta R^2);
     - el Elo implicado por el mercado es  S_vm = a + b*log(VM);
     - la fuerza compuesta es la mezcla  S = (1-w)*Elo + w*S_vm, con
       w = PESO_MERCADO. La mezcla solo mueve a un equipo cuando el mercado
       DISCREPA de su Elo (el residuo de la regresion), que es exactamente
       la informacion nueva que aporta.

2) METEOROLOGIA (calor)
   El rendimiento cae con el estres termico (evidencia de Mundiales en calor:
   USA'94, Brasil 2014, Qatar pre-invierno). Penalizacion en puntos Elo:
     malus_calor = K_CALOR * max(0, sensacion - CONFORT) * (1 - adapt_calor)
   Con techo/climatizacion no hay efecto. Ademas el calor baja el ritmo:
   el total de goles esperado se multiplica por
     tempo = 1 - RITMO_CALOR * max(0, sensacion - CONFORT).

3) ALTITUD
   Efecto fisiologico documentado (VO2max cae ~6-7% por km por encima de
   ~1.2 km sin aclimatacion; ventaja historica de equipos de altura):
     malus_altitud = K_ALTITUD * max(0, altitud_m - UMBRAL_ALT)/1000
                     * (1 - adapt_altitud)

4) INCERTIDUMBRE DE LOS RATINGS
   Un Elo es una estimacion, no la verdad: el error tipico de un rating de
   seleccion es de varias decenas de puntos. Cada torneo simulado perturba la
   fuerza de cada equipo con N(0, SIGMA_FUERZA) (incertidumbre epistemica,
   estilo FiveThirtyEight). Esto ensancha las colas y mejora la calibracion:
   sin ello el modelo seria sistematicamente sobreconfiado.
   Para las probabilidades ANALITICAS por partido, la incertidumbre se
   integra con cuadratura de Gauss-Hermite sobre d ~ N(d0, sqrt(2)*SIGMA).
"""

from __future__ import annotations

import math

import numpy as np

from src import modelo

PESO_MERCADO = 0.30     # peso de la senal de mercado en la fuerza compuesta
K_CALOR = 5.0           # puntos Elo de malus por grado C de sensacion > confort
CONFORT_C = 24.0        # umbral de confort termico (sensacion)
RITMO_CALOR = 0.008     # reduccion relativa del total de goles por grado > confort
K_ALTITUD = 70.0        # puntos Elo de malus por km por encima del umbral
UMBRAL_ALT_M = 1200.0   # por debajo de esta altitud no hay efecto
SIGMA_FUERZA = 35.0     # desviacion tipica (Elo) de la incertidumbre del rating


# ----------------------------- valor de mercado -----------------------------

def regresion_mercado(elos: dict[str, float],
                      valores: dict[str, float]) -> tuple[float, float, float]:
    """Ajusta Elo ~ a + b*log(VM) por minimos cuadrados sobre los equipos
    vivos. Devuelve (a, b, R2)."""
    equipos = list(elos)
    x = np.array([math.log(valores[e]) for e in equipos])
    y = np.array([elos[e] for e in equipos])
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(a), float(b), 1.0 - ss_res / ss_tot


def fuerza_compuesta(elos: dict[str, float],
                     valores: dict[str, float]) -> tuple[dict[str, float], dict]:
    """Mezcla Elo con el Elo implicado por el valor de mercado.
    Devuelve (fuerzas, info_regresion)."""
    a, b, r2 = regresion_mercado(elos, valores)
    fuerzas, ajustes = {}, {}
    for e, elo in elos.items():
        s_vm = a + b * math.log(valores[e])
        fuerzas[e] = (1.0 - PESO_MERCADO) * elo + PESO_MERCADO * s_vm
        ajustes[e] = fuerzas[e] - elo
    info = {"a": a, "b": b, "r2": r2, "ajustes": ajustes}
    return fuerzas, info


# ----------------------------- clima y altitud -----------------------------

def malus_clima(info_equipo: dict, clima: dict) -> tuple[float, float]:
    """(malus_calor, malus_altitud) en puntos Elo (valores >= 0 que RESTAN)."""
    calor = 0.0
    if not clima.get("techo", False):
        exceso = max(0.0, float(clima.get("sensacion_c", CONFORT_C)) - CONFORT_C)
        calor = K_CALOR * exceso * (1.0 - float(info_equipo.get("adapt_calor", 0.5)))
    exceso_alt = max(0.0, float(clima.get("altitud_m", 0)) - UMBRAL_ALT_M) / 1000.0
    altitud = K_ALTITUD * exceso_alt * (1.0 - float(info_equipo.get("adapt_altitud", 0.3)))
    return calor, altitud


def tempo_partido(clima: dict) -> float:
    """Factor multiplicativo (<= 1) sobre el total de goles esperado."""
    if clima.get("techo", False):
        return 1.0
    exceso = max(0.0, float(clima.get("sensacion_c", CONFORT_C)) - CONFORT_C)
    return max(0.85, 1.0 - RITMO_CALOR * exceso)


# ----------------------------- incertidumbre -----------------------------

_GH_NODOS, _GH_PESOS = np.polynomial.hermite_e.hermegauss(15)


def prob_avanzar_incierta(d0: float, tempo: float = 1.0,
                          sigma: float = SIGMA_FUERZA) -> float:
    """P(A supere la eliminatoria) integrando la incertidumbre de AMBOS
    ratings: d ~ N(d0, sqrt(2)*sigma), por cuadratura de Gauss-Hermite.

    P = sum_i w_i * P_avanzar(d0 + sqrt(2)*sigma*x_i) / sum_i w_i
    """
    s = math.sqrt(2.0) * sigma
    total, acumulado = 0.0, 0.0
    for x, w in zip(_GH_NODOS, _GH_PESOS):
        acumulado += w * _prob_avanzar_tempo(d0 + s * float(x), tempo)
        total += w
    return acumulado / total


def _prob_avanzar_tempo(d: float, tempo: float) -> float:
    """Como modelo.prob_avanzar pero con el ritmo del partido ajustado."""
    esc90 = int(round(100 * tempo))
    esc_pr = int(round(33 * tempo))
    g90, e90, _ = modelo._resumen_malla(int(round(d / 5.0)) * 5, esc90)
    gp, ep, _ = modelo._resumen_malla(int(round(d / 5.0)) * 5, esc_pr)
    return g90 + e90 * (gp + ep * modelo.prob_penales(d))
