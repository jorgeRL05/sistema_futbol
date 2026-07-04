"""
Modelo matematico de prediccion de partidos.

Cadena del modelo:
  1. Fuerza de cada equipo: rating Elo (escala eloratings.net).
  2. Expectativa de victoria Elo:  W(d) = 1 / (1 + 10^(-d/400)),
     donde d = elo_A - elo_B + H (H = ventaja de localia en puntos Elo).
  3. Tasas de gol log-lineales:
        lambda_A = exp(alfa + beta * d / 100)
        lambda_B = exp(alfa - beta * d / 100)
     alfa fija el total de goles esperado con equipos parejos
     (2*exp(alfa) = MU_TOTAL_GOLES). beta se CALIBRA numericamente para que
     la probabilidad de victoria implicada por el modelo de Poisson coincida
     (en minimos cuadrados) con la expectativa Elo W(d) en d en [-800, 800].
  4. Marcador conjunto: Poisson bivariado con correccion de Dixon-Coles
     (parametro rho) que corrige la dependencia en marcadores bajos
     (0-0, 1-0, 0-1, 1-1), renormalizado sobre una malla 0..MAX_GOLES.
  5. Eliminatoria: si hay empate en 90', prorroga de 30' (mismas tasas
     escaladas por 1/3) y, si persiste, tanda de penales modelada como
     50% + atenuacion pequena de la ventaja Elo (empiricamente los penales
     son casi una moneda al aire).
  6. Actualizacion dinamica de Elo dentro de cada torneo simulado:
        R' = R + K * G * (resultado - W),  K = 60 (Mundial),
        G = multiplicador por diferencia de goles (regla eloratings.net).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# ----------------------------- parametros globales -----------------------------

MU_TOTAL_GOLES = 2.65   # goles totales esperados entre equipos de igual Elo
RHO_DIXON_COLES = -0.10 # correccion de dependencia en marcadores bajos
MAX_GOLES = 10          # truncamiento de la malla de marcadores
VENTAJA_LOCALIA = 80.0  # puntos Elo de localia para el anfitrion en su pais
K_ELO_MUNDIAL = 60.0    # factor K de actualizacion Elo en Copa del Mundo
ATENUACION_PENALES = 0.20  # cuanto de la ventaja Elo sobrevive en los penales

ALFA = math.log(MU_TOTAL_GOLES / 2.0)


def expectativa_elo(d: float) -> float:
    """Probabilidad de victoria segun la formula logistica de Elo."""
    return 1.0 / (1.0 + 10.0 ** (-d / 400.0))


# ----------------------------- calibracion de beta -----------------------------

def _prob_victoria_poisson(d: float, beta: float) -> float:
    """P(A gana en 90') + P(empate)/2 bajo el modelo de Poisson (sin DC),
    usado solo para calibrar beta contra la expectativa Elo."""
    la = math.exp(ALFA + beta * d / 100.0)
    lb = math.exp(ALFA - beta * d / 100.0)
    k = np.arange(0, MAX_GOLES + 1)
    pa = np.exp(-la) * la ** k / np.vectorize(math.factorial)(k)
    pb = np.exp(-lb) * lb ** k / np.vectorize(math.factorial)(k)
    conj = np.outer(pa, pb)
    conj /= conj.sum()
    gana = np.tril(conj, -1).sum()   # filas = goles de A; A gana si fila > col
    empata = np.trace(conj)
    return gana + 0.5 * empata


def calibrar_beta() -> float:
    """Busca beta que minimiza el error cuadratico entre la prob. de victoria
    del modelo de Poisson y la expectativa Elo, sobre d en [-800, 800].
    Busqueda por seccion aurea (la funcion objetivo es unimodal en beta)."""
    ds = np.linspace(-800.0, 800.0, 81)
    objetivos = np.array([expectativa_elo(d) for d in ds])

    def error(beta: float) -> float:
        modelo = np.array([_prob_victoria_poisson(d, beta) for d in ds])
        return float(((modelo - objetivos) ** 2).sum())

    oro = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = 0.01, 0.60
    c, d_ = b - oro * (b - a), a + oro * (b - a)
    fc, fd = error(c), error(d_)
    for _ in range(60):
        if fc < fd:
            b, d_, fd = d_, c, fc
            c = b - oro * (b - a)
            fc = error(c)
        else:
            a, c, fc = c, d_, fd
            d_ = a + oro * (b - a)
            fd = error(d_)
    return (a + b) / 2.0


BETA = calibrar_beta()


# ----------------------------- nucleo Dixon-Coles -----------------------------

def tasas_de_gol(d: float, escala: float = 1.0) -> tuple[float, float]:
    """Tasas de gol esperadas (lambda_A, lambda_B) dada la diferencia Elo d.
    'escala' permite modelar la prorroga (30/90 = 1/3)."""
    la = escala * math.exp(ALFA + BETA * d / 100.0)
    lb = escala * math.exp(ALFA - BETA * d / 100.0)
    return la, lb


def _tau_dixon_coles(x: int, y: int, la: float, lb: float, rho: float) -> float:
    """Factor de correccion de Dixon-Coles para marcadores bajos."""
    if x == 0 and y == 0:
        return 1.0 - la * lb * rho
    if x == 0 and y == 1:
        return 1.0 + la * rho
    if x == 1 and y == 0:
        return 1.0 + lb * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def malla_marcadores(d: float, escala: float = 1.0) -> np.ndarray:
    """Matriz (MAX_GOLES+1 x MAX_GOLES+1) con P(goles_A = i, goles_B = j),
    Poisson bivariado independiente con correccion DC, renormalizada."""
    la, lb = tasas_de_gol(d, escala)
    k = np.arange(0, MAX_GOLES + 1)
    logfact = np.array([math.lgamma(i + 1) for i in k])
    pa = np.exp(-la + k * math.log(la) - logfact) if la > 0 else (k == 0).astype(float)
    pb = np.exp(-lb + k * math.log(lb) - logfact) if lb > 0 else (k == 0).astype(float)
    conj = np.outer(pa, pb)
    for x in (0, 1):
        for y in (0, 1):
            conj[x, y] *= _tau_dixon_coles(x, y, la, lb, RHO_DIXON_COLES)
    conj /= conj.sum()
    return conj


@lru_cache(maxsize=4096)
def _resumen_malla(d_redondeado: int, escala_pct: int) -> tuple[float, float, float]:
    """(P gana A, P empate, P gana B) para d redondeado; cacheado por velocidad."""
    conj = malla_marcadores(float(d_redondeado), escala_pct / 100.0)
    gana_a = float(np.tril(conj, -1).sum())
    empate = float(np.trace(conj))
    gana_b = float(np.triu(conj, 1).sum())
    return gana_a, empate, gana_b


def probs_90(d: float) -> tuple[float, float, float]:
    """(gana A, empate, gana B) en 90 minutos. d se redondea a 5 Elo para cachear."""
    return _resumen_malla(int(round(d / 5.0)) * 5, 100)


def probs_prorroga(d: float) -> tuple[float, float, float]:
    """(gana A, empate, gana B) en los 30' de prorroga."""
    return _resumen_malla(int(round(d / 5.0)) * 5, 33)


def prob_penales(d: float) -> float:
    """P(A gana la tanda). Casi una moneda al aire, con una fraccion pequena
    de la ventaja Elo: 0.5 + ATENUACION * (W(d) - 0.5)."""
    return 0.5 + ATENUACION_PENALES * (expectativa_elo(d) - 0.5)


def prob_avanzar(d: float) -> float:
    """Probabilidad ANALITICA de que A supere la eliminatoria completa:
    90' + prorroga + penales. Util para el informe por partido."""
    g90, e90, _ = probs_90(d)
    gp, ep, _ = probs_prorroga(d)
    return g90 + e90 * (gp + ep * prob_penales(d))


# ----------------------------- actualizacion Elo -----------------------------

def multiplicador_goles(diferencia: int) -> float:
    """Multiplicador G de eloratings.net segun la diferencia de goles."""
    dg = abs(diferencia)
    if dg <= 1:
        return 1.0
    if dg == 2:
        return 1.5
    return (11.0 + dg) / 8.0


def actualizar_elo(elo_a: float, elo_b: float, d: float,
                   goles_a: int, goles_b: int) -> tuple[float, float]:
    """Actualiza ambos ratings tras un partido (d incluye la localia usada)."""
    if goles_a > goles_b:
        resultado = 1.0
    elif goles_a == goles_b:
        resultado = 0.5
    else:
        resultado = 0.0
    w = expectativa_elo(d)
    delta = K_ELO_MUNDIAL * multiplicador_goles(goles_a - goles_b) * (resultado - w)
    return elo_a + delta, elo_b - delta
