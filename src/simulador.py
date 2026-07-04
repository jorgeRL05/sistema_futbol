"""
Simulador Monte Carlo del cuadro de eliminatorias del Mundial 2026.

Cada torneo simulado:
  - perturba la fuerza de cada equipo con N(0, SIGMA_FUERZA) — incertidumbre
    epistemica de los ratings (mejora la calibracion);
  - resuelve octavos, cuartos, semifinales y final muestreando marcadores del
    modelo Dixon-Coles (src/modelo.py) sobre la fuerza compuesta
    Elo + valor de mercado (src/factores.py);
  - aplica por partido: localia de anfitriones, malus de calor (segun
    sensacion termica y techo del estadio), malus de altitud y reduccion del
    ritmo de gol con calor;
  - aplica prorroga y penales cuando hay empate;
  - actualiza los ratings Elo DENTRO de la simulacion (momentum).

Al agregar N torneos se obtienen probabilidades con error estandar
Monte Carlo ~ sqrt(p(1-p)/N).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import factores, modelo


# ----------------------------- carga de datos -----------------------------

@dataclass
class Datos:
    elos: dict[str, float]           # Elo puro (para referencia e informes)
    fuerzas: dict[str, float]        # fuerza compuesta Elo + mercado
    info: dict[str, dict]            # ficha completa de cada equipo
    pais: dict[str, str]             # equipo -> pais anfitrion ("US","MX","CA")
    cuadro: dict
    regresion_mercado: dict          # a, b, R2, ajustes por equipo


def cargar_datos(raiz: Path) -> Datos:
    equipos = json.loads((raiz / "data" / "equipos.json").read_text(encoding="utf-8"))["equipos"]
    cuadro = json.loads((raiz / "data" / "cuadro.json").read_text(encoding="utf-8"))
    elos = {nombre: float(ficha["elo"]) for nombre, ficha in equipos.items()}
    valores = {nombre: float(ficha["valor_mercado"]) for nombre, ficha in equipos.items()}
    fuerzas, reg = factores.fuerza_compuesta(elos, valores)
    pais = {nombre: ficha.get("pais", "") for nombre, ficha in equipos.items() if ficha.get("anfitrion")}
    return Datos(elos=elos, fuerzas=fuerzas, info=equipos, pais=pais,
                 cuadro=cuadro, regresion_mercado=reg)


# ----------------------------- ajustes por partido -----------------------------

def desglose_partido(datos: Datos, a: str, b: str, partido: dict,
                     fuerzas: dict[str, float] | None = None) -> dict:
    """Todos los componentes de la diferencia de fuerza efectiva del cruce.
    'fuerzas' permite pasar las fuerzas perturbadas de una simulacion."""
    f = fuerzas if fuerzas is not None else datos.fuerzas
    clima = partido.get("clima", {})
    sede = partido.get("sede_pais", "")

    localia = 0.0
    if datos.pais.get(a) == sede:
        localia += modelo.VENTAJA_LOCALIA
    if datos.pais.get(b) == sede:
        localia -= modelo.VENTAJA_LOCALIA

    calor_a, alt_a = factores.malus_clima(datos.info[a], clima)
    calor_b, alt_b = factores.malus_clima(datos.info[b], clima)

    d = (f[a] - f[b]) + localia - (calor_a - calor_b) - (alt_a - alt_b)
    return {
        "d": d, "localia": localia, "tempo": factores.tempo_partido(clima),
        "calor_a": calor_a, "calor_b": calor_b, "alt_a": alt_a, "alt_b": alt_b,
        "mercado_a": datos.regresion_mercado["ajustes"][a],
        "mercado_b": datos.regresion_mercado["ajustes"][b],
    }


# ----------------------------- muestreo de marcadores -----------------------------

_CACHE_CUM: dict[tuple[int, int], np.ndarray] = {}
_LADO = modelo.MAX_GOLES + 1


def _cum_marcadores(d: float, escala_pct: int) -> np.ndarray:
    clave = (int(round(d / 5.0)) * 5, escala_pct)
    cum = _CACHE_CUM.get(clave)
    if cum is None:
        conj = modelo.malla_marcadores(float(clave[0]), escala_pct / 100.0)
        cum = np.cumsum(conj.ravel())
        _CACHE_CUM[clave] = cum
    return cum


def muestrear_marcador(rng: random.Random, d: float, escala_pct: int = 100) -> tuple[int, int]:
    cum = _cum_marcadores(d, escala_pct)
    idx = int(np.searchsorted(cum, rng.random(), side="right"))
    idx = min(idx, cum.size - 1)
    return idx // _LADO, idx % _LADO


# ----------------------------- un partido eliminatorio -----------------------------

def jugar_eliminatoria(rng: random.Random, datos: Datos,
                       fuerzas: dict[str, float], a: str, b: str,
                       partido: dict) -> str:
    """Simula un cruce completo (90' + prorroga + penales) con todos los
    factores, actualiza las fuerzas de la simulacion y devuelve el ganador."""
    des = desglose_partido(datos, a, b, partido, fuerzas)
    d, tempo = des["d"], des["tempo"]
    esc90 = int(round(100 * tempo))
    esc_pr = int(round(33 * tempo))

    ga, gb = muestrear_marcador(rng, d, esc90)
    if ga == gb:
        ea, eb = muestrear_marcador(rng, d, esc_pr)
        ga, gb = ga + ea, gb + eb

    # actualizacion Elo con el marcador tras 120' (la tanda cuenta como empate)
    fuerzas[a], fuerzas[b] = modelo.actualizar_elo(fuerzas[a], fuerzas[b], d, ga, gb)

    if ga > gb:
        return a
    if gb > ga:
        return b
    return a if rng.random() < modelo.prob_penales(d) else b


# ----------------------------- torneo completo -----------------------------

@dataclass
class Resultados:
    n_sims: int = 0
    victorias_partido: Counter = field(default_factory=Counter)
    ronda_alcanzada: dict[str, Counter] = field(default_factory=dict)
    finales: Counter = field(default_factory=Counter)
    campeon: Counter = field(default_factory=Counter)


def _resolver_ronda(rng, datos, fuerzas, partidos, ganadores) -> None:
    for p in partidos:
        a = ganadores[p["local"].split(":", 1)[1]] if p["local"].startswith("ganador:") else p["local"]
        b = ganadores[p["visitante"].split(":", 1)[1]] if p["visitante"].startswith("ganador:") else p["visitante"]
        ganadores[p["id"]] = jugar_eliminatoria(rng, datos, fuerzas, a, b, p)
        ganadores[p["id"] + ":cruce"] = (a, b)


def simular_torneos(datos: Datos, n_sims: int, semilla: int | None = None,
                    al_progresar=None) -> Resultados:
    rng = random.Random(semilla)
    res = Resultados(n_sims=n_sims)
    for ronda in ("cuartos", "semifinales", "final", "campeon"):
        res.ronda_alcanzada[ronda] = Counter()

    c = datos.cuadro
    rondas = [("cuartos", c["octavos"]), ("semifinales", c["cuartos"]),
              ("final", c["semifinales"]), ("campeon", [c["final"]])]

    for i in range(n_sims):
        # incertidumbre epistemica: la "verdadera" fuerza de cada equipo en
        # este torneo simulado es su estimacion + ruido gaussiano
        fuerzas = {e: f + rng.gauss(0.0, factores.SIGMA_FUERZA)
                   for e, f in datos.fuerzas.items()}
        ganadores: dict = {}
        for nombre_ronda, partidos in rondas:
            _resolver_ronda(rng, datos, fuerzas, partidos, ganadores)
            for p in partidos:
                g = ganadores[p["id"]]
                res.victorias_partido[(p["id"], g)] += 1
                res.ronda_alcanzada[nombre_ronda][g] += 1
        a, b = ganadores[c["final"]["id"] + ":cruce"]
        res.finales[frozenset((a, b))] += 1
        res.campeon[ganadores[c["final"]["id"]]] += 1
        if al_progresar and (i + 1) % max(1, n_sims // 20) == 0:
            al_progresar(i + 1, n_sims)
    return res


# ----------------------------- analitico por partido -----------------------------

def analisis_octavos(datos: Datos) -> list[dict]:
    """Probabilidades analiticas para los octavos reales (integrando la
    incertidumbre de los ratings por Gauss-Hermite) + desglose de factores."""
    filas = []
    for p in datos.cuadro["octavos"]:
        a, b = p["local"], p["visitante"]
        des = desglose_partido(datos, a, b, p)
        d, tempo = des["d"], des["tempo"]
        g90, e90, p90 = modelo.probs_90(d)
        la, lb = modelo.tasas_de_gol(d, tempo)
        filas.append({
            "id": p["id"], "local": a, "visitante": b,
            "fecha": p.get("fecha", ""), "ciudad": p.get("ciudad", ""),
            "techo": p.get("clima", {}).get("techo", False),
            "sensacion": p.get("clima", {}).get("sensacion_c", ""),
            "altitud": p.get("clima", {}).get("altitud_m", 0),
            "d_efectiva": d, "tempo": tempo,
            "elo_local": datos.elos[a], "elo_visitante": datos.elos[b],
            "mercado_local": des["mercado_a"], "mercado_visitante": des["mercado_b"],
            "localia": des["localia"],
            "calor_local": des["calor_a"], "calor_visitante": des["calor_b"],
            "altitud_local": des["alt_a"], "altitud_visitante": des["alt_b"],
            "lambda_local": la, "lambda_visitante": lb,
            "p_gana_90": g90, "p_empate_90": e90, "p_pierde_90": p90,
            "p_avanza_local": factores.prob_avanzar_incierta(d, tempo),
        })
    return filas
