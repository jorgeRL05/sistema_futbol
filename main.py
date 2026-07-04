"""
Sistema de prediccion del Mundial 2026 — punto de entrada.

Uso:
    python main.py                      # 100.000 simulaciones
    python main.py --sims 500000       # mas precision
    python main.py --semilla 42        # reproducible

Genera en ./resultados/:
    pronostico.html        informe visual interactivo (abrir en el navegador)
    pronostico.md          informe legible en texto
    probabilidades.csv     probabilidades por equipo y ronda
    octavos.csv            analisis analitico de cada octavo de final
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from src import factores, modelo, simulador  # noqa: E402
from src.informe_html import generar_html  # noqa: E402

ANCHO_BARRA = 24


def nom(equipo: str) -> str:
    """Nombre para consola: sin acentos, evita problemas de codificacion
    con las paginas de codigos de la consola de Windows."""
    return {"EEUU": "EE.UU."}.get(equipo, equipo)


def pct(x: float) -> str:
    return f"{100.0 * x:5.1f}%"


def barra(p: float, ancho: int = ANCHO_BARRA) -> str:
    lleno = round(p * ancho)
    return "#" * lleno + "." * (ancho - lleno)


def titulo(texto: str) -> None:
    print()
    print("=" * 64)
    print(f"  {texto}")
    print("=" * 64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prediccion Monte Carlo del Mundial 2026")
    ap.add_argument("--sims", type=int, default=100_000, help="numero de torneos simulados")
    ap.add_argument("--semilla", type=int, default=2026, help="semilla del generador")
    args = ap.parse_args()

    datos = simulador.cargar_datos(RAIZ)
    reg = datos.regresion_mercado
    print(f"Modelo calibrado: beta = {modelo.BETA:.4f} (goles por cada 100 Elo de ventaja)")
    print(f"Regresion valor de mercado: Elo ~ {reg['a']:.0f} + {reg['b']:.0f}*log(VM),  "
          f"R2 = {reg['r2']:.2f}  (peso en la fuerza compuesta: {100 * factores.PESO_MERCADO:.0f}%)")
    print(f"Incertidumbre de ratings: sigma = {factores.SIGMA_FUERZA:.0f} Elo por torneo simulado")
    print(f"Simulando {args.sims:,} torneos...".replace(",", "."))

    t0 = time.time()

    def progreso(hecho: int, total: int) -> None:
        print(f"\r  {100 * hecho // total:3d}%", end="", flush=True)

    res = simulador.simular_torneos(datos, args.sims, semilla=args.semilla, al_progresar=progreso)
    print(f"\r  listo en {time.time() - t0:.1f} s")

    octavos = simulador.analisis_octavos(datos)
    n = res.n_sims

    # ------------------------- octavos de final -------------------------
    titulo("OCTAVOS DE FINAL  (probabilidad de pasar a cuartos)")
    for f in octavos:
        pl = f["p_avanza_local"]
        fav, pfav = (f["local"], pl) if pl >= 0.5 else (f["visitante"], 1 - pl)
        print(f"\n  {f['id']} | {f['fecha']} | {f['ciudad']}")
        print(f"     {nom(f['local']):<12}{pct(pl)}  |{barra(pl)}|")
        print(f"     {nom(f['visitante']):<12}{pct(1 - pl)}  |{barra(1 - pl)}|")
        print(f"     Favorito: {nom(fav)} ({pct(pfav).strip()}). "
              f"En 90': gana {nom(f['local'])} {pct(f['p_gana_90']).strip()}, "
              f"empate {pct(f['p_empate_90']).strip()}, "
              f"gana {nom(f['visitante'])} {pct(f['p_pierde_90']).strip()}. "
              f"Goles esperados: {f['lambda_local']:.2f}-{f['lambda_visitante']:.2f}.")
        condiciones = "estadio cubierto/climatizado" if f["techo"] else \
            f"sensacion {f['sensacion']} C" + (f", altitud {f['altitud']} m" if f["altitud"] >= 1000 else "")
        ajustes = []
        for lado, eq in (("local", f["local"]), ("visitante", f["visitante"])):
            partes = [f"Elo {f['elo_' + lado]:.0f}", f"mercado {f['mercado_' + lado]:+.0f}"]
            if f["calor_" + lado] > 0.5:
                partes.append(f"calor -{f['calor_' + lado]:.0f}")
            if f["altitud_" + lado] > 0.5:
                partes.append(f"altitud -{f['altitud_' + lado]:.0f}")
            ajustes.append(f"{nom(eq)}: " + ", ".join(partes))
        if abs(f["localia"]) > 0:
            quien = f["local"] if f["localia"] > 0 else f["visitante"]
            ajustes.append(f"localia {nom(quien)} +{abs(f['localia']):.0f}")
        print(f"     Condiciones: {condiciones}. Factores (Elo): {' | '.join(ajustes)}.")

    # ------------------------- camino al titulo -------------------------
    equipos = sorted(datos.elos, key=lambda e: -res.campeon[e])
    titulo("CAMINO AL TITULO  (% de veces que alcanza cada ronda)")
    print(f"\n  {'Equipo':<12}{'Cuartos':>9}{'Semis':>9}{'Final':>9}{'CAMPEON':>10}   probabilidad de titulo")
    print("  " + "-" * 78)
    for e in equipos:
        p_camp = res.campeon[e] / n
        print(f"  {nom(e):<12}"
              f"{pct(res.ronda_alcanzada['cuartos'][e] / n):>9}"
              f"{pct(res.ronda_alcanzada['semifinales'][e] / n):>9}"
              f"{pct(res.ronda_alcanzada['final'][e] / n):>9}"
              f"{pct(p_camp):>10}   |{barra(p_camp)}|")

    # ------------------------- finales -------------------------
    titulo("FINALES MAS PROBABLES  (19 de julio, MetLife Stadium)")
    print()
    for cruce, veces in res.finales.most_common(5):
        a, b = sorted(cruce)
        p = veces / n
        print(f"  {nom(a):>12} vs {nom(b):<12}{pct(p)}  |{barra(p)}|")

    campeon, veces = res.campeon.most_common(1)[0]
    ee = math.sqrt((veces / n) * (1 - veces / n) / n)
    titulo(f"VEREDICTO: {nom(campeon).upper()} campeon del mundo con "
           f"{pct(veces / n).strip()} (+/- {100 * 1.96 * ee:.1f} pp)")

    # ------------------------- exportar archivos -------------------------
    salida = RAIZ / "resultados"
    salida.mkdir(exist_ok=True)

    generar_html(salida / "pronostico.html", datos, res, octavos,
                 beta=modelo.BETA, rho=modelo.RHO_DIXON_COLES)

    with (salida / "probabilidades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["equipo", "elo", "p_cuartos", "p_semifinal", "p_final", "p_campeon"])
        for e in equipos:
            w.writerow([e, datos.elos[e],
                        round(res.ronda_alcanzada["cuartos"][e] / n, 5),
                        round(res.ronda_alcanzada["semifinales"][e] / n, 5),
                        round(res.ronda_alcanzada["final"][e] / n, 5),
                        round(res.campeon[e] / n, 5)])

    with (salida / "octavos.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "local", "visitante", "fecha", "ciudad",
                    "elo_local", "elo_visitante", "ajuste_mercado_local",
                    "ajuste_mercado_visitante", "localia", "malus_calor_local",
                    "malus_calor_visitante", "malus_altitud_local",
                    "malus_altitud_visitante", "dif_fuerza_efectiva", "factor_ritmo",
                    "xg_local", "xg_visitante", "p_gana_90", "p_empate_90",
                    "p_pierde_90", "p_avanza_local", "p_avanza_visitante"])
        for f in octavos:
            w.writerow([f["id"], f["local"], f["visitante"], f["fecha"], f["ciudad"],
                        f["elo_local"], f["elo_visitante"],
                        round(f["mercado_local"], 1), round(f["mercado_visitante"], 1),
                        round(f["localia"], 1),
                        round(f["calor_local"], 1), round(f["calor_visitante"], 1),
                        round(f["altitud_local"], 1), round(f["altitud_visitante"], 1),
                        round(f["d_efectiva"], 1), round(f["tempo"], 3),
                        round(f["lambda_local"], 3), round(f["lambda_visitante"], 3),
                        round(f["p_gana_90"], 4), round(f["p_empate_90"], 4),
                        round(f["p_pierde_90"], 4), round(f["p_avanza_local"], 4),
                        round(1 - f["p_avanza_local"], 4)])

    lineas = ["# Pronostico Mundial 2026", "",
              f"*{n:,} torneos simulados — modelo Elo + Dixon-Coles "
              f"(beta calibrada = {modelo.BETA:.4f}, rho = {modelo.RHO_DIXON_COLES})*".replace(",", "."),
              "", "## Octavos de final", "",
              "| Partido | Avanza | 90': V-E-D | Goles esperados |", "|---|---|---|---|"]
    for f in octavos:
        lineas.append(f"| {nom(f['local'])} vs {nom(f['visitante'])} | "
                      f"{pct(f['p_avanza_local'])} / {pct(1 - f['p_avanza_local'])} | "
                      f"{pct(f['p_gana_90'])} {pct(f['p_empate_90'])} {pct(f['p_pierde_90'])} | "
                      f"{f['lambda_local']:.2f}-{f['lambda_visitante']:.2f} |")
    lineas += ["", "## Camino al titulo", "",
               "| Equipo | Cuartos | Semis | Final | Campeon |", "|---|---|---|---|---|"]
    for e in equipos:
        lineas.append(f"| {nom(e)} | {pct(res.ronda_alcanzada['cuartos'][e] / n)} | "
                      f"{pct(res.ronda_alcanzada['semifinales'][e] / n)} | "
                      f"{pct(res.ronda_alcanzada['final'][e] / n)} | "
                      f"{pct(res.campeon[e] / n)} |")
    lineas += ["", "## Finales mas probables", ""]
    for cruce, veces in res.finales.most_common(5):
        a, b = sorted(cruce)
        lineas.append(f"- {nom(a)} vs {nom(b)}: {pct(veces / n)}")
    lineas += ["", f"**Campeon mas probable: {nom(campeon)} ({pct(res.campeon[campeon] / n)})**", ""]
    (salida / "pronostico.md").write_text("\n".join(lineas), encoding="utf-8")

    print(f"\n  Archivos generados en {salida}:")
    print("    - pronostico.html   <- informe visual: abrelo en el navegador")
    print("    - pronostico.md, probabilidades.csv, octavos.csv")
    print("\n  Para abrir el informe visual:  start resultados\\pronostico.html")


if __name__ == "__main__":
    main()
