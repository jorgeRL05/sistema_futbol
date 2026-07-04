"""
Generador del informe HTML visual (resultados/pronostico.html).

Un unico archivo autocontenido con estetica editorial deportiva: fondo papel,
tipografia condensada de titulares, filetes finos, numeros tabulares y un
solo color de acento. Sin frameworks ni dependencias.
"""

from __future__ import annotations

from datetime import date

BANDERAS = {
    "Espana": "\U0001F1EA\U0001F1F8", "Argentina": "\U0001F1E6\U0001F1F7",
    "Francia": "\U0001F1EB\U0001F1F7", "Inglaterra": "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F",
    "Brasil": "\U0001F1E7\U0001F1F7", "Portugal": "\U0001F1F5\U0001F1F9",
    "Noruega": "\U0001F1F3\U0001F1F4", "Colombia": "\U0001F1E8\U0001F1F4",
    "Belgica": "\U0001F1E7\U0001F1EA", "Marruecos": "\U0001F1F2\U0001F1E6",
    "Mexico": "\U0001F1F2\U0001F1FD", "Suiza": "\U0001F1E8\U0001F1ED",
    "Paraguay": "\U0001F1F5\U0001F1FE", "Canada": "\U0001F1E8\U0001F1E6",
    "EEUU": "\U0001F1FA\U0001F1F8", "Egipto": "\U0001F1EA\U0001F1EC",
}

NOMBRES = {"Espana": "España", "Belgica": "Bélgica", "Mexico": "México",
           "Canada": "Canadá", "EEUU": "EE. UU."}

MESES = ["", "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def _nom(equipo: str) -> str:
    return NOMBRES.get(equipo, equipo)


def _eq(equipo: str) -> str:
    return f'<span class="bandera">{BANDERAS.get(equipo, "")}</span>{_nom(equipo)}'


def _pct(x: float, dec: int = 1) -> str:
    return f"{100 * x:.{dec}f}".replace(".", ",") + "&thinsp;%"


def _barra(p: float, fuerte: bool = False) -> str:
    return (f'<div class="barra"><div class="barra-relleno{" fuerte" if fuerte else ""}" '
            f'style="width:{100 * p:.1f}%"></div></div>')


def _fecha_es(iso: str) -> str:
    try:
        a, m, d = iso.split("-")
        return f"{int(d)} de {MESES[int(m)]}"
    except (ValueError, IndexError):
        return iso


def _candidatos_slot(cuadro: dict, ref: str) -> list[str]:
    if not ref.startswith("ganador:"):
        return [ref]
    objetivo = ref.split(":", 1)[1]
    for ronda in ("octavos", "cuartos", "semifinales"):
        for p in cuadro[ronda]:
            if p["id"] == objetivo:
                return (_candidatos_slot(cuadro, p["local"])
                        + _candidatos_slot(cuadro, p["visitante"]))
    return []


def _notas_factores(f: dict) -> str:
    notas = []
    if f["techo"]:
        notas.append("estadio cubierto y climatizado")
    else:
        nota = f"sensación de {f['sensacion']}&thinsp;°C"
        if f["altitud"] >= 1000:
            nota += f", {f['altitud']}&thinsp;m de altitud"
        notas.append(nota)
    for lado, eq in (("local", f["local"]), ("visitante", f["visitante"])):
        efectos = []
        mv = f["mercado_" + lado]
        if abs(mv) >= 10:
            efectos.append(f"{'+' if mv > 0 else '−'}{abs(mv):.0f} por plantilla")
        if f["calor_" + lado] > 5:
            efectos.append(f"−{f['calor_' + lado]:.0f} por calor")
        if f["altitud_" + lado] > 5:
            efectos.append(f"−{f['altitud_' + lado]:.0f} por altitud")
        if efectos:
            notas.append(f"{_nom(eq)} {' y '.join(efectos)}")
    if abs(f["localia"]) > 0:
        quien = f["local"] if f["localia"] > 0 else f["visitante"]
        notas.append(f"localía de {_nom(quien)} (+{abs(f['localia']):.0f})")
    return " · ".join(notas)


def generar_html(ruta, datos, res, octavos, beta: float, rho: float) -> None:
    n = res.n_sims
    cuadro = datos.cuadro

    p_ronda = {r: {e: res.ronda_alcanzada[r][e] / n for e in datos.elos}
               for r in ("cuartos", "semifinales", "final", "campeon")}
    ranking = sorted(datos.elos, key=lambda e: -p_ronda["campeon"][e])
    fav, seg = ranking[0], ranking[1]
    p_fav, p_seg = p_ronda["campeon"][fav], p_ronda["campeon"][seg]

    if (p_fav - p_seg) < 0.03:
        titular = f"{_nom(fav)}, favorita por un suspiro"
        bajada = (f"El modelo da a {_nom(fav)} un {_pct(p_fav)} de levantar la Copa, "
                  f"apenas por delante de {_nom(seg)} ({_pct(p_seg)}). ")
    else:
        titular = f"{_nom(fav)}, favorita clara"
        bajada = (f"El modelo da a {_nom(fav)} un {_pct(p_fav)} de levantar la Copa; "
                  f"{_nom(seg)} es su rival más serio con un {_pct(p_seg)}. ")
    final_top, veces_top = res.finales.most_common(1)[0]
    a_f, b_f = sorted(final_top)
    bajada += (f"La final que más se repite en la simulación: "
               f"{_nom(a_f)}–{_nom(b_f)}, en el {_pct(veces_top / n)} de los torneos.")

    # --- cinta de favoritos ---
    cinta = "".join(
        f'<div class="cinta-item"><div class="cinta-pct">{_pct(p_ronda["campeon"][e])}</div>'
        f'<div class="cinta-eq">{_eq(e)}</div></div>'
        for e in ranking[:4])

    # --- ranking de campeon ---
    filas_campeon = []
    for i, e in enumerate(ranking[:10], 1):
        p = p_ronda["campeon"][e]
        filas_campeon.append(
            f'<div class="rk"><div class="rk-num">{i:02d}</div>'
            f'<div class="rk-cuerpo"><div class="rk-linea"><span class="rk-eq">{_eq(e)}</span>'
            f'<span class="rk-pct">{_pct(p)}</span></div>{_barra(p / p_fav, i == 1)}</div></div>')

    # --- finales mas probables ---
    p_final_top = res.finales.most_common(1)[0][1] / n
    filas_finales = []
    for cruce, veces in res.finales.most_common(6):
        a, b = sorted(cruce)
        p = veces / n
        filas_finales.append(
            f'<div class="rk"><div class="rk-cuerpo"><div class="rk-linea">'
            f'<span class="rk-eq">{_eq(a)} <span class="contra">–</span> {_eq(b)}</span>'
            f'<span class="rk-pct">{_pct(p)}</span></div>{_barra(p / p_final_top)}</div></div>')

    # --- cuadro ---
    def tarjeta_octavo(f: dict) -> str:
        pl, pv = f["p_avanza_local"], 1 - f["p_avanza_local"]
        fila = lambda eq, p, fav_: (
            f'<div class="m-fila{" m-fav" if fav_ else ""}">'
            f'<span class="m-eq">{_eq(eq)}</span><span class="m-pct">{_pct(p, 0)}</span></div>')
        return (f'<div class="m"><div class="m-cab">{_fecha_es(f["fecha"])} · {f["ciudad"]}</div>'
                + fila(f["local"], pl, pl >= pv) + _barra(pl)
                + fila(f["visitante"], pv, pv > pl) + "</div>")

    def tarjeta_slot(p: dict, ronda_prob: str) -> str:
        cands = sorted(
            ((e, p_ronda[ronda_prob][e])
             for e in set(_candidatos_slot(cuadro, p["local"]) + _candidatos_slot(cuadro, p["visitante"]))),
            key=lambda t: -t[1])
        filas = "".join(
            f'<div class="m-fila mini"><span class="m-eq">{_eq(e)}</span>'
            f'<span class="m-pct">{_pct(pr, 0)}</span></div>'
            for e, pr in cands[:4])
        resto = cands[4:]
        pie = (f'<div class="m-resto">+{len(resto)} equipos, {_pct(sum(x for _, x in resto), 0)}</div>'
               if resto else "")
        ciudad = p.get("ciudad", "")
        return f'<div class="m slot"><div class="m-cab">{ciudad}</div>{filas}{pie}</div>'

    col_octavos = "".join(tarjeta_octavo(f) for f in octavos)
    col_cuartos = "".join(tarjeta_slot(p, "cuartos") for p in cuadro["cuartos"])
    col_semis = "".join(tarjeta_slot(p, "semifinales") for p in cuadro["semifinales"])
    col_final = tarjeta_slot(cuadro["final"], "final")

    # --- detalle de octavos ---
    detalles = []
    for f in octavos:
        pl = f["p_avanza_local"]
        detalles.append(f"""
    <article class="det">
      <div class="det-cab"><span>{_fecha_es(f['fecha'])} · {f['ciudad']}</span></div>
      <div class="det-cruce">
        <span class="det-eq">{_eq(f['local'])}</span>
        <span class="det-marcador">{_pct(pl, 0)} <span class="contra">/</span> {_pct(1 - pl, 0)}</span>
        <span class="det-eq der">{_eq(f['visitante'])}</span>
      </div>
      {_barra(pl)}
      <dl class="det-datos">
        <div><dt>90 minutos</dt><dd>{_pct(f['p_gana_90'], 0)} victoria · {_pct(f['p_empate_90'], 0)} empate · {_pct(f['p_pierde_90'], 0)} derrota</dd></div>
        <div><dt>Goles esperados</dt><dd>{f['lambda_local']:.2f} – {f['lambda_visitante']:.2f}</dd></div>
      </dl>
      <p class="det-notas">{_notas_factores(f)}</p>
    </article>""")

    # --- tabla ---
    filas_tabla = []
    for i, e in enumerate(ranking, 1):
        filas_tabla.append(
            f"<tr><td class='t-num'>{i}</td><td class='t-eq'>{_eq(e)}</td>"
            + "".join(f"<td class='t-p'>{_pct(p_ronda[r][e])}</td>"
                      for r in ("cuartos", "semifinales", "final", "campeon"))
            + "</tr>")

    hoy = date.today()
    ee = 1.96 * (p_fav * (1 - p_fav) / n) ** 0.5

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>El pronóstico · Mundial 2026</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Archivo+Black&family=Spectral:ital,wght@0,400;1,400&display=swap" rel="stylesheet">
<style>
  :root {{
    --papel:#f7f4ee; --blanco:#fffdf9; --tinta:#191817; --gris:#77716a;
    --linea:#dcd6cb; --acento:#c8401f; --acento-suave:#e5b8ab;
  }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  html {{ scroll-behavior:smooth; }}
  body {{
    background:var(--papel); color:var(--tinta);
    font-family:'Archivo',system-ui,sans-serif; font-size:16px; line-height:1.5;
    -webkit-font-smoothing:antialiased;
  }}
  .pagina {{ max-width:1080px; margin:0 auto; padding:0 28px 80px; }}

  /* ---------- cabecera ---------- */
  .masthead {{ padding:44px 0 0; }}
  .kicker {{
    display:flex; justify-content:space-between; align-items:baseline; gap:12px;
    font-size:.78rem; font-weight:600; letter-spacing:.18em; text-transform:uppercase;
    color:var(--gris); border-bottom:2px solid var(--tinta); padding-bottom:10px;
  }}
  .kicker b {{ color:var(--acento); }}
  h1 {{
    font-family:'Archivo Black',sans-serif; font-weight:400;
    font-size:clamp(2.4rem,6vw,4.4rem); line-height:1.02;
    letter-spacing:-.015em; margin:26px 0 18px; max-width:16ch;
  }}
  .bajada {{
    font-family:'Spectral',Georgia,serif; font-size:1.15rem; line-height:1.65;
    color:#3d3a36; max-width:62ch;
  }}
  .cinta {{
    display:grid; grid-template-columns:repeat(4,1fr); margin-top:36px;
    border-top:1px solid var(--linea); border-bottom:1px solid var(--linea);
  }}
  .cinta-item {{ padding:18px 18px 16px; border-left:1px solid var(--linea); min-width:0; }}
  .cinta-item:first-child {{ border-left:none; padding-left:0; }}
  @media (max-width:700px) {{
    .cinta {{ grid-template-columns:repeat(2,1fr); }}
    .cinta-item {{ padding:14px 12px 12px; }}
    .cinta-item:nth-child(odd) {{ border-left:none; padding-left:0; }}
    .cinta-item:nth-child(-n+2) {{ border-bottom:1px solid var(--linea); }}
    .cinta-pct {{ font-size:1.6rem; }}
  }}
  .cinta-item:first-child .cinta-pct {{ color:var(--acento); }}
  .cinta-pct {{
    font-family:'Archivo Black',sans-serif; font-size:2rem;
    font-variant-numeric:tabular-nums; letter-spacing:-.02em;
  }}
  .cinta-eq {{ font-size:.9rem; font-weight:600; margin-top:2px; }}

  /* ---------- secciones ---------- */
  section {{ margin-top:72px; }}
  .sec-cab {{
    display:flex; align-items:baseline; gap:14px;
    border-bottom:2px solid var(--tinta); padding-bottom:8px; margin-bottom:26px;
  }}
  .sec-num {{
    font-family:'Archivo Black',sans-serif; font-size:.85rem; color:var(--acento);
    letter-spacing:.08em;
  }}
  .sec-cab h2 {{
    font-size:1.35rem; font-weight:700; letter-spacing:-.01em; text-transform:none;
  }}
  .sec-cab .aparte {{ margin-left:auto; font-size:.8rem; color:var(--gris); }}

  /* ---------- listas con barras ---------- */
  .dos-col {{ display:grid; grid-template-columns:1fr 1fr; gap:56px; }}
  @media (max-width:820px) {{ .dos-col {{ grid-template-columns:1fr; gap:40px; }} }}
  .rk {{ display:flex; gap:14px; padding:11px 0; border-bottom:1px solid var(--linea); }}
  .rk-num {{
    font-family:'Archivo Black',sans-serif; font-size:.8rem; color:var(--gris);
    padding-top:3px; min-width:22px;
  }}
  .rk-cuerpo {{ flex:1; }}
  .rk-linea {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }}
  .rk-eq {{ font-weight:600; font-size:.98rem; }}
  .rk-pct {{
    font-variant-numeric:tabular-nums; font-weight:700; font-size:1.02rem;
  }}
  .contra {{ color:var(--gris); font-weight:400; }}
  .bandera {{ margin-right:.45em; }}
  h3.sub {{
    font-size:.78rem; font-weight:600; letter-spacing:.16em; text-transform:uppercase;
    color:var(--gris); margin-bottom:6px;
  }}

  .barra {{ height:4px; background:#eae5db; overflow:hidden; }}
  .barra-relleno {{ height:100%; background:var(--tinta); }}
  .barra-relleno.fuerte {{ background:var(--acento); }}

  /* ---------- cuadro ---------- */
  .cuadro {{ display:grid; grid-template-columns:1.25fr 1fr 1fr 1fr; gap:18px; }}
  @media (max-width:900px) {{ .cuadro {{ grid-template-columns:1fr 1fr; }} }}
  @media (max-width:560px) {{ .cuadro {{ grid-template-columns:1fr; }} }}
  .col-cab {{
    font-size:.72rem; font-weight:600; letter-spacing:.16em; text-transform:uppercase;
    color:var(--gris); padding-bottom:8px; border-bottom:1px solid var(--tinta);
    margin-bottom:14px;
  }}
  .col {{ display:flex; flex-direction:column; justify-content:space-around; gap:14px; height:100%; }}
  .m {{ background:var(--blanco); border:1px solid var(--linea); padding:12px 14px 13px; }}
  .m-cab {{
    font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; color:var(--gris);
    margin-bottom:8px;
  }}
  .m-fila {{ display:flex; justify-content:space-between; align-items:baseline; padding:3px 0; font-size:.92rem; }}
  .m-fila.mini {{ font-size:.85rem; padding:2px 0; }}
  .m-fav {{ font-weight:700; }}
  .m-fav .m-pct {{ color:var(--acento); }}
  .m-pct {{ font-variant-numeric:tabular-nums; font-weight:600; }}
  .m .barra {{ margin:4px 0; }}
  .m-resto {{ font-size:.75rem; color:var(--gris); margin-top:6px; }}

  /* ---------- detalle octavos ---------- */
  .det-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
  @media (max-width:820px) {{ .det-grid {{ grid-template-columns:1fr; }} }}
  .det {{ background:var(--blanco); border:1px solid var(--linea); padding:18px 20px 16px; }}
  .det-cab {{
    font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:var(--gris);
    margin-bottom:12px;
  }}
  .det-cruce {{
    display:flex; justify-content:space-between; align-items:baseline; gap:10px;
    margin-bottom:8px;
  }}
  .det-eq {{ font-weight:700; font-size:1.05rem; }}
  .det-eq.der {{ text-align:right; }}
  .det-marcador {{
    font-variant-numeric:tabular-nums; font-size:.9rem; color:var(--gris); white-space:nowrap;
  }}
  .det-datos {{ margin-top:14px; display:grid; gap:6px; }}
  .det-datos dt {{
    display:inline; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase;
    color:var(--gris);
  }}
  .det-datos dd {{ display:inline; margin-left:8px; font-size:.88rem; font-variant-numeric:tabular-nums; }}
  .det-notas {{
    margin-top:12px; padding-top:10px; border-top:1px dotted var(--linea);
    font-family:'Spectral',Georgia,serif; font-style:italic; font-size:.85rem; color:#57534d;
  }}

  /* ---------- tabla ---------- */
  .tabla-scroll {{ overflow-x:auto; }}
  table {{ width:100%; min-width:480px; border-collapse:collapse; font-size:.92rem; }}
  thead th {{
    text-align:right; font-size:.7rem; letter-spacing:.14em; text-transform:uppercase;
    color:var(--gris); font-weight:600; padding:0 10px 8px;
    border-bottom:2px solid var(--tinta);
  }}
  thead th:nth-child(2) {{ text-align:left; }}
  td {{ padding:9px 10px; border-bottom:1px solid var(--linea); }}
  .t-num {{ color:var(--gris); font-size:.8rem; width:2em; }}
  .t-eq {{ font-weight:600; white-space:nowrap; }}
  .t-p {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tbody tr:first-child td {{ background:#f1ece2; }}

  /* ---------- pie ---------- */
  .metodo {{
    margin-top:80px; border-top:2px solid var(--tinta); padding-top:16px;
    font-size:.82rem; color:var(--gris); line-height:1.7; max-width:75ch;
  }}
  .metodo b {{ color:var(--tinta); }}
</style>
</head>
<body>
<div class="pagina">

  <header class="masthead">
    <div class="kicker">
      <span><b>El pronóstico</b> — Mundial 2026 · fase eliminatoria</span>
      <span>{hoy.day} de {MESES[hoy.month]} de {hoy.year}</span>
    </div>
    <h1>{titular}</h1>
    <p class="bajada">{bajada}</p>
    <div class="cinta">{cinta}</div>
  </header>

  <section>
    <div class="sec-cab"><span class="sec-num">Nº 1</span><h2>La carrera por el título</h2>
      <span class="aparte">{n:,} torneos simulados</span></div>
    <div class="dos-col">
      <div><h3 class="sub">Probabilidad de ser campeón</h3>{''.join(filas_campeon)}</div>
      <div><h3 class="sub">Las finales que más se repiten</h3>{''.join(filas_finales)}</div>
    </div>
  </section>

  <section>
    <div class="sec-cab"><span class="sec-num">Nº 2</span><h2>El cuadro, casilla a casilla</h2>
      <span class="aparte">la final: 19 de julio, MetLife Stadium</span></div>
    <div class="cuadro">
      <div><div class="col-cab">Octavos</div><div class="col">{col_octavos}</div></div>
      <div><div class="col-cab">Cuartos</div><div class="col">{col_cuartos}</div></div>
      <div><div class="col-cab">Semifinales</div><div class="col">{col_semis}</div></div>
      <div><div class="col-cab">Final</div><div class="col">{col_final}</div></div>
    </div>
  </section>

  <section>
    <div class="sec-cab"><span class="sec-num">Nº 3</span><h2>Los octavos, bajo la lupa</h2></div>
    <div class="det-grid">{''.join(detalles)}</div>
  </section>

  <section>
    <div class="sec-cab"><span class="sec-num">Nº 4</span><h2>Todos los caminos</h2>
      <span class="aparte">probabilidad de alcanzar cada ronda</span></div>
    <div class="tabla-scroll">
    <table>
      <thead><tr><th></th><th>Equipo</th><th>Cuartos</th><th>Semifinal</th><th>Final</th><th>Campeón</th></tr></thead>
      <tbody>{''.join(filas_tabla)}</tbody>
    </table>
    </div>
  </section>

  <p class="metodo">
    <b>Cómo se calcula.</b> La fuerza de cada selección mezcla su rating Elo (70&thinsp;%) con el
    Elo que implica el valor de mercado de su plantilla (30&thinsp;%; regresión
    Elo&thinsp;~&thinsp;log&thinsp;VM, R²&thinsp;=&thinsp;{datos.regresion_mercado['r2']:.2f}). Cada
    partido ajusta por localía (+80 para anfitriones en su país), calor según la sensación térmica
    del estadio y la habituación de cada equipo (sin efecto bajo techo climatizado) y altitud por
    encima de 1.200&thinsp;m. Los marcadores salen de un Poisson bivariado con corrección de
    Dixon-Coles (&rho;&thinsp;=&thinsp;{rho}; &beta; calibrada&thinsp;=&thinsp;{beta:.3f}) y cada
    eliminatoria juega 90 minutos, prórroga y penales. Los ratings se actualizan dentro de cada
    torneo simulado (K&thinsp;=&thinsp;60) y cada torneo perturba las fuerzas con
    N(0,&thinsp;35&thinsp;Elo) para propagar la incertidumbre de los ratings. Margen del favorito:
    ±{100 * ee:.1f} puntos al 95&thinsp;%. Datos: Elo estilo eloratings.net, valores de Transfermarkt
    (jun-2026), climatología de julio por sede. Nada de esto es una promesa: es la frecuencia con la
    que ocurre cada cosa en {n:,} mundiales simulados.
  </p>

</div>
</body>
</html>"""
    ruta.write_text(html, encoding="utf-8")
