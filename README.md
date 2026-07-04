# SISTEMA_FUTBOL — Predicción del Mundial 2026

Sistema de predicción probabilística del Mundial 2026. Modelo multifactor:
**ratings Elo + valor de mercado** como fuerza base, ajustes por partido de
**localía, calor (meteorología por estadio) y altitud**, un **modelo de goles
Poisson bivariado con corrección de Dixon-Coles**, **incertidumbre de ratings
propagada** y **simulación Monte Carlo** del cuadro real de eliminatorias
(octavos de final en adelante, cruces confirmados al 3-jul-2026).

## Uso

```
python main.py                    # 100.000 torneos simulados
python main.py --sims 500000      # más precisión (error MC ~ 1/sqrt(N))
python main.py --semilla 7        # reproducible
```

Requiere Python ≥ 3.10 y `numpy`. Genera en `resultados/`:

- `pronostico.html` — **informe visual** (ábrelo en el navegador: `start resultados\pronostico.html`)
- `pronostico.md` — informe legible con todas las probabilidades
- `probabilidades.csv` — P(cuartos), P(semis), P(final), P(campeón) por equipo
- `octavos.csv` — análisis analítico partido a partido

## El modelo, paso a paso

### 1. Fuerza de los equipos: Elo

Cada equipo tiene un rating Elo `R` (escala de eloratings.net) en
[data/equipos.json](data/equipos.json). La probabilidad de victoria implícita
entre dos equipos con diferencia `d = R_A − R_B + H` es la curva logística
clásica:

```
W(d) = 1 / (1 + 10^(−d/400))
```

`H` es la **ventaja de localía** (80 puntos Elo) y se aplica únicamente cuando
un anfitrión (México, EE. UU., Canadá) juega en su propio país — el calendario
real hace que EE. UU. la conserve hasta la final (MetLife) y México solo en su
octavo en CDMX.

### 1b. Valor de mercado (fuerza compuesta)

La evidencia empírica (Peeters 2018; Müller, Simons y Weinmann 2017) muestra
que el valor de mercado de la plantilla predice resultados tan bien como los
rankings. En vez de fijar un peso a ojo, [src/factores.py](src/factores.py)
ajusta por **mínimos cuadrados** la regresión

```
Elo ~ a + b·log(VM)          (R² = 0.72 con los 16 equipos vivos)
```

y define la fuerza compuesta como la mezcla `S = 0.7·Elo + 0.3·(a + b·log VM)`.
Solo mueve a un equipo cuando el mercado *discrepa* de su Elo — el residuo de
la regresión es exactamente la información nueva. Efectos actuales: Inglaterra
+19, Francia +14, EE. UU. +28 (plantillas mejores que su Elo); Argentina −42,
España −40 (rinden por encima de su valor de plantilla).

### 1c. Meteorología y altitud (por estadio y partido)

Cada partido de [data/cuadro.json](data/cuadro.json) lleva su clima previsto:
sensación térmica, altitud y si el estadio es cubierto/climatizado (Houston,
Dallas, Atlanta, Vancouver sí; Filadelfia, Nueva York, el Azteca... no).

- **Calor**: `malus = 5 · max(0, sensación − 24 °C) · (1 − adaptación_calor)`
  puntos Elo. Noruega en Nueva York a 31 °C pierde ~23 puntos; Brasil casi
  nada. Bajo techo climatizado no hay efecto. El calor además reduce el ritmo:
  el total de goles esperado se multiplica por `1 − 0.008·(sensación − 24)`.
- **Altitud**: `malus = 70 · max(0, altitud − 1200 m)/1000 · (1 − adaptación_altitud)`.
  Inglaterra en el Azteca (2.240 m): −58 puntos; México (adaptado): 0.

Las adaptaciones por equipo (0–1) están en `data/equipos.json` y son editables.

### 1d. Incertidumbre de los ratings

Un Elo es una estimación con error, no la verdad. Cada torneo simulado
perturba la fuerza de cada equipo con `N(0, σ = 35 Elo)` (estilo
FiveThirtyEight). Esto ensancha las colas y **evita la sobreconfianza** — sin
ello el modelo daría probabilidades sistemáticamente demasiado extremas. En
las probabilidades analíticas por partido la incertidumbre se integra con
cuadratura de Gauss-Hermite sobre `d ~ N(d₀, √2·σ)`.

### 2. De Elo a goles esperados

La expectativa Elo da probabilidad de victoria pero no marcadores, y sin
marcadores no hay empates, prórrogas ni diferencia de goles. Se usa un mapeo
log-lineal:

```
λ_A = exp(α + β·d/100)        λ_B = exp(α − β·d/100)
```

- `α = ln(μ_T / 2)` fija el total de goles esperado entre equipos parejos
  (μ_T = 2.65, promedio histórico de Mundiales).
- `β` **no se elige a mano: se calibra numéricamente** (búsqueda por sección
  áurea) minimizando el error cuadrático entre la probabilidad de victoria que
  implica el modelo de Poisson y la expectativa Elo `W(d)` sobre
  `d ∈ [−800, 800]`. Resultado: `β ≈ 0.214`. Así el modelo de goles es
  *consistente* con la evidencia empírica condensada en el Elo.

### 3. Distribución conjunta del marcador: Dixon-Coles

Los goles de cada equipo se modelan como Poisson, pero la independencia pura
sobreestima algunos marcadores bajos. Se aplica la corrección de
**Dixon & Coles (1997)**:

```
P(x, y) = τ_ρ(x, y) · Pois(x; λ_A) · Pois(y; λ_B)
```

donde `τ_ρ` ajusta las celdas (0,0), (1,0), (0,1), (1,1) con `ρ = −0.10`
(valor empírico estándar) y la malla 0–10 goles se renormaliza. De esta matriz
salen P(victoria), P(empate) y P(derrota) en 90 minutos de forma **analítica**.

### 4. Prórroga y penales

- Si hay empate en 90', se simula la prórroga con el mismo modelo y tasas
  escaladas por 30/90.
- Si persiste el empate, la tanda de penales se modela como
  `P = 0.5 + 0.2·(W(d) − 0.5)`: casi una moneda al aire (que es lo que dice la
  evidencia empírica) con una fracción pequeña de la ventaja de calidad.

La probabilidad **analítica** de superar una eliminatoria completa es entonces:

```
P(avanzar) = P(ganar 90') + P(empate 90')·[P(ganar prórroga) + P(empate prórroga)·P(ganar penales)]
```

### 5. Elo dinámico dentro del torneo

Dentro de cada torneo simulado los ratings se actualizan tras cada partido con
la regla de eloratings.net:

```
R' = R + K · G(dg) · (resultado − W(d))      K = 60 (Mundial)
```

con `G` el multiplicador por diferencia de goles (1 / 1.5 / (11+dg)/8). Esto
propaga *momentum*: un equipo que elimina a un favorito llega más fuerte a la
siguiente ronda, como cabría esperar.

### 6. Monte Carlo sobre el cuadro real

Se simulan N torneos completos sobre el cuadro oficial de
[data/cuadro.json](data/cuadro.json). El lado izquierdo del cuadro contiene a
Francia, España, Portugal, Marruecos, Bélgica…; el derecho a Argentina, Brasil,
Inglaterra, Colombia… — por eso Francia y España solo pueden cruzarse en
semifinales, nunca en la final. Agregando las N trayectorias se obtienen las
probabilidades de alcanzar cada ronda y de ser campeón, con error estándar
Monte Carlo `√(p(1−p)/N)` — con N = 100.000, ±0.3 puntos porcentuales al 95 %
para el favorito.

## Resultado (100.000 simulaciones, modelo multifactor, 4-jul-2026)

| Equipo | Campeón |
|---|---|
| **España** | **24.5 %** |
| Argentina | 23.4 % |
| Francia | 14.7 % |
| Inglaterra | 9.5 % |
| Brasil | 8.4 % |
| Portugal | 6.0 % |

Final más probable: **Argentina vs España** (16.8 % de las simulaciones),
seguida de Argentina vs Francia (12.3 %). Las probabilidades son menos
extremas que con Elo puro: es el efecto combinado de la incertidumbre de
ratings (σ = 35) y de que el mercado favorece a Francia e Inglaterra. México
sube a 38.8 % de pasar a cuartos gracias a localía + altitud del Azteca.

## Limitaciones honestas

- El Elo condensa la historia reciente pero no lesiones, sanciones ni estado
  de forma del día; edita `data/equipos.json` si tienes mejor información.
- Los valores de mercado son de Transfermarkt (jun-2026) redondeados; los
  climas son climatología de julio, no el parte del día del partido. Todo
  vive en `data/` y es editable.
- `ρ`, la ventaja de localía, K_CALOR, K_ALTITUD y σ son valores tomados de
  la literatura, no reestimados con datos de este Mundial (8 partidos no dan
  para reestimar nada). El peso del mercado (30 %) es la única perilla
  subjetiva; la pendiente de la regresión sí se estima de los datos.
- El cuadro (quién se cruza con quién) vive en `data/cuadro.json`; si FIFA
  publica algún cruce distinto, se corrige ahí y se reejecuta.
