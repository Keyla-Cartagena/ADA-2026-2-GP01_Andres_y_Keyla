"""Eliminación sucesiva por mitades (la regla de la guía) sobre el espacio completo.

Regla (guía de la segunda entrega y cuaderno Segunda_entrega_Elim_sucesiva.ipynb):

  1. A_0 = todas las configuraciones del espacio (N = 32 768 con temperatura 0.0,
     98 304 con las temperaturas 0.0, 0.3 y 0.7).
  2. En la ronda r = 0, 1, 2, ... cada configuración activa se consulta sobre
     n_r = min(n0 · 2^r, n_max) instancias de búsqueda, con n0 = 1 y n_max = 100.
     Las n_r instancias se sortean sin reemplazo con la semilla, una sola muestra
     por ronda para todas las configuraciones (así se comparan sobre las mismas).
  3. Se ordenan por aciertos en la ronda y sobrevive la mitad, ⌊|A_r| / 2⌋.
     En empate gana el menor índice (el mismo desempate fijo del resto de la entrega).
  4. Se para cuando queda una sola configuración; esa configuración no se vuelve
     a consultar.

Consultas: Q(N) = Σ_r |A_r| · min(n0·2^r, n_max), con |A_r| = ⌊N / 2^r⌋ y
r = 0, ..., ⌊log₂ N⌋ − 1. Con la regla de la guía Q(32 768) = 280 376 y
Q(98 304) = 841 428 (16 rondas en vez de 15).

Costo. Cada consulta cuesta O(1). La ronda r hace |A_r|·n_r consultas, reparte las
configuraciones en n_r + 1 cubetas según sus aciertos (O(|A_r| + n_r)), recorre
las cubetas de mayor a menor hasta juntar ⌊|A_r|/2⌋ y filtra A_r en orden de
índice (O(|A_r|)). Como Σ_r |A_r| ≤ 2N y n_r ≤ n_max:

    T(N) = Θ(Q(N) + N),  con  Q(N) ≤ N·(⌈log₂ n_max⌉ + 2·n_max / 2^⌈log₂ n_max⌉)

y con n_max = 100 fijo, Q(N) ≈ 8.56·N, así que T(N) = Θ(N). La variante de
temperatura solo cambia N por 3N: T(3N) ≈ 3·T(N), con una ronda más.

El oráculo (``OraculoConteo``) da la respuesta real del modelo cuando está en la
caché y, si no, un puntaje fijo **solo para contar**. Este módulo cuenta por
separado las consultas reales y las de conteo.
"""

import random
from dataclasses import dataclass, field

from .comun import Cronometro

N0 = 1
N_MAX = 100
FACTOR = 2


def calendario(N, n0=N0, n_max=N_MAX, factor=FACTOR):
    """[(ronda, activas, instancias por configuración, consultas de la ronda)] sin consultar nada."""
    filas, activas, r = [], N, 0
    while activas > 1:
        n = min(n0 * factor ** r, n_max)
        filas.append((r, activas, n, activas * n))
        activas //= 2
        r += 1
    return filas


def consultas_esperadas(N, n0=N0, n_max=N_MAX, factor=FACTOR):
    return sum(f[3] for f in calendario(N, n0, n_max, factor))


@dataclass
class ResultadoMitades:
    N: int
    semilla: int
    elegido: int
    consultas: int
    consultas_reales: int
    consultas_solo_para_contar: int
    rondas: list                       # una fila (dict) por ronda
    segundos: float
    detalle: list = field(default=None, repr=False)   # (ronda, configuración, aciertos, consultas reales)


def eliminacion_por_mitades(oraculo, semilla, N=None, n0=N0, n_max=N_MAX, factor=FACTOR,
                            guardar_detalle=False):
    """Ejecuta la regla de la guía sobre las configuraciones 0, ..., N − 1 del oráculo."""
    N = oraculo.N if N is None else N
    if n_max > oraculo.n_instancias:
        raise ValueError(f"n_max = {n_max} pasa de las {oraculo.n_instancias} instancias de búsqueda")
    rng = random.Random(semilla)
    consulta = oraculo.consulta
    tiene_real = oraculo.reales
    rondas, detalle = [], ([] if guardar_detalle else None)
    total = reales = 0
    with Cronometro() as reloj:
        activos = list(range(N))
        r = 0
        while len(activos) > 1:
            n = min(n0 * factor ** r, n_max)
            muestra = rng.sample(range(oraculo.n_instancias), n)
            cubetas = [[] for _ in range(n + 1)]
            reales_r = 0
            for i in activos:                       # índice creciente
                a = 0
                for j in muestra:
                    v, real = consulta(i, j)
                    a += v
                    reales_r += real
                cubetas[a].append(i)
                if detalle is not None and i in tiene_real:
                    detalle.append((r, i, a, n))
            consultas_r = len(activos) * n
            total += consultas_r
            reales += reales_r
            k = len(activos) // 2
            sobrevive = set()
            corte = None
            for a in range(n, -1, -1):              # de más a menos aciertos; dentro, menor índice
                for i in cubetas[a]:
                    if len(sobrevive) == k:
                        break
                    sobrevive.add(i)
                    corte = a
                if len(sobrevive) == k:
                    break
            mejor_a = next(a for a in range(n, -1, -1) if cubetas[a])
            rondas.append({
                "ronda": r, "activas": len(activos), "instancias_por_config": n,
                "consultas_ronda": consultas_r, "consultas_acumuladas": total,
                "consultas_reales": reales_r, "consultas_solo_para_contar": consultas_r - reales_r,
                "activas_con_respuesta_real": sum(1 for i in activos if i in tiene_real),
                "sobreviven": k, "mejor_aciertos": mejor_a, "mejor_config": cubetas[mejor_a][0],
                "aciertos_de_corte": corte,
                "muestra": [oraculo.ids[j] for j in muestra],
            })
            activos = [i for i in activos if i in sobrevive]
            r += 1

        # Regla 1 de la sustentación individual: al terminar la eliminación
        # se prueba cambiar una sola ranura de la configuración elegida.
        # Si un vecino mejora la precisión sobre todas las instancias, se
        # acepta y se reinicia el recorrido hasta que no haya mejora.
        from .espacio import RANURAS, indice_de_tupla, tupla_de_indice

        elegido = activos[0] if activos else None
        consultas_regla = 0
        if elegido is not None:
            temperaturas = getattr(oraculo, "T", 1)

            def precision_completa(indice):
                aciertos = 0
                reales_completas = 0
                for instancia in range(oraculo.n_instancias):
                    valor, real = oraculo.consulta(indice, instancia)
                    aciertos += valor
                    reales_completas += real
                return aciertos / oraculo.n_instancias, reales_completas

            precision_elegido, reales_elegido = precision_completa(elegido)
            consultas_regla += oraculo.n_instancias
            reales += reales_elegido
            hubo_mejora = True
            while hubo_mejora:
                hubo_mejora = False
                base, temperatura = divmod(elegido, temperaturas)
                actual = list(tupla_de_indice(base))
                for ranura in range(len(RANURAS)):
                    for opcion in range(8):
                        if opcion == actual[ranura]:
                            continue
                        vecino = actual[:]
                        vecino[ranura] = opcion
                        indice_vecino = indice_de_tupla(tuple(vecino)) * temperaturas + temperatura
                        if indice_vecino >= N:
                            continue
                        precision_vecino, reales_vecino = precision_completa(indice_vecino)
                        consultas_regla += oraculo.n_instancias
                        reales += reales_vecino
                        if precision_vecino > precision_elegido:
                            elegido = indice_vecino
                            precision_elegido = precision_vecino
                            hubo_mejora = True
                            break
                    if hubo_mejora:
                        break
            total += consultas_regla
    return ResultadoMitades(N=N, semilla=semilla, elegido=elegido, consultas=total,
                            consultas_reales=reales, consultas_solo_para_contar=total - reales,
                            rondas=rondas, segundos=reloj.segundos, detalle=detalle)
