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
    consulta = oraculo.consulta
    tiene_real = oraculo.reales
    rondas, detalle = [], ([] if guardar_detalle else None)
    total = reales = 0

    def ejecutar_lista(candidatos, numero_lista):
        """Ejecuta la eliminación normal sobre una de las dos listas."""
        rng = random.Random(semilla)
        activos = list(candidatos)
        rondas_lista, detalle_lista = [], []
        total_lista = reales_lista = 0
        r = 0
        while len(activos) > 1:
            n = min(n0 * factor ** r, n_max)
            muestra = rng.sample(range(oraculo.n_instancias), n)
            cubetas = [[] for _ in range(n + 1)]
            reales_r = 0
            for i in activos:
                aciertos = 0
                for j in muestra:
                    valor, es_real = consulta(i, j)
                    aciertos += valor
                    reales_r += es_real
                cubetas[aciertos].append(i)
                if guardar_detalle and i in tiene_real:
                    detalle_lista.append((r, i, aciertos, n))
            consultas_r = len(activos) * n
            total_lista += consultas_r
            reales_lista += reales_r
            k = len(activos) // 2
            sobrevive = set()
            corte = None
            for aciertos in range(n, -1, -1):
                for i in cubetas[aciertos]:
                    if len(sobrevive) == k:
                        break
                    sobrevive.add(i)
                    corte = aciertos
                if len(sobrevive) == k:
                    break
            mejor_a = next(a for a in range(n, -1, -1) if cubetas[a])
            rondas_lista.append({
                "lista": numero_lista, "ronda": r, "activas": len(activos),
                "instancias_por_config": n, "consultas_ronda": consultas_r,
                "consultas_acumuladas": total_lista, "consultas_reales": reales_r,
                "consultas_solo_para_contar": consultas_r - reales_r,
                "activas_con_respuesta_real": sum(1 for i in activos if i in tiene_real),
                "sobreviven": k, "mejor_aciertos": mejor_a,
                "mejor_config": cubetas[mejor_a][0], "aciertos_de_corte": corte,
                "muestra": [oraculo.ids[j] for j in muestra],
            })
            activos = [i for i in activos if i in sobrevive]
            r += 1
        return activos[0], rondas_lista, detalle_lista, total_lista, reales_lista

    with Cronometro() as reloj:
        corte = N // 2
        listas = (list(range(0, corte)), list(range(corte, N)))
        resultados = [ejecutar_lista(lista, numero) for numero, lista in enumerate(listas, 1) if lista]
        ganadores = [resultado[0] for resultado in resultados]
        for resultado in resultados:
            rondas.extend(resultado[1])
            if detalle is not None:
                detalle.extend(resultado[2])
            total += resultado[3]
            reales += resultado[4]

        # Comparación final de los ganadores de las dos listas sobre todo el lote.
        precisiones = []
        for ganador in ganadores:
            aciertos = 0
            reales_ganador = 0
            for instancia in range(oraculo.n_instancias):
                valor, es_real = consulta(ganador, instancia)
                aciertos += valor
                reales_ganador += es_real
            precisiones.append(aciertos / oraculo.n_instancias)
            total += oraculo.n_instancias
            reales += reales_ganador
        elegido = max(zip(ganadores, precisiones), key=lambda par: (par[1], -par[0]))[0]

    return ResultadoMitades(N=N, semilla=semilla, elegido=elegido, consultas=total,
                            consultas_reales=reales, consultas_solo_para_contar=total - reales,
                            rondas=rondas, segundos=reloj.segundos, detalle=detalle)
