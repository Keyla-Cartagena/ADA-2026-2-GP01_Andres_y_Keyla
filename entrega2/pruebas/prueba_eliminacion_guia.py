"""Pruebas de la eliminación sucesiva con la regla de la guía y de su variante de temperatura.

Uso, desde la raíz del repositorio:

    python entrega2/pruebas/prueba_eliminacion_guia.py

Datos: la caché real de Qwen3-1.7B y, para la lógica, casos pequeños escritos a
mano con valores explícitos. Las consultas sin respuesta real usan el puntaje fijo
solo para contar; las pruebas verifican que se cuentan aparte y que nunca se
presentan como respuestas del modelo.
"""

import itertools
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

from bandidos.eliminacion_mitades import calendario, consultas_esperadas, eliminacion_por_mitades  # noqa: E402
from bandidos.espacio import RANURAS  # noqa: E402
from bandidos.oraculo_conteo import PUNTAJE_SOLO_PARA_CONTAR, OraculoConteo, OraculoReales  # noqa: E402
from bandidos.oraculos import OraculoCache  # noqa: E402


class OraculoAMano:
    """N configuraciones definidas a mano: cada una es su lista de 0/1 por instancia."""

    def __init__(self, respuestas):
        self.N = len(respuestas)
        self.n_instancias = len(respuestas[0])
        self.ids = [str(j) for j in range(self.n_instancias)]
        self.reales = {i: r for i, r in enumerate(respuestas)}

    def consulta(self, i, j):
        return self.reales[i][j], True


PRUEBAS = []


def prueba(f):
    PRUEBAS.append(f)
    return f


UNA = OraculoConteo((0.0,))
TRES = OraculoConteo((0.0, 0.3, 0.7))


@prueba
def conteos_de_la_guia():
    assert consultas_esperadas(32768) == 280376
    assert consultas_esperadas(98304) == 841428
    assert len(calendario(32768)) == 15 and len(calendario(98304)) == 16


@prueba
def calendario_dobla_y_topa_en_100():
    for r, activas, n, q in calendario(98304):
        assert n == min(2 ** r, 100) and q == activas * n and activas == 98304 // 2 ** r


@prueba
def control_32768_cuenta_280376():
    res = eliminacion_por_mitades(UNA, 1)
    assert UNA.N == 32768 and res.consultas == 280376 and len(res.rondas) == 15
    assert res.consultas_reales + res.consultas_solo_para_contar == res.consultas


@prueba
def control_98304_cuenta_841428():
    res = eliminacion_por_mitades(TRES, 1)
    assert TRES.N == 98304 and res.consultas == 841428 and len(res.rondas) == 16


@prueba
def conteo_no_depende_de_la_semilla_ni_del_tamano():
    for s in (0, 7, 123):
        assert eliminacion_por_mitades(UNA, s).consultas == 280376
    for N in (1, 2, 3, 5, 100, 1000, 4097):
        assert eliminacion_por_mitades(TRES, 0, N=N).consultas == consultas_esperadas(N)


@prueba
def traza_por_ronda_consistente():
    res = eliminacion_por_mitades(TRES, 1)
    acum = 0
    for k, f in enumerate(res.rondas):
        acum += f["consultas_ronda"]
        assert f["ronda"] == k and f["consultas_acumuladas"] == acum
        assert f["instancias_por_config"] == min(2 ** k, 100) == len(set(f["muestra"]))
        assert f["sobreviven"] == f["activas"] // 2
        if k + 1 < len(res.rondas):
            assert res.rondas[k + 1]["activas"] == f["sobreviven"]


@prueba
def misma_semilla_misma_traza():
    a, b = eliminacion_por_mitades(UNA, 5), eliminacion_por_mitades(UNA, 5)
    assert a.elegido == b.elegido and a.rondas == b.rondas


@prueba
def orden_del_espacio_como_oraculo_espacio():
    # oraculo.espacio(temperaturas) = product(*ranuras, temperaturas): temperatura al final.
    esperado = [dict(zip(RANURAS, c), temperatura=t)
                for *c, t in itertools.product(*[range(8)] * 5, (0.0, 0.3, 0.7))]
    for i in (0, 1, 2, 3, 4, 1000, 98303):
        assert TRES.config(i) == esperado[i]
    assert UNA.config(1234) == esperado[1234 * 3]


@prueba
def respuestas_reales_coinciden_con_la_cache():
    cache = OraculoCache()
    assert len(UNA.completas) == cache.K == 150
    for k, i in enumerate(cache.indice_espacio):
        assert UNA.precision_real(i) == cache.precision(k)
        for j in (0, 17, 99):
            assert UNA.consulta(i, j) == (cache.recompensa(k, j), True)
    # Con tres temperaturas, las mismas configuraciones de t = 0.0 conservan sus respuestas.
    for i in cache.indice_espacio[:10]:
        assert TRES.reales[3 * i] == UNA.reales[i]


@prueba
def sin_respuesta_real_es_puntaje_fijo_marcado():
    sin = next(i for i in range(UNA.N) if i not in UNA.reales)
    assert UNA.consulta(sin, 0) == (PUNTAJE_SOLO_PARA_CONTAR, False)
    # No hay respuestas reales con temperatura 0.3 ni 0.7: todas son de conteo.
    assert all(i % 3 == 0 for i in TRES.reales)
    assert TRES.consulta(1, 0) == (PUNTAJE_SOLO_PARA_CONTAR, False)


@prueba
def caso_a_mano_gana_la_mejor():
    # 8 configuraciones, 4 instancias; la 5 acierta todo y las demás nada.
    resp = [[0, 0, 0, 0] for _ in range(8)]
    resp[5] = [1, 1, 1, 1]
    o = OraculoAMano(resp)
    for s in range(20):
        res = eliminacion_por_mitades(o, s, n_max=4)
        assert res.elegido == 5 and res.consultas == consultas_esperadas(8, n_max=4) == 8 + 8 + 8


@prueba
def caso_a_mano_desempate_menor_indice():
    # Todas empatan: sobreviven siempre las de menor índice y queda la 0.
    o = OraculoAMano([[1, 0, 1, 0]] * 6)
    res = eliminacion_por_mitades(o, 3, n_max=4)
    assert res.elegido == 0 and [f["activas"] for f in res.rondas] == [6, 3]


@prueba
def caso_a_mano_eliminada_por_ruido():
    # Con n0 = 1 la mejor (la 3, acierta 3 de 4) cae en la ronda 0 si la única
    # instancia sorteada es su fallo: todas empatan en 0 y siguen las de menor índice.
    resp = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 0]]
    o = OraculoAMano(resp)
    ganadores, cayo_en_ronda_0 = set(), 0
    for s in range(50):
        res = eliminacion_por_mitades(o, s, n_max=4)
        ganadores.add(res.elegido)
        if res.rondas[0]["muestra"] == ["3"]:
            cayo_en_ronda_0 += 1
            assert res.elegido != 3
    assert 3 in ganadores and len(ganadores) > 1 and cayo_en_ronda_0 > 0


@prueba
def oraculo_reales_150_todas_reales():
    o = OraculoReales()
    res = eliminacion_por_mitades(o, 1)
    esperado = consultas_esperadas(o.N)
    return (o.N == 150 and esperado == 992 and res.consultas == 992 and res.consultas_reales == 992
            and res.consultas_solo_para_contar == 0 and len(res.rondas) == 7
            and all(o.config(k)["temperatura"] == 0.0 for k in range(o.N)))


@prueba
def oraculo_reales_ganador_con_precision_real():
    o = OraculoReales()
    cache = OraculoCache()
    res = eliminacion_por_mitades(o, 2)
    k = res.elegido
    return (cache.K == o.N and abs(o.precision_real(k) - cache.precision(k)) < 1e-12
            and o.config(k) == cache.config(k)
            and all(abs(o.precision_real(i) - cache.precision(i)) < 1e-12 for i in range(o.N)))


@prueba
def desempate_azar_mismo_conteo_y_reproducible():
    o = OraculoReales()
    a = eliminacion_por_mitades(o, 5, desempate="azar")
    b = eliminacion_por_mitades(o, 5, desempate="azar")
    por_defecto = eliminacion_por_mitades(o, 5)
    return (a.consultas == 992 and a.elegido == b.elegido and [f["sobreviven"] for f in a.rondas] == [f["sobreviven"] for f in por_defecto.rondas]
            and por_defecto.desempate == "indice" and a.desempate == "azar"
            and consultas_esperadas(32768) == 280376)


@prueba
def desempate_azar_no_favorece_indices_bajos():
    o = OraculoReales()
    indice = sum(eliminacion_por_mitades(o, s).elegido == 0 for s in range(200))
    azar = sum(eliminacion_por_mitades(o, s, desempate="azar").elegido == 0 for s in range(200))
    return indice >= 20 and azar <= 3


@prueba
def desempate_azar_caso_a_mano_gana_la_mejor():
    o = OraculoAMano([[0] * 8] * 7 + [[1] * 8])
    return all(eliminacion_por_mitades(o, s, n_max=8, desempate="azar").elegido == 7 for s in range(20))


def main():
    fallos = 0
    for f in PRUEBAS:
        try:
            f()
            print(f"ok     {f.__name__}")
        except AssertionError as e:
            fallos += 1
            print(f"FALLA  {f.__name__}: {e}")
    print(f"\n{len(PRUEBAS) - fallos} de {len(PRUEBAS)} comprobaciones correctas")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
