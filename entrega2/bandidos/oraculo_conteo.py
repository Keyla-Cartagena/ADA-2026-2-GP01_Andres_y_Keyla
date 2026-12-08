"""Oráculo para el conteo de la eliminación sucesiva sobre el espacio completo.

El espacio completo tiene 8⁵ = 32 768 configuraciones con temperatura 0.0, y
98 304 con las tres temperaturas (0.0, 0.3, 0.7). Solo hay respuestas reales del
modelo ``Qwen/Qwen3-1.7B`` para una parte muy pequeña de él (las de la caché de la
primera entrega, todas con temperatura 0.0). Este oráculo responde así cada
consulta (configuración, instancia):

  - si la caché tiene la respuesta real de ese par, devuelve su 0 o 1 real;
  - si no la tiene, devuelve el PUNTAJE FIJO ``PUNTAJE_SOLO_PARA_CONTAR`` (0).

**El puntaje fijo es solo para contar.** No es una respuesta del modelo ni una
estimación de ella: sirve únicamente para que el algoritmo recorra las rondas y
se pueda verificar el número de consultas que pide la guía (280 376 y 841 428).
Ninguna precisión, ganador o comparación que dependa de él es un resultado. Cada
consulta devuelve además si fue real o de conteo, y los scripts cuentan las dos
por separado.

El orden de las configuraciones es el de ``oraculo.espacio(temperaturas)``:
``itertools.product`` de las cinco ranuras y la temperatura, con la temperatura
como dígito menos significativo. Con temperatura fija en 0.0 el índice coincide
con el de ``bandidos/espacio.py``.
"""

import gzip
import hashlib
import json
from pathlib import Path

from .espacio import RANURAS, config_de_tupla, tupla_de_indice
from .oraculos import CACHE, CACHE_AMPLIADA, DATOS, MODELO, RAIZ, SEMILLA_CACHE, ids_busqueda

TEMPERATURAS = (0.0, 0.3, 0.7)
PUNTAJE_SOLO_PARA_CONTAR = 0
AVISO = ("PUNTAJE FIJO SOLO PARA CONTAR: las consultas sin respuesta real en la caché "
         f"valen {PUNTAJE_SOLO_PARA_CONTAR}; no son respuestas del modelo y el ganador no es un resultado")


def huella(config):
    """Misma fórmula que ``oraculo._id_config`` (sin importar oraculo.py, que necesita torch)."""
    return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


class OraculoConteo:
    """Espacio completo (una o tres temperaturas) con respuestas reales donde existen.

    Atributos:
        N               número de configuraciones (32 768 o 98 304)
        n_instancias    100 instancias de búsqueda del curso
        reales          {índice: lista de 0/1/None por instancia} solo para las
                        configuraciones con al menos una respuesta real
    """

    def __init__(self, temperaturas=(0.0,), rutas_cache=None):
        self.temperaturas = tuple(float(t) for t in temperaturas)
        self.T = len(self.temperaturas)
        self.N = 8 ** len(RANURAS) * self.T
        self.ids = ids_busqueda(DATOS)
        self.n_instancias = len(self.ids)
        if rutas_cache is None:
            rutas_cache = [CACHE, CACHE_AMPLIADA["curso"]]
        rutas_cache = [Path(r) for r in rutas_cache if Path(r).exists()]
        self.rutas_cache = [str(r.relative_to(RAIZ)) for r in rutas_cache]
        por_config = {}
        for ruta in rutas_cache:
            cache = json.load(gzip.open(ruta, "rt", encoding="utf-8"))
            for clave, valor in cache.items():
                modelo, h, iid, semilla = clave.split("|")
                if modelo == MODELO and semilla == SEMILLA_CACHE:
                    por_config.setdefault(h, {})[iid] = int(valor[0])
        self.reales = {}
        for i in range(self.N):
            resp = por_config.get(huella(self.config(i)))
            if resp:
                fila = [resp.get(iid) for iid in self.ids]
                if any(v is not None for v in fila):
                    self.reales[i] = fila
        self.completas = sorted(i for i, f in self.reales.items() if all(v is not None for v in f))

    def config(self, i):
        base, t = divmod(i, self.T)
        return config_de_tupla(tupla_de_indice(base), self.temperaturas[t])

    def consulta(self, i, j):
        """(valor, es_real) de la consulta (configuración i, instancia de búsqueda j)."""
        fila = self.reales.get(i)
        if fila is not None:
            v = fila[j]
            if v is not None:
                return v, True
        return PUNTAJE_SOLO_PARA_CONTAR, False

    def precision_real(self, i):
        """Precisión real sobre las 100 instancias, o None si falta alguna respuesta real."""
        fila = self.reales.get(i)
        if fila is None or any(v is None for v in fila):
            return None
        return sum(fila) / len(fila)


class OraculoReales:
    """Solo las configuraciones con las 100 respuestas reales (150 con la caché del curso).

    A diferencia de ``OraculoConteo``, aquí NINGUNA consulta usa el puntaje fijo:
    todas son respuestas reales de ``Qwen/Qwen3-1.7B`` y todas tienen temperatura 0.0.
    La eliminación sucesiva por mitades corre sobre estas N = 150 configuraciones con
    la misma regla de la guía (n0 = 1, n_r = min(2^r, 100), sobrevive la mitad), y su
    ganador sí es un resultado: se compara con la precisión real sobre las 100
    instancias. El índice k va de 0 a N − 1 en el orden del espacio completo, así que
    el desempate (menor índice) es el mismo.

    Interfaz igual a la de ``OraculoConteo`` para ``eliminacion_por_mitades``:
    ``N``, ``n_instancias``, ``ids``, ``reales``, ``consulta``, ``config``.
    """

    def __init__(self, base=None):
        base = base or OraculoConteo((0.0,))
        self.base = base
        self.indices = list(base.completas)          # índice k -> índice en el espacio de 32 768
        self.N = len(self.indices)
        self.ids = base.ids
        self.n_instancias = base.n_instancias
        self.rutas_cache = base.rutas_cache
        self.reales = {k: base.reales[i] for k, i in enumerate(self.indices)}

    def consulta(self, k, j):
        return self.reales[k][j], True

    def config(self, k):
        return self.base.config(self.indices[k])

    def precision_real(self, k):
        fila = self.reales[k]
        return sum(fila) / len(fila)
