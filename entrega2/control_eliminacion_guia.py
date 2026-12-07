"""Caso de control de la eliminación sucesiva con la regla de la guía (conteo de consultas).

Ejemplos, desde la raíz del repositorio:

    python entrega2/control_eliminacion_guia.py --temperaturas 0.0 --semilla 1
    python entrega2/control_eliminacion_guia.py --temperaturas 0.0,0.3,0.7 --semilla 1

Regla: n0 = 1, en la ronda r cada configuración activa se consulta sobre
min(2^r, 100) instancias y sobrevive la mitad. El control es el número de
consultas: 280 376 con 32 768 configuraciones (temperatura 0.0) y 841 428 con
98 304 (temperaturas 0.0, 0.3 y 0.7). El script termina con error si no coincide.

Respuestas: las reales de Qwen3-1.7B donde están en la caché; el resto de las
consultas valen un PUNTAJE FIJO (0) SOLO PARA CONTAR. Por eso la configuración que
queda al final NO es un resultado del modelo y no se compara con nada: el control
verifica el conteo de consultas y la traza por ronda, no la calidad del ganador.

Guarda en entrega2/evidencias/eliminacion_guia/:
  - control_guia_T<k>_s<semilla>.json: conteo, consultas reales y de conteo, ronda a ronda;
  - traza_rondas_guia_T<k>_s<semilla>.csv: una fila por ronda;
  - traza_reales_guia_T<k>_s<semilla>.csv: aciertos de cada configuración con
    respuestas reales en cada ronda en que estuvo activa.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.eliminacion_mitades import (N0, N_MAX, calendario, consultas_esperadas,  # noqa: E402
                                          eliminacion_por_mitades)
from bandidos.espacio import RANURAS  # noqa: E402
from bandidos.oraculo_conteo import AVISO, PUNTAJE_SOLO_PARA_CONTAR, OraculoConteo  # noqa: E402

CARPETA = AQUI / "evidencias" / "eliminacion_guia"
CONTROL_GUIA = {32768: 280376, 98304: 841428}


def tupla(c):
    return "(" + ", ".join(str(c[r]) for r in RANURAS) + f"; t={c['temperatura']})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temperaturas", default="0.0", help="lista separada por comas: 0.0 o 0.0,0.3,0.7")
    ap.add_argument("--semilla", type=int, default=1)
    a = ap.parse_args(argv)
    temps = tuple(float(t) for t in a.temperaturas.split(","))
    if not set(temps) <= {0.0, 0.3, 0.7} or len(set(temps)) != len(temps):
        ap.error("las temperaturas válidas son 0.0, 0.3 y 0.7, sin repetir")

    o = OraculoConteo(temps)
    esperado = consultas_esperadas(o.N)
    print(f"eliminación sucesiva (regla de la guía) · n0 = {N0}, n_max = {N_MAX}, sobrevive la mitad")
    print(f"espacio: {o.N} configuraciones ({len(temps)} temperatura(s): {', '.join(map(str, temps))}) · "
          f"{o.n_instancias} instancias de búsqueda · semilla {a.semilla}")
    print(f"respuestas reales en caché: {len(o.reales)} configuraciones ({len(o.completas)} con las "
          f"{o.n_instancias} instancias), de {', '.join(o.rutas_cache)}")
    print(f"*** {AVISO} ***\n")

    res = eliminacion_por_mitades(o, a.semilla, guardar_detalle=True)
    print(f"{'ronda':>5} {'activas':>7} {'n_r':>4} {'consultas':>9} {'acumuladas':>10} "
          f"{'reales':>7} {'conteo':>7} {'sobreviven':>10}")
    for f in res.rondas:
        print(f"{f['ronda']:>5} {f['activas']:>7} {f['instancias_por_config']:>4} {f['consultas_ronda']:>9} "
              f"{f['consultas_acumuladas']:>10} {f['consultas_reales']:>7} {f['consultas_solo_para_contar']:>7} "
              f"{f['sobreviven']:>10}")

    ok = res.consultas == esperado and (o.N not in CONTROL_GUIA or res.consultas == CONTROL_GUIA[o.N])
    print(f"\nCONTROL: consultas totales {res.consultas} · esperadas por la regla {esperado}"
          + (f" · valor de la guía {CONTROL_GUIA[o.N]}" if o.N in CONTROL_GUIA else "")
          + f" · {'COINCIDE' if ok else 'NO COINCIDE'}")
    print(f"rondas {len(res.rondas)} · consultas con respuesta real {res.consultas_reales} "
          f"({res.consultas_reales / res.consultas:.1%}) · con puntaje fijo solo para contar "
          f"{res.consultas_solo_para_contar} ({res.consultas_solo_para_contar / res.consultas:.1%})")
    cfg = o.config(res.elegido)
    print(f"configuración que queda: {tupla(cfg)} · NO es un resultado: compitió contra "
          f"configuraciones con puntaje fijo {PUNTAJE_SOLO_PARA_CONTAR}")
    print(f"tiempo del algoritmo {res.segundos:.3f} s")

    CARPETA.mkdir(parents=True, exist_ok=True)
    etiqueta = f"guia_T{len(temps)}_s{a.semilla}"
    rondas_csv = CARPETA / f"traza_rondas_{etiqueta}.csv"
    with open(rondas_csv, "w", newline="", encoding="utf-8") as fh:
        campos = [k for k in res.rondas[0] if k != "muestra"] + ["mejor_config_tupla", "muestra"]
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for f in res.rondas:
            fila = {k: v for k, v in f.items()}
            fila["mejor_config_tupla"] = tupla(o.config(f["mejor_config"]))
            fila["muestra"] = " ".join(f["muestra"])
            w.writerow(fila)
    reales_csv = CARPETA / f"traza_reales_{etiqueta}.csv"
    with open(reales_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ronda", "indice", "configuracion", "aciertos", "instancias", "consultas_reales"])
        for r, i, ac, n in res.detalle:
            muestra = res.rondas[r]["muestra"]
            reales = sum(1 for iid in muestra if o.reales[i][o.ids.index(iid)] is not None)
            w.writerow([r, i, tupla(o.config(i)), ac, n, reales])
    salida = {
        "aviso": AVISO,
        "regla": {"n0": N0, "n_max": N_MAX, "factor": 2, "sobrevive": "floor(|A|/2)",
                  "desempate": "menor índice", "muestra": "una por ronda, sin reemplazo, con la semilla"},
        "temperaturas": list(temps), "N": o.N, "semilla": a.semilla,
        "control": {"consultas": res.consultas, "esperadas_regla": esperado,
                    "valor_guia": CONTROL_GUIA.get(o.N), "coincide": ok,
                    "calendario": [list(x) for x in calendario(o.N)]},
        "consultas_reales": res.consultas_reales,
        "consultas_solo_para_contar": res.consultas_solo_para_contar,
        "fuente_reales": o.rutas_cache, "configs_con_respuesta_real": len(o.reales),
        "configuracion_que_queda": {"indice": res.elegido, "config": cfg,
                                    "es_resultado": False,
                                    "motivo": "compitió contra configuraciones con puntaje fijo solo para contar"},
        "rondas": [{k: v for k, v in f.items() if k != "muestra"} for f in res.rondas],
        "segundos": round(res.segundos, 4),
    }
    ruta = CARPETA / f"control_{etiqueta}.json"
    json.dump(salida, open(ruta, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in (ruta, rondas_csv, reales_csv):
        print(f"guardado {p.relative_to(AQUI.parent)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
