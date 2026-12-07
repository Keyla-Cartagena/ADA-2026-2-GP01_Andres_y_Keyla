"""Tiempo del recocido simulado y de la búsqueda local contra T(n), sobre la caché real.

Uso, desde la raíz del repositorio:

    python entrega2/metaheuristica/medir_tiempos_recocido.py

Dos series, cada punto con las 150 corridas (una desde cada configuración real,
semilla 0) y la mediana de 5 repeticiones del tiempo total:
  - serie P: recocido con n = 100 instancias y P = 25, 50, 100, 200, 400 y 800 pasos;
  - serie n: recocido (P = 200) y búsqueda local con las primeras
    n = 20, 40, 60, 80 y 100 instancias de búsqueda.

Modelos (deducción en el informe, sección 4.3), con los términos contados en cada
corrida y coeficientes ajustados por mínimos cuadrados relativos:
  - recocido:        T = a·P + b·E·n   (P pasos hechos en total, E configuraciones evaluadas)
  - búsqueda local:  T = a·L + b·E·n   (L opciones revisadas)

Guarda entrega2/evidencias/metaheuristica/tiempos_recocido.csv y tiempos_recocido.png (arriba,
medido contra predicho; abajo, la razón medido / predicho). Con --solo-grafica vuelve a
dibujar la gráfica desde el CSV guardado, sin medir de nuevo.
"""

import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medir_tiempos import minimos_cuadrados  # noqa: E402
from metaheuristica.comun_salida import EVIDENCIAS  # noqa: E402
from metaheuristica.espacio_real import RANURAS, OraculoReal  # noqa: E402
from metaheuristica.recocido import local_restringida, recocido  # noqa: E402

REPETICIONES = 5


def una_tanda(o, metodo, pasos):
    """Las 150 corridas; devuelve (segundos, términos contados)."""
    pasos_hechos = L = consultas = 0
    t0 = time.perf_counter()
    for inicio in sorted(o.reales):
        if metodo == "recocido":
            r = recocido(o, inicio, 0, pasos=pasos)
            pasos_hechos += r["pasos"]
        else:
            r = local_restringida(o, inicio)
            L += 8 * sum(1 for x in r["traza"] if x["ranura"] in RANURAS)
        consultas += r["consultas"]
    return time.perf_counter() - t0, {"pasos_totales": pasos_hechos, "L": L, "consultas": consultas}


def medir(o, metodo, pasos):
    tandas = [una_tanda(o, metodo, pasos) for _ in range(REPETICIONES)]
    assert all(t[1] == tandas[0][1] for t in tandas)   # mismo recorrido en cada repetición
    return statistics.median(t[0] for t in tandas), tandas[0][1]


def main():
    o = OraculoReal()
    completas = list(o.busqueda)
    datos = []
    for P in (25, 50, 100, 200, 400, 800):
        t, c = medir(o, "recocido", P)
        datos.append({"serie": "P", "metodo": "recocido", "P": P, "n": 100, **c, "segundos": t})
    for n in (20, 40, 60, 80, 100):
        o.busqueda = completas[:n]
        for metodo in ("recocido", "local"):
            t, c = medir(o, metodo, 200)
            datos.append({"serie": "n", "metodo": metodo, "P": 200 if metodo == "recocido" else "",
                          "n": n, **c, "segundos": t})
    o.busqueda = completas
    for d in datos:
        print(f"serie {d['serie']}  {d['metodo']:>8}  P = {str(d['P']):>3}  n = {d['n']:>3}  "
              f"consultas = {d['consultas']:>7}  {d['segundos'] * 1000:8.1f} ms")

    coef = {}
    for metodo, primero in (("recocido", "pasos_totales"), ("local", "L")):
        sub = [d for d in datos if d["metodo"] == metodo]
        a, b = minimos_cuadrados([[d[primero], d["consultas"]] for d in sub], [d["segundos"] for d in sub])
        coef[metodo] = (a, b)
        for d in sub:
            d["predicho"] = a * d[primero] + b * d["consultas"]
            d["razon"] = d["segundos"] / d["predicho"]
        print(f"{metodo}: T = a·{'P' if metodo == 'recocido' else 'L'} + b·E·n con a = {a:.2e} s, b = {b:.2e} s por consulta; "
              f"medido/predicho entre {min(d['razon'] for d in sub):.2f} y {max(d['razon'] for d in sub):.2f}")

    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    ruta = EVIDENCIAS / "tiempos_recocido.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(datos[0]))
        w.writeheader()
        for d in datos:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in d.items()})
    print(f"tabla guardada en entrega2/evidencias/metaheuristica/{ruta.name}")
    graficar(datos, coef)


def graficar(datos, coef):
    """Arriba, tiempo medido (puntos) y predicho por el modelo (líneas); abajo, la razón medido / predicho."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    fig, ((izq, der), (izqr, derr)) = plt.subplots(2, 2, figsize=(10, 6.2), dpi=150, sharex="col",
                                                   gridspec_kw={"height_ratios": [3, 1.3]})
    sub = [d for d in datos if d["serie"] == "P"]
    a, b = coef["recocido"]
    izq.plot([d["P"] for d in sub], [d["segundos"] * 1000 for d in sub], "o", color="#d1495b",
             label="Recocido, medido")
    izq.plot([d["P"] for d in sub], [d["predicho"] * 1000 for d in sub], "-", color="#d1495b", alpha=0.6,
             label=f"a·P + b·E·n (a = {a:.1e} s, b = {b:.1e} s)")
    izqr.plot([d["P"] for d in sub], [d["razon"] for d in sub], "o-", color="#d1495b", ms=4, lw=1)
    izq.set_xscale("log")
    izqr.set_xticks([d["P"] for d in sub])
    izqr.set_xticklabels([str(d["P"]) for d in sub])
    izqr.minorticks_off()
    izqr.set_xlabel("P (pasos del recocido; n = 100)")
    izq.set_ylabel("Tiempo de las 150 corridas (ms)")
    izq.legend(fontsize=7)
    for metodo, color, nombre in (("recocido", "#d1495b", "Recocido (P = 200)"),
                                  ("local", "#1f6fb4", "Búsqueda local")):
        sub = [d for d in datos if d["serie"] == "n" and d["metodo"] == metodo]
        der.plot([d["n"] for d in sub], [d["segundos"] * 1000 for d in sub], "o", color=color,
                 label=f"{nombre}, medido")
        der.plot([d["n"] for d in sub], [d["predicho"] * 1000 for d in sub], "-", color=color, alpha=0.6,
                 label=f"{nombre}, modelo")
        derr.plot([d["n"] for d in sub], [d["razon"] for d in sub], "o-", color=color, ms=4, lw=1)
    derr.set_xlabel("n (instancias de búsqueda)")
    der.set_ylabel("Tiempo de las 150 corridas (ms)")
    der.legend(fontsize=7)
    for ax in (izq, der):
        ax.grid(alpha=0.3, which="both")
    for ax in (izqr, derr):
        ax.axhline(1.0, color="0.4", lw=0.8, ls="--")
        ax.set_ylim(0.8, 1.2)
        ax.set_ylabel("medido / predicho", fontsize=8)
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Tiempo medido contra T(n) y razón medido / predicho · caché real de Qwen3-1.7B, "
                 "150 inicios, semilla 0 · mediana de 5", fontsize=9)
    fig.tight_layout()
    ruta = EVIDENCIAS / "tiempos_recocido.png"
    fig.savefig(ruta)
    print(f"gráfica guardada en entrega2/evidencias/metaheuristica/{ruta.name}")


def redibujar():
    """Vuelve a dibujar la gráfica desde el CSV guardado, sin medir de nuevo."""
    datos = []
    for f in csv.DictReader(open(EVIDENCIAS / "tiempos_recocido.csv", encoding="utf-8")):
        d = dict(f)
        for k in ("P", "n", "pasos_totales", "L", "consultas"):
            d[k] = int(d[k]) if d[k] else ""
        for k in ("segundos", "predicho", "razon"):
            d[k] = float(d[k])
        datos.append(d)
    coef = {}
    for metodo, primero in (("recocido", "pasos_totales"), ("local", "L")):
        sub = [d for d in datos if d["metodo"] == metodo]
        coef[metodo] = tuple(minimos_cuadrados([[d[primero], d["consultas"]] for d in sub],
                                               [d["segundos"] for d in sub]))
    graficar(datos, coef)


if __name__ == "__main__":
    if "--solo-grafica" in sys.argv:
        redibujar()
    else:
        main()
