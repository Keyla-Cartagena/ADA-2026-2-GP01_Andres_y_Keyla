"""Tiempo de la eliminación sucesiva con la regla de la guía contra T(N).

Uso, desde la raíz del repositorio:

    python entrega2/medir_tiempos_eliminacion_guia.py

Tamaños: los N primeros índices del espacio con las tres temperaturas,
N = 3 072, 6 144, 12 288, 24 576, 49 152 y 98 304 (el espacio completo de la
variante), más el espacio completo con temperatura 0.0 (N = 32 768). Cada punto
es la mediana de al menos 5 corridas (semillas 0, 1, 2, ...), repitiendo hasta
acumular 1 s para que la resolución del reloj no domine; el tiempo no incluye
construir el oráculo.

Modelo de costo (deducción en el módulo bandidos/eliminacion_mitades.py y en el
README): T(N) = Θ(Q(N) + N), con Q(N) las consultas que pide la regla. Con
n_max = 100 fijo, Q(N) ≈ 8.56·N, así que T(N) = Θ(N). Como Q(N) y N son casi
proporcionales, un ajuste con dos coeficientes queda mal condicionado; se ajusta
T(N) = c·Q(N) por mínimos cuadrados relativos y se reporta medido / predicho.

Las respuestas son las reales de la caché donde existen y, en el resto, el
puntaje fijo solo para contar; aquí solo se mide el tiempo del algoritmo.

Guarda entrega2/evidencias/eliminacion_guia/tiempos_guia.csv y tiempos_guia.png (arriba, medido
contra predicho; abajo, la razón medido / predicho). Con --solo-grafica vuelve a dibujar la
gráfica desde el CSV guardado, sin medir de nuevo.
"""

import csv
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.eliminacion_mitades import consultas_esperadas, eliminacion_por_mitades  # noqa: E402
from bandidos.oraculo_conteo import OraculoConteo  # noqa: E402
from medir_tiempos import minimos_cuadrados  # noqa: E402

CARPETA = AQUI / "evidencias" / "eliminacion_guia"


def main():
    tres = OraculoConteo((0.0, 0.3, 0.7))
    una = OraculoConteo((0.0,))
    puntos = [("temperatura_prefijo", tres, n) for n in (3072, 6144, 12288, 24576, 49152, 98304)]
    puntos.append(("temperatura_0.0_completo", una, una.N))
    datos = []
    for serie, o, N in puntos:
        corridas, s = [], 0
        while len(corridas) < 5 or sum(r.segundos for r in corridas) < 1.0:
            corridas.append(eliminacion_por_mitades(o, s, N=N))
            s += 1
        Q = corridas[0].consultas
        assert all(r.consultas == Q == consultas_esperadas(N) for r in corridas)
        t = statistics.median(r.segundos for r in corridas)
        datos.append({"serie": serie, "N": N, "consultas": Q, "rondas": len(corridas[0].rondas),
                      "corridas": len(corridas), "segundos": t})
        print(f"{serie:>25}  N = {N:>6}  Q(N) = {Q:>7}  rondas {len(corridas[0].rondas):>2}  {t * 1000:8.1f} ms")
    (c,) = minimos_cuadrados([[d["consultas"]] for d in datos], [d["segundos"] for d in datos])
    for d in datos:
        d["predicho"] = c * d["consultas"]
        d["razon"] = d["segundos"] / d["predicho"]
    print(f"T(N) = c·Q(N) con c = {c:.2e} s por consulta; "
          f"medido/predicho entre {min(d['razon'] for d in datos):.2f} y {max(d['razon'] for d in datos):.2f}")
    CARPETA.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA / "tiempos_guia.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(datos[0]))
        w.writeheader()
        for d in datos:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in d.items()})
    print(f"tabla guardada en {ruta.relative_to(AQUI.parent)}")
    graficar(datos, c, CARPETA / "tiempos_guia.png")


def graficar(datos, c, ruta):
    """Arriba, tiempo medido (puntos) y predicho por T(N) = c·Q(N) (línea); abajo, la razón medido / predicho."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 5.6), dpi=150, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    pre = [d for d in datos if d["serie"] == "temperatura_prefijo"]
    otro = [d for d in datos if d["serie"] != "temperatura_prefijo"]
    ax.plot([d["N"] for d in pre], [d["segundos"] * 1000 for d in pre], "o", color="#2a9d5c",
            label="medido (prefijos del espacio con 3 temperaturas)")
    ax.plot([d["N"] for d in pre], [d["predicho"] * 1000 for d in pre], "-", color="#2a9d5c", alpha=0.6,
            label=f"T(N) = c·Q(N)  (c = {c:.1e} s por consulta)")
    ax.plot([d["N"] for d in otro], [d["segundos"] * 1000 for d in otro], "s", color="#1f6fb4",
            label="medido (espacio completo, temperatura 0.0)")
    axr.plot([d["N"] for d in pre], [d["razon"] for d in pre], "o-", color="#2a9d5c", ms=4, lw=1)
    axr.plot([d["N"] for d in otro], [d["razon"] for d in otro], "s", color="#1f6fb4", ms=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("Tiempo (ms, escala log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    axr.axhline(1.0, color="0.4", lw=0.8, ls="--")
    axr.set_ylim(0.8, 1.2)
    axr.set_ylabel("medido / predicho", fontsize=8)
    axr.set_xlabel("N (configuraciones)")
    axr.grid(alpha=0.3, which="both")
    ax.set_title("Eliminación sucesiva (regla de la guía): tiempo medido contra T(N) y razón\n"
                 "mediana de al menos 5 corridas · puntaje fijo solo para contar donde no hay respuesta real",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta)
    print(f"gráfica guardada en {ruta.relative_to(AQUI.parent)}")


def redibujar():
    """Vuelve a dibujar la gráfica desde el CSV guardado, sin medir de nuevo."""
    datos = []
    for f in csv.DictReader(open(CARPETA / "tiempos_guia.csv", encoding="utf-8")):
        d = dict(f)
        for k in ("N", "consultas", "rondas", "corridas"):
            d[k] = int(d[k])
        for k in ("segundos", "predicho", "razon"):
            d[k] = float(d[k])
        datos.append(d)
    c = sum(d["predicho"] for d in datos) / sum(d["consultas"] for d in datos)
    graficar(datos, c, CARPETA / "tiempos_guia.png")


if __name__ == "__main__":
    if "--solo-grafica" in sys.argv:
        redibujar()
    else:
        main()
