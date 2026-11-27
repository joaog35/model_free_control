"""Gera a figura do TCC a partir dos resumos de campo dos testes principais de 2 s."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
# Valores conferidos em plantas.py e report_linear_brauer.md.
NU_LINEAR = 400.0
K1, K2, K3 = 3.8, 2.17, 396.2
NOMINAL_FIELD = 2.0


def read_ranges(material):
    with (ROOT / material / "faixas_campo.csv").open(newline="", encoding="utf-8") as file:
        return {
            row["method"]: (float(row["min_abs_B_T"]), float(row["max_abs_B_T"]))
            for row in csv.DictReader(file)
        }


def brauer(field):
    return K1 * np.exp(K2 * np.square(field)) + K3


def main():
    linear_ranges = read_ranges("linear")
    brauer_ranges = read_ranges("brauer")
    peak = max(linear_ranges["Todos"][1], brauer_ranges["Todos"][1])
    field = np.linspace(0, np.ceil(peak * 2) / 2, 800)
    if brauer(0.0) != NU_LINEAR or NU_LINEAR != 400.0:
        raise ValueError("As duas leis devem coincidir em 400 m/H na origem.")

    with plt.rc_context({"font.size": 11, "pdf.fonttype": 42, "text.usetex": False}):
        fig, curves = plt.subplots(figsize=(6.6, 3.6), layout="constrained",
                                   facecolor="white")
        curves.set_facecolor("white")
        curves.spines[["top", "right"]].set_visible(False)
        curves.set_axisbelow(True)
        curves.axvline(NOMINAL_FIELD, color="0.55", linestyle=":", linewidth=1, zorder=1)

        curves.plot(field, np.full_like(field, NU_LINEAR), "--", color="#22547A",
                    linewidth=1.8, label="Modelo linear")
        curves.plot(field, brauer(field), color="#A13D20", linewidth=2,
                    label="Modelo clássico de Brauer")
        curves.set_yscale("log")
        curves.set_ylabel(r"Relutividade $\nu$ [m/H]")
        curves.grid(axis="y", color="0.88", linewidth=0.7)
        curves.legend(loc="upper left", frameon=False)
        curves.annotate(
            "Faixa nominal adotada\nno experimento",
            xy=(NOMINAL_FIELD, 0.52), xycoords=curves.get_xaxis_transform(),
            xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
            fontsize=9, color="0.32",
        )

        curves.set_xlabel(r"Magnitude da indução magnética $|B_y|$ [T]")
        curves.set_xlim(0, field[-1])
        ticks = np.arange(0, field[-1] + 0.25, 0.5)
        curves.set_xticks(ticks, [f"{tick:g}".replace(".", ",") for tick in ticks])

        output = ROOT / "figuras"
        output.mkdir(exist_ok=True)
        fig.savefig(output / "curvas_constitutivas.pdf")
        fig.savefig(output / "curvas_constitutivas.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
