import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import CLASSES


def plot_curves(run, output):
    with (run / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("El CSV no tiene épocas ejecutadas")
    epochs = [int(row["epoch"]) for row in rows]
    for name, label, columns in (
        ("perdida", "Pérdida", {"train_loss": "Entrenamiento", "val_loss": "Validación"}),
        ("dice", "Dice de validación", {f"val_{c}_dice": c for c in CLASSES}),
        ("precision_recall", "Precisión y recall de validación",
         {f"val_{c}_{m}": f"{c} · {m}" for c in CLASSES for m in ("precision", "recall")}),
    ):
        figure, axes = plt.subplots(figsize=(8, 4), layout="constrained")
        for column, title in columns.items():
            scores = [float(row[column]) if row[column] else float("nan") for row in rows]
            axes.plot(epochs, scores, label=title)
        axes.set(xlabel="Época", ylabel=label)
        axes.legend()
        figure.savefig(output / f"{name}.png", dpi=150)
        plt.close(figure)


def compare(paths, output):
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    by_mode = {report["mode"]: report for report in reports}
    if set(by_mode) != {"both", "diffuse", "raking"} or len(set(by_mode)) != len(reports):
        raise ValueError("Se requiere un informe de test por modalidad")
    if any(report["splits"] != reports[0]["splits"] for report in reports):
        raise ValueError("Las ablaciones deben compartir la partición")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for index, (mode, report) in enumerate(by_mode.items()):
        values = report["pixel"]["dice"]
        positions = [i + 0.23 * (index - 1) for i in range(len(CLASSES))]
        ax.bar(positions, [float("nan") if value is None else value for value in values],
               width=0.22, label=mode)
    ax.set(xticks=range(len(CLASSES)), xticklabels=CLASSES, ylabel="Dice de test", ylim=(0, 1))
    ax.legend()
    fig.savefig(output / "iluminaciones.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Graficar métricas de ejecuciones reales")
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison", nargs=3, type=Path, metavar="INFORME_TEST")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plot_curves(args.run, args.output)
    if args.comparison:
        compare(args.comparison, args.output)


if __name__ == "__main__":
    main()

