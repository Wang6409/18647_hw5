#!/usr/bin/env python3
"""Reads ../part1/results_part1.csv and ../part2/results_part2.csv,
writes plot-part1.pdf/.xlsx and plot-part2.pdf/.xlsx into this folder.
Deps: matplotlib, openpyxl  (pip install matplotlib openpyxl)"""
import csv, os, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.axis import ChartLines

here = os.path.dirname(os.path.abspath(__file__))

def load(path):
    d = collections.OrderedDict()
    for r in csv.DictReader(open(path)):
        d.setdefault(r["variant"], {})[int(r["N"])] = float(r["GB_per_s"])
    return d

def plot(data, title, out):
    sizes = sorted({n for v in data.values() for n in v})
    # PDF
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, v in data.items():
        ax.plot(sorted(v), [v[n] for n in sorted(v)], marker="o", label=name)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("Matrix dimension N (N x N)"); ax.set_ylabel("Performance [GB/s]")
    ax.set_title(title); ax.grid(True, which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(here, out + ".pdf")); plt.close(fig)
    # XLSX with native Excel chart
    wb = Workbook(); ws = wb.active; ws.title = "data"
    ws.append(["N"] + list(data.keys()))
    for n in sizes:
        ws.append([n] + [data[k].get(n) for k in data])
    ch = LineChart(); ch.title = title; ch.y_axis.title = "GB/s"; ch.x_axis.title = "N"
    ch.y_axis.scaling.logBase = 10
    ch.add_data(Reference(ws, min_col=2, max_col=1 + len(data), min_row=1, max_row=1 + len(sizes)),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=1 + len(sizes)))
    for s in ch.series: s.marker.symbol = "circle"
    ch.height, ch.width = 10, 18
    ws.add_chart(ch, "H2"); wb.save(os.path.join(here, out + ".xlsx"))

plot(load(os.path.join(here, "../part1/results_part1.csv")),
     "Part 1: dense transpose (double)", "plot-part1")
plot(load(os.path.join(here, "../part2/results_part2.csv")),
     "Part 2: sparse CSR transpose (1% density)", "plot-part2")
plot(load(os.path.join(here, "../part3/results_part3.csv")),
     "Part 3: auto-tuned dense transpose", "plot-part3")
# add the block-size search table to the Part 3 workbook
from openpyxl import load_workbook
wb = load_workbook(os.path.join(here, "plot-part3.xlsx")); ws = wb.create_sheet("tuning_log")
for r in csv.reader(open(os.path.join(here, "../part3/tuning_log.csv"))): 
    ws.append([float(x) if x.replace('.','',1).isdigit() else x for x in r])
wb.save(os.path.join(here, "plot-part3.xlsx"))
print("wrote plot-part1/2/3 (.pdf/.xlsx)")
