import csv, collections, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
d = collections.OrderedDict()
for r in csv.DictReader(open("results_bonus.csv")): d.setdefault(r["variant"], {})[int(r["N"])] = float(r["GB_per_s"])
sizes = sorted({n for v in d.values() for n in v})
fig, ax = plt.subplots(figsize=(7, 4.5))
for k, v in d.items(): ax.plot(sorted(v), [v[n] for n in sorted(v)], marker="o", label=k)
ax.set_xscale("log", base=2); ax.set_xlabel("N"); ax.set_ylabel("GB/s"); ax.set_title("Bonus: OpenCL transpose, Radeon 860M")
ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig("plot-bonus.pdf")
wb = Workbook(); ws = wb.active; ws.append(["N"] + list(d))
for n in sizes: ws.append([n] + [d[k].get(n) for k in d])
ch = LineChart(); ch.title = "Bonus: OpenCL transpose"; ch.y_axis.title = "GB/s"; ch.x_axis.title = "N"
ch.add_data(Reference(ws, min_col=2, max_col=1 + len(d), min_row=1, max_row=1 + len(sizes)), titles_from_data=True)
ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=1 + len(sizes))); ws.add_chart(ch, "H2")
wb.save("plot-bonus.xlsx"); print("wrote plot-bonus.pdf/.xlsx")
