"""Inject results/p40 data into the page template -> docs/p40_momentum_integral_transpiration.html."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
t = open(os.path.join(here, "p40_page_template.html")).read()
data = open(os.path.join(root, "results", "p40", "p40_data.json")).read()
summ = json.load(open(os.path.join(root, "results", "p40", "summary.json")))
t = t.replace("/*DATA*/", data).replace("/*SUMMARY*/", json.dumps({"solver_convergence": summ["solver_convergence"]}))
os.makedirs(os.path.join(root, "docs"), exist_ok=True)
open(os.path.join(root, "docs", "p40_momentum_integral_transpiration.html"), "w").write(t)
print("ok", len(t))
