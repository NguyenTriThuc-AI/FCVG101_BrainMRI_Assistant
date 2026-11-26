
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

with open("outputs/evaluation.json", "r") as f:
    results = json.load(f)

cm = np.array(results["confusion_matrix"])
classes = results["classes"]

fig, ax = plt.subplots(figsize=(8, 7))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

ax.set_title("Experiment A - Test Confusion Matrix")

Path("outputs").mkdir(exist_ok=True)

plt.tight_layout()
plt.savefig(
    "outputs/confusion_matrix_expA.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Experiment A confusion matrix saved.")
