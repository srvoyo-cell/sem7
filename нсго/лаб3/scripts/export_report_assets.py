"""Run the existing notebook and export measured results and its figures."""

import importlib.util
import json
from pathlib import Path

import marimo as mo
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.nn import functional as F

LAB_DIR: Path = Path(__file__).resolve().parents[1]
REPORT_DIR: Path = LAB_DIR / "report"
FIGURE_NAMES: dict[str, str] = {
    "Кривые потерь и точности CNN на USPS": "training.png",
    "Ядра первого свёрточного слоя": "filters.png",
    "Карты признаков свёрточных слоёв": "feature-maps.png",
}


def save_figure(figure: Figure, description: str) -> mo.Html:
    """Save an original notebook figure without changing the experiment."""
    destination: Path = REPORT_DIR / "assets" / FIGURE_NAMES[description]
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return mo.Html(f"<p>{description}</p>")


def main() -> None:
    """Execute all notebook cells and persist the report's evidence."""
    spec = importlib.util.spec_from_file_location("lab_3", LAB_DIR / "lab_3.py")
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)
    _, definitions = notebook.app.run(
        defs={"render_figure": save_figure, "FigureCanvasAgg": FigureCanvasAgg}
    )

    generator: torch.Generator = torch.Generator().manual_seed(definitions["seed"])
    inputs: torch.Tensor = torch.randn(
        2, 1, 8, 8, generator=generator, dtype=torch.float64
    )
    weights: torch.Tensor = torch.randn(
        4, 1, 3, 3, generator=generator, dtype=torch.float64
    )
    bias: torch.Tensor = torch.randn(4, generator=generator, dtype=torch.float64)
    manual: torch.Tensor = definitions["manual_correlation"](
        inputs, weights, bias, 1, 1
    )
    reference: torch.Tensor = F.conv2d(inputs, weights, bias, padding=1)
    model = definitions["trained_model"]
    model.eval()
    with torch.no_grad():
        predictions: torch.Tensor = model(definitions["usps_test_images"]).argmax(1)
    correct: int = int(predictions.eq(definitions["usps_test_labels"]).sum().item())

    result = {
        "torch_version": torch.__version__,
        "marimo_version": mo.__version__,
        "seed": definitions["seed"],
        "epochs": definitions["epochs"],
        "learning_rate": definitions["learning_rate"],
        "architecture": definitions["architecture_rows"],
        "architecture_matches": definitions["architecture_matches"],
        "parameter_count": definitions["parameter_count"],
        "correlation_error": float((manual - reference).abs().max().item()),
        "correlation_matches": torch.allclose(manual, reference, atol=1e-5),
        "history_columns": [
            "train_loss",
            "train_accuracy",
            "test_loss",
            "test_accuracy",
        ],
        "history": definitions["history"],
        "training_count": len(definitions["usps_train_labels"]),
        "testing_count": len(definitions["usps_test_labels"]),
        "test_correct": correct,
        "example_truth": int(definitions["usps_test_labels"][0].item()),
        "example_prediction": int(predictions[0].item()),
    }
    (REPORT_DIR / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
