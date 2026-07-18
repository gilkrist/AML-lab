"""""
Linear Regression Web Application
Uses Flask + HTML + NumPy (manual formulas, no sklearn)
Features: Submit, Visualize, Reset
"""

import io
import base64

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request

app = Flask(__name__)


def parse_numbers(text):
    """Convert '1,2,3 4' into a NumPy array [1.0, 2.0, 3.0, 4.0]"""
    if not text:
        return np.array([])
    cleaned = text.replace(",", " ").split()
    return np.array([float(v) for v in cleaned], dtype=float)


def linear_regression(x, y):
    """Manual linear regression using least-squares formula."""
    n = len(x)
    x_mean = np.sum(x) / n
    y_mean = np.sum(y) / n

    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    y_pred = slope * x + intercept
    return slope, intercept, y_pred


def compute_metrics(y, y_pred):
    """Calculate MSE, RMSE, MAE and R2 manually."""
    error = y - y_pred
    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def make_plot(x, y, slope, intercept):
    """Draw scatter + regression line and return as base64 image."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=110)

    ax.scatter(x, y, color="#e11d48", s=90, zorder=3,
               edgecolor="white", linewidth=1.8, label="Actual data")

    x_line = np.linspace(x.min() - 0.5, x.max() + 0.5, 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color="#0f172a", linewidth=2.4,
            label=f"Regression: y = {slope:.4f}x + {intercept:.4f}")

    ax.set_xlabel("Feature 1  (X)", fontsize=11)
    ax.set_ylabel("Feature 2  (Y)", fontsize=11)
    ax.set_title("Line of Trend - Linear Regression", fontsize=13, pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html",
                           x_text="", y_text="",
                           action=None, result=None, error=None)


@app.route("/submit", methods=["POST"])
def submit():
    x_text = request.form.get("x_values", "").strip()
    y_text = request.form.get("y_values", "").strip()
    try:
        x = parse_numbers(x_text)
        y = parse_numbers(y_text)
        if len(x) < 2 or len(y) < 2:
            raise ValueError("Please enter at least 2 numbers in each feature.")
        if len(x) != len(y):
            raise ValueError("Feature 1 and Feature 2 must have the same length.")

        slope, intercept, y_pred = linear_regression(x, y)
        result = {
            "slope": float(slope),
            "intercept": float(intercept),
            "equation": f"y = {slope:.4f} * x + {intercept:.4f}",
            "table": list(zip(x.tolist(), y.tolist(), [round(v, 4) for v in y_pred.tolist()])),
        }
        return render_template("index.html",
                               x_text=x_text, y_text=y_text,
                               action="submit", result=result, error=None)
    except Exception as exc:
        return render_template("index.html",
                               x_text=x_text, y_text=y_text,
                               action=None, result=None, error=str(exc))


@app.route("/visualize", methods=["POST"])
def visualize():
    x_text = request.form.get("x_values", "").strip()
    y_text = request.form.get("y_values", "").strip()
    try:
        x = parse_numbers(x_text)
        y = parse_numbers(y_text)
        if len(x) < 2 or len(y) < 2:
            raise ValueError("Please enter at least 2 numbers in each feature.")
        if len(x) != len(y):
            raise ValueError("Feature 1 and Feature 2 must have the same length.")

        slope, intercept, y_pred = linear_regression(x, y)
        metrics = compute_metrics(y, y_pred)
        plot_img = make_plot(x, y, slope, intercept)

        result = {
            "slope": float(slope),
            "intercept": float(intercept),
            "equation": f"y = {slope:.4f} * x + {intercept:.4f}",
            "metrics": metrics,
            "plot": plot_img,
        }
        return render_template("index.html",
                               x_text=x_text, y_text=y_text,
                               action="visualize", result=result, error=None)
    except Exception as exc:
        return render_template("index.html",
                               x_text=x_text, y_text=y_text,
                               action=None, result=None, error=str(exc))


@app.route("/reset", methods=["POST", "GET"])
def reset():
    return render_template("index.html",
                           x_text="", y_text="",
                           action=None, result=None, error=None)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)