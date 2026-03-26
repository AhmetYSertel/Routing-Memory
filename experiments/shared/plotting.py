"""Shared plotting utilities for RM experiments."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "rm": "#2196F3",
    "dense": "#FF5722",
    "rm_light": "#90CAF9",
    "dense_light": "#FFAB91",
    "accent1": "#4CAF50",
    "accent2": "#FFC107",
    "accent3": "#9C27B0",
    "accent4": "#00BCD4",
    "grey": "#9E9E9E",
}

COLOR_CYCLE = ["#2196F3", "#FF5722", "#4CAF50", "#FFC107", "#9C27B0", "#00BCD4", "#E91E63", "#795548"]


def setup_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save_figure(fig, path, name):
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, name)
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    return filepath
