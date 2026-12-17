"""Statistical evaluation and high-resolution diagnostic figures."""
from __future__ import annotations
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")


def compute_metrics(y_true, scores, uncertainty=None):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Evaluation requires both background and signal labels.")
    fpr, tpr, _ = roc_curve(y_true, scores)
    out = {"roc_auc": float(roc_auc_score(y_true, scores)),
           "pr_auc": float(average_precision_score(y_true, scores)),
           "signal_efficiency_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
           "signal_efficiency_at_5pct_fpr": float(np.interp(0.05, fpr, tpr)),
           "n_events": int(len(y_true))}
    if uncertainty is not None:
        out["mean_epistemic_uncertainty"] = float(np.mean(uncertainty))
    return out


def make_publication_plots(y, scores, uncertainty, latent, history, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y)
    scores = np.asarray(scores)
    uncertainty = np.asarray(uncertainty)
    plt.figure(figsize=(7, 5), dpi=180)
    for label, name in [(0, "Background"), (1, "Signal-like")]:
        plt.hist(scores[y == label], bins=60, density=True,
                 histtype="step", linewidth=1.8, label=name)
    plt.xlabel("Mean reconstruction anomaly score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "anomaly_score.png")
    plt.close()
    fpr, tpr, _ = roc_curve(y, scores)
    plt.figure(figsize=(6, 5), dpi=180)
    plt.plot(fpr, tpr, label="β-VAE")
    plt.plot([0, 1], [0, 1], "--", label="Random")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.xlabel("False positive rate")
    plt.ylabel("Signal efficiency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "roc_curve.png")
    plt.close()
    plt.figure(figsize=(7, 5), dpi=180)
    plt.scatter(scores, uncertainty, c=y, s=8, alpha=.45)
    plt.xlabel("Mean anomaly score")
    plt.ylabel("MC-dropout score standard deviation")
    plt.colorbar(label="Toy label (0 background, 1 signal-like)")
    plt.tight_layout()
    plt.savefig(outdir / "uncertainty.png")
    plt.close()
    z = np.asarray(latent)
    embedding_name = "PCA"
    if z.shape[1] > 2:
        try:
            import umap
            z = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.1,
                          random_state=7).fit_transform(z)
            embedding_name = "UMAP"
        except ImportError:
            z = PCA(n_components=2, random_state=7).fit_transform(z)
    plt.figure(figsize=(7, 5), dpi=180)
    plt.scatter(z[:, 0], z[:, 1], c=y, s=8, alpha=.5)
    plt.xlabel(f"{embedding_name} component 1")
    plt.ylabel(f"{embedding_name} component 2")
    plt.colorbar(label="Toy label (0 background, 1 signal-like)")
    plt.tight_layout()
    plt.savefig(outdir / "latent_embedding.png")
    plt.close()
    with open(outdir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return [str(outdir / n) for n in ["anomaly_score.png",
                                      "roc_curve.png", "uncertainty.png", "latent_embedding.png"]]


def latent_means(model, x, batch_size=1024):
    import torch
    model.eval()
    dev = next(model.parameters()).device
    parts = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = torch.tensor(x[i:i + batch_size],
                              dtype=torch.float32, device=dev)
            mu, _ = model.encode(xb)
            parts.append(mu.cpu().numpy())
    return np.concatenate(parts)


def reconstruction_scores(model, x, batch_size=1024):
    """Calculate deterministic event-level reconstruction anomaly scores."""
    import torch

    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != 11:
        raise ValueError("Expected input with shape (N, 11).")

    if len(x) == 0:
        raise ValueError("Input cannot be empty.")

    if not np.isfinite(x).all():
        raise ValueError("Input contains non-finite values.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    model.eval()
    device = next(model.parameters()).device
    scores = []

    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(
                x[start:start + batch_size],
                dtype=torch.float32,
                device=device,
            )

            mu, _ = model.encode(xb)
            reconstruction = model.decode(mu)

            event_scores = torch.mean(
                (xb - reconstruction).pow(2),
                dim=1,
            )

            scores.append(event_scores.cpu().numpy())

    return np.concatenate(scores)


def evaluate_checkpoints(
    x_background_test,
    x_signal_test,
    checkpoint_dir="results",
    output_dir="results",
    device="cpu",
):
    """Evaluate saved baseline and PI-VAE checkpoints on identical test data."""
    import torch

    from src.vae import VAE, PhysicsInformedVAE

    x_background_test = np.asarray(
        x_background_test, dtype=np.float32
    )
    x_signal_test = np.asarray(
        x_signal_test, dtype=np.float32
    )

    for name, data in [
        ("Background", x_background_test),
        ("Signal", x_signal_test),
    ]:
        if data.ndim != 2 or data.shape[1] != 11:
            raise ValueError(f"{name} data must have shape (N, 11).")
        if len(data) == 0:
            raise ValueError(f"{name} test data cannot be empty.")
        if not np.isfinite(data).all():
            raise ValueError(f"{name} data contains non-finite values.")

    checkpoint_dir = Path(checkpoint_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with (checkpoint_dir / "scaler_metadata.json").open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    scaler_mean = np.asarray(metadata["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(metadata["scaler_scale"], dtype=np.float32)

    if scaler_mean.shape != (11,) or scaler_scale.shape != (11,):
        raise ValueError("Invalid scaler metadata.")

    if not np.isfinite(scaler_mean).all():
        raise ValueError("Scaler mean contains non-finite values.")

    if not np.isfinite(scaler_scale).all() or np.any(scaler_scale <= 0):
        raise ValueError("Scaler scales must be finite and positive.")

    x_test = np.concatenate(
        [x_background_test, x_signal_test],
        axis=0,
    )

    y_test = np.concatenate([
        np.zeros(len(x_background_test), dtype=np.int8),
        np.ones(len(x_signal_test), dtype=np.int8),
    ])

    device = torch.device(device)

    model_factories = {
        "baseline_vae": lambda: VAE(),
        "physics_informed_vae": lambda: PhysicsInformedVAE(
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
        ),
    }

    comparison = {}
    all_scores = {}

    for model_name, factory in model_factories.items():
        model = factory().to(device)

        checkpoint_path = checkpoint_dir / f"{model_name}.pt"

        state = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(state)

        scores = reconstruction_scores(model, x_test)
        metrics = compute_metrics(y_test, scores)

        metrics["background_events"] = int(len(x_background_test))
        metrics["signal_events"] = int(len(x_signal_test))
        metrics["signal_fraction"] = float(np.mean(y_test))

        comparison[model_name] = metrics
        all_scores[model_name] = scores

    with (output_path / "evaluation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=2)

    np.savez_compressed(
        output_path / "anomaly_scores.npz",
        labels=y_test,
        **all_scores,
    )

    return comparison
