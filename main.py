"""Command-line entry point: python main.py --mode full --epochs 30."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from src.data_loader import load_root_events, simulate_events, FEATURE_NAMES
from src.model import PhysicsInformedBetaVAE, IsolationForestBaseline
from src.trainer import set_seed, train_vae
from src.evaluate import compute_metrics, make_publication_plots, latent_means


def parse_args():
    p = argparse.ArgumentParser(
        description="Physics-informed beta-VAE for collider-event anomaly detection")
    p.add_argument("--mode", choices=["full"], default="full")
    p.add_argument("--input-root", default=None,
                   help="Optional NanoAOD-like ROOT URI (HTTP or root://)")
    p.add_argument("--tree", default="Events")
    p.add_argument("--max-events", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output", default="results")
    p.add_argument("--mc-passes", type=int, default=40)
    p.add_argument("--latent-dim", type=int, default=4)
    p.add_argument("--physics-weight", type=float, default=0.1)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.input_root:
        x, labels = load_root_events(
            args.input_root, args.tree, args.max_events)
        # Real collision data have no truth anomaly labels in this generic workflow.
        # Evaluate unsupervised score distributions only; do not invent signal
        # labels.
        is_real = True
    else:
        x, labels = simulate_events(n_background=max(2000, args.max_events * 5 // 6),
                                    n_signal=max(200, args.max_events // 6), seed=args.seed)
        x = x[:args.max_events]
        labels = labels[:args.max_events]
        is_real = False
    scaler = StandardScaler()
    scaler = StandardScaler()

    if is_real:
        x_dev, x_eval = train_test_split(
            x,
            test_size=0.2,
            random_state=args.seed
        )

        x_train, x_val = train_test_split(
            x_dev,
            test_size=0.2,
            random_state=args.seed
        )

        y_eval = None

    else:
        x_dev, x_eval, y_dev, y_eval = train_test_split(
            x,
            labels,
            test_size=0.2,
            random_state=args.seed,
            stratify=labels
        )

        # Train only on background events.
        bg = x_dev[y_dev == 0]

        x_train, x_val = train_test_split(
            bg,
            test_size=0.2,
            random_state=args.seed
        )

    scaler.fit(x_train)

    x_train = scaler.transform(x_train)
    x_val = scaler.transform(x_val)
    x_eval = scaler.transform(x_eval)
    if is_real:
        x_train, x_val = train_test_split(
            x, test_size=.2, random_state=args.seed)
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)
        x_eval = scaler.transform(x)
        y_eval = None
    else:
        bg = x[labels == 0]

        x_train, x_val = train_test_split(
            bg, test_size=.2, random_state=args.seed)
        scaler.fit(x_train)
        x_train = scaler.transform(x_train)
        x_val = scaler.transform(x_val)
        x_eval = scaler.transform(x)
        y_eval = labels
    model = PhysicsInformedBetaVAE(
        input_dim=x.shape[1], latent_dim=args.latent_dim)
    history = train_vae(model, x_train, x_val,
                        epochs=args.epochs, physics_weight=args.physics_weight)
    torch.save({"state_dict": model.state_dict(),
                "input_dim": x.shape[1],
                "latent_dim": args.latent_dim,
                "feature_names": FEATURE_NAMES,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist()},
               out / "beta_vae.pt")
    scores, uncertainty = model.mc_dropout_scores(
        x_eval, passes=args.mc_passes)
    baseline = IsolationForestBaseline().fit(x_train)
    baseline_scores = baseline.score_samples(x_eval)
    latent = latent_means(model, x_eval)
    metrics = {"dataset_mode": "real_root_unlabelled" if is_real else "synthetic_demo",
               "n_events": int(len(x_eval)), "features": FEATURE_NAMES,
               "mean_anomaly_score": float(np.mean(scores)),
               "mean_epistemic_uncertainty": float(np.mean(uncertainty)),
               "isolation_forest_mean_score": float(np.mean(baseline_scores))}
    if y_eval is not None:
        metrics.update(compute_metrics(y_eval, scores, uncertainty))
        metrics["isolation_forest_roc_auc"] = float(
            __import__(
                "sklearn.metrics",
                fromlist=["roc_auc_score"]).roc_auc_score(
                y_eval,
                baseline_scores))
        make_publication_plots(
            y_eval, scores, uncertainty, latent, history, out)
    else:
        # No truth labels: plots show score and uncertainty distributions only.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for vals, name, xlabel in [(scores, "anomaly_score", "Anomaly score"), (
                uncertainty, "uncertainty", "MC-dropout uncertainty")]:
            plt.figure(figsize=(7, 5), dpi=180)
            plt.hist(vals, bins=60, histtype="step", density=True)
            plt.xlabel(xlabel)
            plt.ylabel("Density")
            plt.tight_layout()
            plt.savefig(out / f"{name}.png")
            plt.close()
        np.save(out / "latent_means.npy", latent)
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts written to: {out.resolve()}")


if __name__ == "__main__":
    main()
