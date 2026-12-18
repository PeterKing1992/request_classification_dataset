import csv
import random
from collections import defaultdict
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

# We import torch and the nn module
import torch
import torch.nn as nn

# We import NumPy and tqdm
import numpy as np
from tqdm import tqdm

# We need few items from Scikit-Learn
import sklearn.datasets as DataSets
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Also we need to plot few curves
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from classifiers.linear_classifier import ticketClassifier
from classifiers.linear_classifier_contrastive_loss import supercon_loss, ticketClassifier as SupConClassifier


def make_example_data():
    dataset = DataSets.make_classification(n_samples = 10000
                                           , n_features = 20
                                           , n_informative=5
                                           , n_redundant=15
                                           , random_state=1)
    X, v = dataset
    return X, v


@torch.no_grad()
def evaluate(model, X_data, v_data, loss_fn, *, batch_size=32, return_predictions=False):
    model.eval()
    batches = []
    for batch in X_data.split(batch_size):
        logits, _ = model(batch)
        batches.append(logits)
    results = torch.cat(batches)
    predictions = results.argmax(dim=1)
    accuracy = (predictions == v_data).float().mean()
    loss = loss_fn(results, v_data)
    if return_predictions:
        return accuracy, loss, predictions
    return accuracy, loss


def new_plot_dir(name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return Path(__file__).resolve().parent / "plots" / f"{name}_{timestamp}"


def add_run_summary(ax, summary):
    ax.annotate(
        summary, xy=(0.5, 0), xycoords="axes fraction",
        xytext=(0, -48), textcoords="offset points",
        ha="center", va="top", fontsize=10, linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="none")
    )


def save_training_plots(runs, plot_dir, summary):
    plot_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, max(run["stopping_epoch"] for run in runs) + 1)
    marker = "o" if len(epochs) <= 20 else None
    prefix = "Mean " if len(runs) > 1 else ""

    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for split in ("training", "validation"):
            histories = [run[f"{split}_{metric}_history"] for run in runs]
            values = [np.nanmean(epoch) for epoch in zip_longest(*histories, fillvalue=np.nan)]
            ax.plot(epochs, values, label=split.capitalize(), marker=marker)

        ax.set(title=f"{prefix}training and validation {metric}".capitalize(),
               xlabel="Epoch", ylabel=metric.capitalize())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(runs) > 1:
            ticks = np.linspace(1, len(epochs), min(10, len(epochs)), dtype=int)
            labels = []
            for epoch in ticks:
                count = sum(run["stopping_epoch"] >= epoch for run in runs)
                labels.append(f"{epoch} ({count})")
            ax.set_xticks(ticks, labels)
            ax.set_xlabel("Epoch (runs contributing)")
        if metric == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        add_run_summary(ax, summary)
        fig.savefig(plot_dir / f"{metric}_curve.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 15))
    matrix = np.mean([run["confusion_matrix"] for run in runs], axis=0)
    ConfusionMatrixDisplay(matrix).plot(include_values=False, cmap="Blues", ax=ax)
    ax.set_title(f"{prefix}confusion matrix on the test set".capitalize())
    add_run_summary(ax, summary)
    fig.savefig(plot_dir / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_average_results(runs, plot_dir):
    scores = [run["test_accuracy"].item() for run in runs]
    mean = np.mean(scores)
    std = np.std(scores, ddof=1)
    summary = f"{len(runs)} runs    |    Mean test accuracy {mean:.2%}    |    SD {std * 100:.2f} pp"
    save_training_plots(runs, plot_dir, summary)

    with (plot_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "best_epoch", "stopping_epoch", "test_accuracy"])
        for run, score in zip(runs, scores):
            writer.writerow([run["seed"], run["best_epoch"] + 1, run["stopping_epoch"], score])
        writer.writerow(["mean", "", "", mean])
        writer.writerow(["std", "", "", std])

    print(summary)
    print(f"Average plots and results saved to {plot_dir}")


def sample_batch(groups, batch_size, rng):
    indices = []
    for group in rng.sample(groups, batch_size // 2):
        indices.extend(rng.sample(group, 2))
    return indices


def training_loop(model, train_set, train_v, validation_set, validation_v,
                  test_set, test_v, max_epochs=300, batch_size=40,
                  patience=12, min_delta=1e-4, lr=1e-4, use_supcon=False, plot_dir=None):
    """Train, select on validation loss, restore the best state, then test once."""
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    backbone = getattr(model, "distilbert", None)
    if backbone is None:
        backbone = getattr(model, "roberta", None)
    frozen = backbone is not None and not any(p.requires_grad for p in backbone.parameters())
    loss_fn = nn.CrossEntropyLoss()
    batch_starts = list(range(0, len(train_set), batch_size))
    if use_supcon:
        rng = random.Random(torch.initial_seed())
        by_label = defaultdict(list)
        for i, label in enumerate(train_v.tolist()):
            by_label[label].append(i)

        groups = [group for group in by_label.values() if len(group) >= 2]
        if batch_size % 2 or batch_size // 2 > len(groups):
            raise ValueError("SupCon needs an even batch size and enough distinct classes for each pair.")

    # TODO 2: initialise histories for training loss, validation loss, and
    #         validation accuracy, along with best-state and stale-epoch trackers.
    training_loss_history = []
    training_accuracy_history = []
    validation_loss_history= []
    validation_accuracy_history=[]
    best_state =None
    lowest_loss = float("inf")
    best_epoch = -1
    stale_epochs=0
    num_epochs = 0
    epoch_limit = f"/{max_epochs}" if max_epochs is not None else ""
    while max_epochs is None or num_epochs < max_epochs:
    # TODO 3: for every training mini-batch, run zero-grad, forward, loss,
    #         backward, and optimiser step.
        model.train()
        if frozen:
            backbone.eval()
        training_loss_list = []
        correct = 0
        total_samples = 0
        for i in batch_starts:
            if use_supcon:
                indices = sample_batch(groups, batch_size, rng)
            else:
                indices = slice(i, i + batch_size)

            batch = train_set[indices]
            batch_labels = train_v[indices]
            total_samples += len(batch_labels)
            logits, features = model(batch)
            loss = loss_fn(logits, batch_labels)
            training_loss_list.append(loss.item())
            if use_supcon:
                loss = loss + 0.1 * supercon_loss(features, batch_labels)

            correct += (logits.argmax(dim=1) == batch_labels).sum().item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    # TODO 4: after every epoch, call `evaluate()` on validation data and append
    #         all three requested history values.
        accuracy, loss = evaluate(model, validation_set, validation_v, loss_fn, batch_size=batch_size)
        validation_loss_history.append(loss.item())
        validation_accuracy_history.append(accuracy.item())
        print(f"Epoch {num_epochs + 1}{epoch_limit} - val loss {loss.item():.4f}, val accuracy {accuracy.item():.2%}")

        mean_loss = sum(training_loss_list) / len(training_loss_list)
        training_loss_history.append(mean_loss)
        training_accuracy_history.append(correct / total_samples)
        
    # TODO 5: save a deep copy whenever validation loss improves by `min_delta`;
    #         stop after `patience` non-improving epochs.
        if loss.item() < lowest_loss - min_delta:
            lowest_loss = loss.item()
            stale_epochs = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = num_epochs
        else:
            stale_epochs += 1

        num_epochs += 1
        if stale_epochs >= patience:
            break
       
    # TODO 6: restore the selected checkpoint, evaluate validation again, and
    #         evaluate the held-out test set exactly once.
    model.load_state_dict(best_state)
    validation_accuracy,validation_loss = evaluate(model, validation_set, validation_v, loss_fn, batch_size=batch_size)

    accuracy, loss, test_predictions = evaluate(
        model, test_set, test_v, loss_fn, batch_size=batch_size, return_predictions=True
    )
    
    # TODO 7: return the model, histories, best/stopping epochs, settings, and
    #         selected validation/final test metrics in a dictionary.
    results = {
        "model": model,
        "training_accuracy_history": training_accuracy_history,
        "training_loss_history": training_loss_history, 
        "validation_loss_history": validation_loss_history, 
        "validation_accuracy_history": validation_accuracy_history, 
        "validation_accuracy": validation_accuracy, 
        "validation_loss": validation_loss,
        "test_accuracy": accuracy,
        "confusion_matrix": confusion_matrix(test_v.cpu(), test_predictions.cpu(), labels=range(77)),
        "test_loss": loss, 
        "best_epoch": best_epoch, 
        "stopping_epoch": num_epochs, 
        "patience": patience,
        "minimum_improvement": min_delta
    }
    if plot_dir is None:
        plot_dir = new_plot_dir(getattr(model, "run_name", type(model).__name__))
    results["plot_dir"] = plot_dir
    summary = (f"Best validation accuracy {max(validation_accuracy_history):.2%}    |    "
               f"final test accuracy {accuracy.item():.2%}")
    save_training_plots([results], plot_dir, summary)
    return results


def run_training(train_set, train_v, validation_set, validation_v, test_set, test_v,
                 *, model=None, lr=1e-4, batch_size=40, max_epochs=300,
                 patience=12, min_delta=1e-4, use_supcon=False, plot_dir=None):
    if model is None:
        model = SupConClassifier() if use_supcon else ticketClassifier()

    result_dict = training_loop(
        model, train_set, train_v, validation_set, validation_v, test_set, test_v,
        lr=lr, batch_size=batch_size, max_epochs=max_epochs,
        patience=patience, min_delta=min_delta, use_supcon=use_supcon, plot_dir=plot_dir
    )

    if max_epochs is None or result_dict["stopping_epoch"] < max_epochs:
        print(f"Stopped early after {result_dict['stopping_epoch']} epochs.")

    print(f"Using epoch {result_dict['best_epoch'] + 1} with {result_dict['validation_accuracy'].item():.2%} validation accuracy.")
    print(f"Test accuracy: {result_dict['test_accuracy'].item():.2%}")
    print(f"Saved plots to {result_dict['plot_dir']}")

    return result_dict


def tokenize_data(df, tokenizer, device):
    tokens = tokenizer(
        df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt"
    )
    labels = torch.tensor(df["label"].tolist(), dtype=torch.long, device=device)
    return tokens["input_ids"].to(device), labels
