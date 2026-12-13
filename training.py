from datetime import datetime
from pathlib import Path

# We import torch and the nn module
import torch
import torch.nn as nn

# We import NumPy and tqdm
import numpy as np
from tqdm import tqdm

# We need few items from Scikit-Learn
import sklearn.datasets as DataSets
from sklearn.metrics import ConfusionMatrixDisplay

# Also we need to plot few curves
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from classifiers.linear_classifier import ticketClassifier


def make_example_data():
    dataset = DataSets.make_classification(n_samples = 10000
                                           , n_features = 20
                                           , n_informative=5
                                           , n_redundant=15
                                           , random_state=1)
    X, v = dataset
    return X, v


@torch.no_grad()
def evaluate(model, X_data, v_data, loss_fn, *, return_predictions=False):
    """Return BCE and thresholded accuracy without changing model parameters."""
    # TODO: switch to evaluation mode, compute predictions, BCE, and accuracy.
    model.eval()
    results = model.forward(X_data)
    predictions =(results >= 0.5).float()
    accuracy = (predictions == v_data).float().mean()
    loss = loss_fn(results, v_data)
    if return_predictions:
        return accuracy, loss, predictions
    return accuracy, loss


def save_training_plots(results, test_labels, test_predictions):
    model_name = type(results["model"]).__name__
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    plot_dir = Path(__file__).resolve().parent / "plots" / f"{model_name}_{timestamp}"
    plot_dir.mkdir(parents=True)

    epochs = range(1, results["stopping_epoch"] + 1)
    marker = "o" if len(epochs) <= 20 else None

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, results["training_loss_history"], label="Training", marker=marker)
    ax.plot(epochs, results["validation_loss_history"], label="Validation", marker=marker)
    ax.set(title="Training and validation loss", xlabel="Epoch", ylabel="Loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(plot_dir / "loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, results["training_accuracy_history"], label="Training", marker=marker)
    ax.plot(epochs, results["validation_accuracy_history"], label="Validation", marker=marker)
    ax.set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(plot_dir / "accuracy_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        test_labels.cpu().flatten().long(),
        test_predictions.cpu().flatten().long(),
        labels=[0, 1],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Confusion matrix on the test set")
    fig.savefig(plot_dir / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Plots saved to {plot_dir}")
    return plot_dir


def training_loop(model, train_set, train_v, validation_set, validation_v,
                  test_set, test_v, max_epochs=300, batch_size=40,
                  patience=12, min_delta=1e-4, lr=1e-4):
    """Train, select on validation loss, restore the best state, then test once."""
    batch_starts = list(range(0, len(train_set), batch_size))
    # TODO 2: initialise histories for training loss, validation loss, and
    #         validation accuracy, along with best-state and stale-epoch trackers.
    training_loss_history = []
    training_accuracy_history = []
    validation_loss_history= []
    validation_accuracy_history=[]
    best_state =None
    lowest_loss = 99999999
    best_epoch = -1
    stale_epochs=0
    num_epochs = 0
    while num_epochs < max_epochs:
    # TODO 3: for every training mini-batch, run zero-grad, forward, loss,
    #         backward, and optimiser step.
        training_loss_list = []
        correct = 0
        for i in batch_starts:
            optimizer = torch.optim.Adam(model.parameters()
                            , lr=0.0001 # this specifies the learning rate
                            )
            forward_result=model.forward(train_set[i: i+batch_size])
            loss_fn = nn.BCELoss()
            batch_labels = train_v[i: i+batch_size]
            loss = loss_fn(forward_result, batch_labels)
            correct += ((forward_result >= 0.5) == batch_labels).sum().item()
            training_loss_list.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    # TODO 4: after every epoch, call `evaluate()` on validation data and append
    #         all three requested history values.
        accuracy, loss = evaluate(model, validation_set, validation_v, nn.BCELoss())
        validation_loss_history.append(loss.item())
        validation_accuracy_history.append(accuracy.item())

        mean_loss = sum(training_loss_list) / len(training_loss_list)
        training_loss_history.append(mean_loss)
        training_accuracy_history.append(correct / len(train_v))
        
    # TODO 5: save a deep copy whenever validation loss improves by `min_delta`;
    #         stop after `patience` non-improving epochs.
        if loss < lowest_loss - min_delta:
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
    validation_accuracy,validation_loss = evaluate(model, validation_set, validation_v, nn.BCELoss())

    accuracy, loss, test_predictions = evaluate(
        model, test_set, test_v, nn.BCELoss(), return_predictions=True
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
        "test_loss": loss, 
        "best_epoch": best_epoch, 
        "stopping_epoch": num_epochs, 
        "patience": patience,
        "minimum_improvement": min_delta
    }
    results["plot_dir"] = save_training_plots(results, test_v, test_predictions)
    return results


def run_training(train_set, train_v, validation_set, validation_v, test_set, test_v):
    # first, instantiate the model 
    myModel = ticketClassifier()

    # now define the optimizer
    optimizer = torch.optim.Adam(myModel.parameters()
                            , lr=0.0001 # this specifies the learning rate
                            )

    myModel = ticketClassifier()

    # TODO 1: call the completed `training_loop(myModel, train_set, train_v, validation_set, validation_v, test_set, test_v)`.
    result_dict = training_loop(myModel, train_set, train_v, validation_set, validation_v, test_set, test_v)
    # TODO 2: print best validation accuracy, best epoch, stopping epoch, patience,
    #         minimum improvement, and the final one-time test accuracy.
    print("Best validation accuracy:", result_dict["validation_accuracy"])
    print("Best epoch:", result_dict["best_epoch"])
    print("Stopping epoch:", result_dict["stopping_epoch"])
    print("Patience:", result_dict["patience"])
    print("Minimum improvement:", result_dict["minimum_improvement"])
    print("Final test accuracy:", result_dict["test_accuracy"])

    return result_dict
