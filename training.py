# We import torch and the nn module
import torch
import torch.nn as nn

# We import NumPy and tqdm
import numpy as np
from tqdm import tqdm

# We need few items from Scikit-Learn
import sklearn.datasets as DataSets

# Also we need to plot few curves
import matplotlib.pyplot as plt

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
def evaluate(model, X_data, v_data, loss_fn):
    """Return BCE and thresholded accuracy without changing model parameters."""
    # TODO: switch to evaluation mode, compute predictions, BCE, and accuracy.
    model.eval()
    results = model.forward(X_data)
    predictions =(results >= 0.5).float()
    accuracy = (predictions == v_data).float().mean()
    loss = loss_fn(results, v_data)
    return accuracy, loss

def training_loop(model, train_set, train_v, validation_set, validation_v,
                  test_set, test_v, max_epochs=300, batch_size=40,
                  patience=12, min_delta=1e-4, lr=1e-4):
    """Train, select on validation loss, restore the best state, then test once."""
    batch_starts = list(range(0, len(train_set), batch_size))
    # TODO 2: initialise histories for training loss, validation loss, and
    #         validation accuracy, along with best-state and stale-epoch trackers.
    training_loss_history = []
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
        for i in batch_starts:
            optimizer = torch.optim.Adam(model.parameters()
                            , lr=0.0001 # this specifies the learning rate
                            )
            forward_result=model.forward(train_set[i: i+batch_size])
            loss_fn = nn.BCELoss()
            loss = loss_fn(forward_result, train_v[i: i+batch_size])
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

    accuracy, loss = evaluate(model, test_set, test_v, nn.BCELoss())
    
    # TODO 7: return the model, histories, best/stopping epochs, settings, and
    #         selected validation/final test metrics in a dictionary.
    return {
        "model": model, 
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
    # TODO 3: plot training and validation BCE against completed epoch number.
    epochs = range(1, result_dict["stopping_epoch"] + 1)
    plt.plot(epochs, result_dict["training_loss_history"], label="Training Loss")
    plt.plot(epochs, result_dict["validation_loss_history"], label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()
    return result_dict
