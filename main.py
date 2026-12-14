import torch

from classifiers.linear_classifier import ticketClassifier
from data_analysis import split_dataset
from get_datasets import load_banking77
from get_pretrained import get_tokenizer
from training import run_training, tokenize_data


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    train, validation = split_dataset(load_banking77("train"))
    test = load_banking77("test")

    tokenizer = get_tokenizer()
    train_set, train_v = tokenize_data(train, tokenizer, device)
    validation_set, validation_v = tokenize_data(validation, tokenizer, device)
    test_set, test_v = tokenize_data(test, tokenizer, device)

    model = ticketClassifier().to(device)
    results = run_training(
        train_set, train_v, validation_set, validation_v, test_set, test_v,
        model=model, lr=2e-5, batch_size=32, max_epochs=5, patience=2
    )
    torch.save(model.state_dict(), results["plot_dir"] / "model.pt")


if __name__ == "__main__":
    main()
