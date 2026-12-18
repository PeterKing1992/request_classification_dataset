import argparse

import torch

from classifiers.linear_baseline import ticketClassifier as LinearClassifier
from classifiers.linear_classifier_width_192 import ticketClassifier as Classifier192
from classifiers.linear_classifier import ticketClassifier as Classifier384
from classifiers.linear_classifier_width_768 import ticketClassifier as Classifier768
from classifiers.linear_classifier_2x384 import ticketClassifier as Classifier2x384
from classifiers.linear_classifier_attention_pooling import ticketClassifier as AttentionClassifier
from classifiers.linear_classifier_layered_fusion import ticketClassifier as LayerFusionClassifier
from classifiers.linear_classifier_contrastive_loss import ticketClassifier as SupConClassifier
from classifiers.roberta_baseline import ticketClassifier as RobertaClassifier
from data_analysis import split_dataset
from get_datasets import load_banking77
from get_pretrained import get_tokenizer
from training import new_plot_dir, run_training, save_average_results, tokenize_data
from transformers import set_seed


def main():
    classifiers = {
        "linear": LinearClassifier,
        "linear_supcon": LinearClassifier,
        "attention": AttentionClassifier,
        "fusion": LayerFusionClassifier,
        "1x192": Classifier192,
        "1x384": Classifier384,
        "supcon": SupConClassifier,
        "1x768": Classifier768,
        "2x384": Classifier2x384,
    }
    roberta_models = {"roberta": "linear", "ROBERTA pooling": "pooling"}
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["distilbert", "roberta"],
                        help="Pretrained encoder (default: distilbert)")
    parser.add_argument("--model", choices=[*classifiers, *roberta_models],
                        help='Classifier (default: 1x768 for DistilBERT, linear for RoBERTa). '
                             'Use "ROBERTA pooling" for masked mean pooling.')
    parser.add_argument("--freeze-backbone", action="store_true", help="Train only the classifier head")
    parser.add_argument("--runs", type=int, default=5, help="Number of independent runs (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="First seed (default: 42)")
    parser.add_argument("--max-epochs", type=int, help="Optional limit on training epochs")
    parser.add_argument("--patience", type=int, default=2, help="Epochs to wait for improvement")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum decrease in validation loss")
    args = parser.parse_args()
    if args.model in roberta_models:
        if args.backbone == "distilbert":
            parser.error(f'--model "{args.model}" requires the RoBERTa backbone')
        args.backbone = "roberta"
        args.model = roberta_models[args.model]

    backbone_name = args.backbone or "distilbert"
    if args.model is None:
        args.model = "linear" if backbone_name == "roberta" else "1x768"

    if backbone_name == "roberta" and args.model not in ("linear", "pooling", "1x384", "fusion", "attention", "supcon"):
        parser.error('RoBERTa supports linear, "ROBERTA pooling", 1x384, fusion, attention and supcon')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = 1e-3 if args.freeze_backbone else 2e-5
    if args.freeze_backbone:
        if args.model == "linear_supcon":
            print("With DistilBERT frozen, only cross-entropy updates the linear classifier.")
        print(f"Training {backbone_name} {args.model} on {device} with frozen backbone (lr={lr})")
    else:
        print(f"Training {backbone_name} {args.model} on {device}")

    train, validation = split_dataset(load_banking77("train"))
    test = load_banking77("test")

    tokenizer = get_tokenizer(backbone_name)
    train_set, train_v = tokenize_data(train, tokenizer, device)
    validation_set, validation_v = tokenize_data(validation, tokenizer, device)
    test_set, test_v = tokenize_data(test, tokenizer, device)

    name = f"roberta_{args.model}" if backbone_name == "roberta" else args.model
    run_name = f"ticketClassifier_{name}"
    if args.freeze_backbone:
        run_name += "_frozen"

    plot_dir = new_plot_dir(run_name)
    runs = []
    for i in range(args.runs):
        seed = args.seed + i
        set_seed(seed)
        print(f"Run {i + 1}/{args.runs} (seed {seed})")

        if backbone_name == "distilbert":
            model = classifiers[args.model]()
        elif args.model == "linear":
            model = RobertaClassifier()
        elif args.model == "pooling":
            model = RobertaClassifier(pooling="mean")
        else:
            model = classifiers[args.model]("roberta")

        model = model.to(device)
        model.run_name = run_name
        if args.freeze_backbone:
            getattr(model, backbone_name).requires_grad_(False)

        run_dir = plot_dir / f"seed_{seed}" if args.runs > 1 else plot_dir
        results = run_training(
            train_set, train_v, validation_set, validation_v, test_set, test_v,
            model=model, lr=lr, batch_size=32, max_epochs=args.max_epochs,
            patience=args.patience, min_delta=args.min_delta,
            use_supcon=args.model in ("supcon", "linear_supcon"), plot_dir=run_dir
        )
        torch.save(model.state_dict(), run_dir / "model.pt")
        results["seed"] = seed
        del results["model"], model
        runs.append(results)

    if args.runs > 1:
        save_average_results(runs, plot_dir)


if __name__ == "__main__":
    main()
