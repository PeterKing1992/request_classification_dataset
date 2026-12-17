import argparse
import math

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
from training import run_training, tokenize_data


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
        torch.manual_seed(42)
        print(f"Training {backbone_name} {args.model} on {device} with frozen backbone (lr={lr})")
    else:
        print(f"Training {backbone_name} {args.model} on {device}")

    train, validation = split_dataset(load_banking77("train"))
    test = load_banking77("test")

    tokenizer = get_tokenizer(backbone_name)
    train_set, train_v = tokenize_data(train, tokenizer, device)
    validation_set, validation_v = tokenize_data(validation, tokenizer, device)
    test_set, test_v = tokenize_data(test, tokenizer, device)

    if backbone_name == "roberta":
        if args.model == "linear":
            model = RobertaClassifier()
        elif args.model == "pooling":
            model = RobertaClassifier(pooling="mean")
        else:
            model = classifiers[args.model]("roberta")
        model.run_name = f"ticketClassifier_roberta_{args.model}"
    else:
        model = classifiers[args.model]()
        model.run_name = f"ticketClassifier_{args.model}"

    model = model.to(device)
    if args.freeze_backbone:
        getattr(model, backbone_name).requires_grad_(False)
        model.run_name += "_frozen"

    results = run_training(
        train_set, train_v, validation_set, validation_v, test_set, test_v,
        model=model, lr=lr, batch_size=32, max_epochs=args.max_epochs,
        patience=args.patience, min_delta=args.min_delta,
        use_supcon=args.model in ("supcon", "linear_supcon")
    )
    torch.save(model.state_dict(), results["plot_dir"] / "model.pt")


if __name__ == "__main__":
    main()
