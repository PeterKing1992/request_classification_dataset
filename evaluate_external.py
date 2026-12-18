import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import torch

from classifiers.linear_baseline import ticketClassifier as Linear
from classifiers.linear_classifier import ticketClassifier as MLP
from get_pretrained import get_tokenizer
from training import evaluate, new_plot_dir, tokenize_data


root = Path(__file__).resolve().parent
labels = {
    "activate_card": 0, "recover_swallowed_card": 18, "close_account": 55, "cancel_transfer": 8,
    "pin_change": 21, "report_lost_card": 41, "card_declined": 25, "exchange_rate": 32,
}
models = {
    "DistilBERT linear": "linear_multi_seed",
    "DistilBERT 1x384": "1x384_*",
    "DistilBERT SupCon": "supcon_*",
    "RoBERTa 1x384": "roberta_multi_seed",
    "RoBERTa SupCon": "roberta_supcon_multi_seed",
}


def normalize(text):
    return text.str.normalize("NFKC").str.casefold().str.replace(r"[\W_]+", "", regex=True)


def load_external(test):
    bitext = pd.read_parquet(
        "https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset/"
        "resolve/3e3621092fc6baaf7f53ceb6f091c60ae99acb67/bitext-retail-banking-llm-chatbot-training-dataset.parquet"
    )
    with urlopen("https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json") as f:
        clinc = json.load(f)

    rows = [("Bitext", "train", i, intent, text) for i, (intent, text)
            in enumerate(zip(bitext.intent, bitext.instruction)) if intent in labels]
    for split in ("test", "val", "train"):
        rows.extend(("CLINC150", split, i, intent, text) for i, (text, intent)
                    in enumerate(clinc[split]) if intent in labels)

    data = pd.DataFrame(rows, columns=["source", "split", "row_index", "intent", "text"])
    data["label"] = data.intent.map(labels)
    banking = pd.concat([pd.read_csv(root / "banking77.csv").text, test.text])
    key = normalize(data.text)
    data = data[~key.isin(normalize(banking)) & ~key.duplicated()]
    reviewed = pd.read_csv(root / "data/external_reviewed.csv")
    data = data.merge(reviewed, how="left", indicator=True)
    data["reviewed"] = data.pop("_merge") == "both"
    if data.reviewed.sum() != 240 or len(data) != 4394:
        raise ValueError("The reviewed sample no longer matches the source datasets")
    return data


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = pd.read_csv(root / "banking77_test.csv")
    data = load_external(test)
    combined = pd.concat([data, test], ignore_index=True)
    results = []
    predictions = data.drop(columns="text")
    for name, folder in models.items():
        backbone = "roberta" if name.startswith("RoBERTa") else "distilbert"
        inputs, targets = tokenize_data(combined, get_tokenizer(backbone), device)
        model = Linear() if name == "DistilBERT linear" else MLP(backbone)
        model.to(device)
        paths = sorted((root / "plots").glob(f"ticketClassifier_{folder}/seed_*/model.pt"))
        if not paths or len({p.parent.name for p in paths}) != len(paths):
            raise ValueError(f"Missing or duplicate checkpoints for {name}. Check the folder pattern.")
        for path in paths:
            seed = int(path.parent.name.split("_")[1])
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            _, _, pred = evaluate(model, inputs, targets, torch.nn.CrossEntropyLoss(), return_predictions=True)
            pred = pred.cpu().numpy()
            predictions[f"{name} seed {seed}"] = pred[:len(data)]
            correct = data.label == pred[:len(data)]
            ref = test.label == pred[len(data):]
            results.append({
                "model": name, "seed": seed, "banking77_full": ref.mean(),
                "banking77_same_8": ref[test.label.isin(labels.values())].mean(),
                "reviewed_240": correct[data.reviewed].mean(),
                "reviewed_bitext_120": correct[data.reviewed & (data.source == "Bitext")].mean(),
                "reviewed_clinc_120": correct[data.reviewed & (data.source == "CLINC150")].mean(),
                "all_4394_macro_recall": correct.groupby(data.label).mean().mean(),
                "all_4394_accuracy": correct.mean(),
            })
        print(f"Evaluated {name} on {len(paths)} seeds")

    output = new_plot_dir("external_eval")
    output.mkdir(parents=True)
    scores = pd.DataFrame(results)
    summary = scores.drop(columns="seed").groupby("model").mean()
    scores.to_csv(output / "by_seed.csv", index=False)
    summary.to_csv(output / "summary.csv")
    predictions.to_csv(output / "predictions.csv", index=False)
    print(summary.to_string(float_format="{:.2%}".format))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
