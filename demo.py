import argparse
from pathlib import Path

import torch
from datasets import load_dataset

from classifiers.linear_classifier import ticketClassifier
from get_pretrained import get_tokenizer


def main():
    root = Path(__file__).resolve().parent
    default_model = root / "plots/ticketClassifier_roberta_multi_seed/seed_42/model.pt"
    parser = argparse.ArgumentParser(description="Classify a banking request with RoBERTa 1x384")
    parser.add_argument("--checkpoint", type=Path, default=default_model)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("Missing trained RoBERTa 1x384 weights. Use --checkpoint path/to/model.pt")

    tokenizer = get_tokenizer("roberta")
    model = ticketClassifier("roberta")
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    labels = load_dataset("PolyAI/banking77", split="test").features["label"].names

    while True:
        text = input("Enter a banking request (press Enter to quit): ").strip()
        if not text:
            break

        tokens = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
        with torch.inference_mode():
            logits, _ = model(tokens.input_ids, tokens.attention_mask)
        prediction = logits.argmax(dim=1).item()
        print("Predicted intent:", labels[prediction])


if __name__ == "__main__":
    main()
