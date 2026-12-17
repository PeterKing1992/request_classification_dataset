import os
from pathlib import Path

os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")

from transformers import AutoModel, AutoTokenizer


models = {
    "distilbert": "distilbert/distilbert-base-uncased",
    "roberta": "FacebookAI/roberta-base",
}


def get_pretrained_model(name="distilbert", **kwargs):
    folder = Path(__file__).resolve().parent / f"{name}_model"
    if (folder / "model.safetensors").is_file():
        return AutoModel.from_pretrained(folder, **kwargs)

    model = AutoModel.from_pretrained(models[name], **kwargs)
    model.save_pretrained(folder)
    return model


def get_tokenizer(name="distilbert"):
    folder = Path(__file__).resolve().parent / f"{name}_model"
    if (folder / "tokenizer.json").is_file():
        return AutoTokenizer.from_pretrained(folder)

    tokenizer = AutoTokenizer.from_pretrained(models[name], model_input_names=["input_ids", "attention_mask"])
    tokenizer.save_pretrained(folder)
    return tokenizer


if __name__ == "__main__":
    model = get_pretrained_model()
    tokenizer = get_tokenizer()
