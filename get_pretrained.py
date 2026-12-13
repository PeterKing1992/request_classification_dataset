from transformers import AutoModel

def get_pretrained_model():
    model = AutoModel.from_pretrained(
        "distilbert/distilbert-base-uncased"
    )

    model.save_pretrained("distilbert_model")
    return model

if __name__ == "__main__":
    model = get_pretrained_model()