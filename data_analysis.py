from sklearn.model_selection import train_test_split

from get_datasets import load_banking77


def split_dataset(df, val_ratio=0.2):
    return train_test_split(df, test_size=val_ratio, stratify=df["label"], random_state=42)


def main():
    df = load_banking77("train")
    print("Dataset loaded successfully.")
    print(df.head())

    classes = df['label'].unique()
    print(f"Number of unique classes: {len(classes)}")
    for cls in classes:
        print(f"Class: {cls}")
        print(f"number of samples: {len(df[df['label'] == cls])}")

    train_dataset, validation_dataset = split_dataset(df)
    test_dataset = load_banking77("test")
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(validation_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")


if __name__ == "__main__":
    main()
