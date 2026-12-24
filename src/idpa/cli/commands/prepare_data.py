def prepare_data():
    """
    Splits the raw Fashion-MNIST data into train, validation and test CSVs.
    Uses a fixed seed, so every run creates the same split.
    """
    from idpa.experiments.shared.dataset.split import create_split_files

    create_split_files()
