from argparse import ArgumentParser, Namespace


import random
import argparse

def splitData(data: list[int], ratio: float = .8) -> tuple[list[int], list[int]]:
    """
    Splits the data sequentially to training, and test.
    """
    train_size: int = int(len(data) * ratio)
    train_set: list[int] = data[:train_size]
    test_set: list[int] = data[train_size:]
    return train_set, test_set

def splitDataRandom(data: list[int], ratio: float = .8) -> tuple[list[int], list[int]]:
    """
    Splits the data randomly to training, and test.
    """
    new_data: list[int] = data.copy()
    random.shuffle(new_data)
    train_size: int = int(len(new_data) * ratio)
    train_set: list[int] = new_data[:train_size]
    test_set: list[int] = new_data[train_size:]

    return train_set, test_set

def splitDataThreeWay(data: list[int], pick_random: bool = True, ratio_between_train_test: float = .8, ratio_between_val_test: float = .5) -> tuple[list[int], list[int], list[int]]:
    """
    Splits the data to training, validation, and test.
    """
    new_data: list[int] = data.copy()
    if pick_random:
        random.shuffle(new_data)

    train_size: int = int(len(new_data) * ratio_between_train_test)
    trainSet: list[int] = new_data[:train_size]
    val_test_set: list[int] = new_data[train_size:]

    valSize: int = int(len(val_test_set) * ratio_between_val_test)
    val_set: list[int] = val_test_set[:valSize]
    test_set: list[int] = val_test_set[valSize:]

    return trainSet, val_set, test_set


def main():
    parser: ArgumentParser = argparse.ArgumentParser()
    _ = parser.add_argument("--file", required=True, type=str, help="Path to the dataset file")
    args: Namespace = parser.parse_args()
    print(f"Reading data from {args}")



if __name__ == "__main__":
    main()