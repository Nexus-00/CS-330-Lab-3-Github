from argparse import ArgumentParser, Namespace
from typing import TypedDict, NotRequired, cast
import pandas as pd
import numpy as np
from rich import print

import random
import argparse


class AnalysisResult(TypedDict):
    """Type definition for analysis results."""
    overall_mean: float
    overall_max: float
    overall_min: float
    overall_std: float
    avg_feature_correlation: float
    top_5_correlated_pairs: list[tuple[str, str, float]]
    per_label_stats: NotRequired[dict[int, float]]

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

def analyzeData(data: pd.DataFrame) -> AnalysisResult:
    """
    Does some analysis, and prints mean, max, min, and correlation of features.
    """
    features = data.drop(columns=["label"]) if "label" in data.columns else data

    means = features.mean()
    overall_mean = float(means.mean())

    max_values = features.max()
    overall_max = float(max_values.max())  # pyright: ignore[reportAny]

    min_values = features.min()
    overall_min = float(min_values.min())  # pyright: ignore[reportAny]

    stds = features.std()
    overall_std = float(stds.mean())

    correlation_matrix = features.corr()

    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    upper_triangle = correlation_matrix.where(mask)
    stacked = upper_triangle.stack()
    avg_feature_correlation = cast(float, stacked.mean())

    # Top 5 correlated feature pairs
    correlations: pd.Series[float] = stacked.sort_values(ascending=False)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]
    top_5_pairs: list[tuple[str, str, float]] = []
    for idx, corr in correlations.head(5).items():  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        idx_tuple = cast(tuple[str, str], idx)
        top_5_pairs.append((str(idx_tuple[0]), str(idx_tuple[1]), float(corr)))  # pyright: ignore[reportUnknownArgumentType]

    # Build result
    analysis: AnalysisResult = {
        "overall_mean": overall_mean,
        "overall_max": overall_max,
        "overall_min": overall_min,
        "overall_std": overall_std,
        "avg_feature_correlation": avg_feature_correlation,
        "top_5_correlated_pairs": top_5_pairs,
    }

    # Per-label statistics
    if "label" in data.columns:
        label_stats: dict[int, float] = {}
        grouped: pd.Series[float] = data.groupby("label")[features.columns].mean().mean(axis=1)  # pyright: ignore[reportUnknownMemberType]
        for label, mean_val in grouped.items():
            label_stats[int(str(label))] = float(mean_val)
        analysis["per_label_stats"] = label_stats

    return analysis

def printAnalysis(analysis: AnalysisResult) -> None:
    """
    Prints the analysis results.
    """
    print("[green underline]Feature Statistics:")
    print(f"[blue]Overall Mean:[/blue] {analysis['overall_mean']:.4f}")
    print(f"[blue]Overall Max:[/blue] {analysis['overall_max']:.4f}")
    print(f"[blue]Overall Min:[/blue] {analysis['overall_min']:.4f}")
    print(f"[blue]Overall Std Dev:[/blue] {analysis['overall_std']:.4f}")

    print("\n[orange3 underline]Correlation Analysis:")
    print(f"[yellow]Average Feature Correlation:[/yellow] {analysis['avg_feature_correlation']:.4f}")

    print("\n[magenta]Top 5 Most Correlated Feature Pairs:[/magenta]")
    top_5_pairs = analysis.get("top_5_correlated_pairs", [])
    for feat1, feat2, corr in top_5_pairs:
        print(f"  [cyan]{feat1}[/cyan] & [cyan]{feat2}[/cyan]: {corr:.4f}")

    per_label_stats = analysis.get("per_label_stats")
    if per_label_stats is not None:
        print("\n[red underline]Per-Label Statistics:")
        for label, mean_val in per_label_stats.items():
            print(f"  [white]Label {label}:[/white] Mean pixel intensity = {mean_val:.2f}")
    

def main():
    parser: ArgumentParser = argparse.ArgumentParser()
    _ = parser.add_argument("--file", required=True, type=str, help="Path to the dataset file")
    args: Namespace = parser.parse_args()
    print(f"Reading data from {args.file}")   # pyright: ignore[reportAny]

    # Split the data and store them in csv files
    data: pd.DataFrame = pd.read_csv(args.file)   # pyright: ignore[reportAny, reportUnknownMemberType]
    data_list: list[int] = data.index.to_list()
    train_set, val_set, test_set = splitDataThreeWay(data_list, pick_random=True, ratio_between_train_test=.8, ratio_between_val_test=.5)
    for name, dataset in [("train", train_set), ("val", val_set), ("test", test_set)]:
        df: pd.DataFrame = data.iloc[dataset]
        _ = df.to_csv(f"{name}_data.csv", index=False) 
        print(f"Saved {name} data to {name}_data.csv")

    analysis = analyzeData(data)
    printAnalysis(analysis)


if __name__ == "__main__":
    main()