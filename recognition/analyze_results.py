from pathlib import Path
import pandas as pd


LBPH_CSV = Path("data/lbph_speed_results.csv")
DEEPFACE_CSV = Path("data/deepface_speed_results.csv")


def inspect_csv(path: Path, name: str):
    if not path.exists():
        print(f"{name} file not found: {path}")
        return None

    df = pd.read_csv(path)
    print(f"\n=== {name} CSV INFO ===")
    print(f"Path: {path}")
    print(f"Columns: {df.columns.tolist()}")
    print(df.head().to_string())
    return df


def analyze_lbph(df: pd.DataFrame):
    print("\n=== PER-IDENTITY ANALYSIS: LBPH ===")
    summary = (
        df.groupby("true_label", as_index=False)
        .agg(
            correct=("correct", "sum"),
            total=("correct", "count")
        )
    )
    summary["accuracy"] = summary["correct"] / summary["total"]

    for _, row in summary.iterrows():
        print(
            f"{row['true_label']}: "
            f"{int(row['correct'])}/{int(row['total'])} = {row['accuracy']:.4f}"
        )

    print("\n=== TOP CONFUSIONS: LBPH ===")
    wrong_df = df[df["true_label"] != df["predicted_label"]].copy()

    if wrong_df.empty:
        print("No confusions found.")
    else:
        confusions = (
            wrong_df.groupby(["true_label", "predicted_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("count", ascending=False)
        )
        for _, row in confusions.head(10).iterrows():
            print(f"{row['true_label']} -> {row['predicted_label']}: {row['count']}")

    print("\n=== FAILURE-CASE SUMMARY: LBPH ===")
    print(f"Wrong predictions: {len(wrong_df)}")
    if not wrong_df.empty:
        print(wrong_df[[
            "image_path", "true_label", "predicted_label", "confidence", "elapsed_seconds"
        ]].head(10).to_string(index=False))

    print("\n=== SPEED SUMMARY: LBPH ===")
    print(f"Total images: {len(df)}")
    print(f"Correct: {int(df['correct'].sum())}")
    print(f"Accuracy: {df['correct'].mean():.4f}")
    print(f"Average time/image: {df['elapsed_seconds'].mean():.6f} s")
    print(f"Min time/image: {df['elapsed_seconds'].min():.6f} s")
    print(f"Max time/image: {df['elapsed_seconds'].max():.6f} s")


def analyze_deepface(df: pd.DataFrame):
    print("\n=== DEEPFACE RAW STATUS COUNTS ===")
    if "status" in df.columns:
        print(df["status"].value_counts(dropna=False).to_string())
    else:
        print("No 'status' column found.")

    valid_df = df.copy()
    if "status" in valid_df.columns:
        valid_df = valid_df[valid_df["status"].isin(["recognized", "unknown"])].copy()

    if "true_label" not in valid_df.columns or "predicted_label" not in valid_df.columns:
        print("\nDeepFace CSV does not contain expected columns 'true_label' and 'predicted_label'.")
        print("Please send the DeepFace columns output.")
        return

    valid_df["correct"] = (valid_df["true_label"] == valid_df["predicted_label"]).astype(int)

    print("\n=== PER-IDENTITY ANALYSIS: DEEPFACE ===")
    summary = (
        valid_df.groupby("true_label", as_index=False)
        .agg(
            correct=("correct", "sum"),
            total=("correct", "count")
        )
    )
    summary["accuracy"] = summary["correct"] / summary["total"]

    for _, row in summary.iterrows():
        print(
            f"{row['true_label']}: "
            f"{int(row['correct'])}/{int(row['total'])} = {row['accuracy']:.4f}"
        )

    print("\n=== TOP CONFUSIONS: DEEPFACE ===")
    wrong_df = valid_df[valid_df["true_label"] != valid_df["predicted_label"]].copy()

    if wrong_df.empty:
        print("No confusions found.")
    else:
        confusions = (
            wrong_df.groupby(["true_label", "predicted_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("count", ascending=False)
        )
        for _, row in confusions.head(10).iterrows():
            print(f"{row['true_label']} -> {row['predicted_label']}: {row['count']}")

    print("\n=== FAILURE-CASE SUMMARY: DEEPFACE ===")
    if "status" in df.columns:
        print("Status counts:")
        print(df["status"].value_counts(dropna=False).to_string())

    if "status" in df.columns and "blur_score" in df.columns:
        blurred = df[df["status"] == "skipped_blur"]
        print(f"Skipped blurry images: {len(blurred)}")

    print(f"Wrong predictions in evaluated images: {len(wrong_df)}")
    if not wrong_df.empty:
        cols = [c for c in [
            "image_path", "true_label", "predicted_label",
            "distance", "blur_score", "elapsed_seconds", "status"
        ] if c in wrong_df.columns]
        print(wrong_df[cols].head(10).to_string(index=False))

    print("\n=== SPEED SUMMARY: DEEPFACE ===")
    print(f"Evaluated images: {len(valid_df)}")
    print(f"Correct: {int(valid_df['correct'].sum())}")
    print(f"Accuracy: {valid_df['correct'].mean():.4f}")
    if "elapsed_seconds" in valid_df.columns and len(valid_df) > 0:
        print(f"Average time/image: {valid_df['elapsed_seconds'].mean():.6f} s")
        print(f"Min time/image: {valid_df['elapsed_seconds'].min():.6f} s")
        print(f"Max time/image: {valid_df['elapsed_seconds'].max():.6f} s")


def main():
    lbph_df = inspect_csv(LBPH_CSV, "LBPH")
    if lbph_df is not None:
        analyze_lbph(lbph_df)

    deepface_df = inspect_csv(DEEPFACE_CSV, "DeepFace")
    if deepface_df is not None:
        analyze_deepface(deepface_df)


if __name__ == "__main__":
    main()