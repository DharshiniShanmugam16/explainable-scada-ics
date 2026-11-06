import csv
import os

RAW_DATA_PATH = os.path.join("data", "raw", "gas_pipeline.csv")

COLUMN_MAP = {
    "timestamp": "time",
    "pressure": "pressure",
    "flow_rate": "flow_rate",
    "temperature": "temperature",
    "valve_status": "command",
    "target": "label",
    "event_type": "attack_type",
}


def load_dataset(filepath=RAW_DATA_PATH):
    """Loads the raw dataset and renames columns to the expected schema."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. Please create the data/raw/ directory and place the CSV there."
        )

    with open(filepath, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames or []
        missing_cols = [col for col in COLUMN_MAP if col not in fieldnames]
        if missing_cols:
            raise KeyError(f"The following required columns were not found in the raw CSV: {missing_cols}")

        rows = []
        for row in reader:
            mapped = {}
            for raw_col, target_col in COLUMN_MAP.items():
                if raw_col in row:
                    mapped[target_col] = row[raw_col]
            rows.append(mapped)

    if not rows:
        raise ValueError(f"No rows found in {filepath}")
    return rows


def summarize(rows):
    """Prints sanity checks: row counts, labels, and sensor ranges."""
    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"Total Rows: {len(rows):,}\n")

    labels = [row.get("label") for row in rows]
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    print("--- Label Counts (Normal vs. Attack) ---")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    print()

    attack_counts = {}
    for row in rows:
        label = row.get("attack_type")
        attack_counts[label] = attack_counts.get(label, 0) + 1
    print("--- Attack Type Counts ---")
    for event, count in sorted(attack_counts.items()):
        print(f"{event}: {count}")
    print()

    print("--- Sensor Ranges ---")
    sensors = ["pressure", "flow_rate", "temperature"]
    for sensor in sensors:
        values = []
        for row in rows:
            try:
                values.append(float(row.get(sensor, 0)))
            except (TypeError, ValueError):
                continue
        if values:
            s_min = min(values)
            s_max = max(values)
            print(f"{sensor.capitalize()}: Min = {s_min:.2f} | Max = {s_max:.2f}")
        else:
            print(f"{sensor.capitalize()}: NOT FOUND IN DATA")
    print("=" * 50)


if __name__ == "__main__":
    print("Loading raw data and mapping columns...")
    try:
        mapped_rows = load_dataset()
        summarize(mapped_rows)
    except Exception as e:
        print(f"ERROR: {e}")