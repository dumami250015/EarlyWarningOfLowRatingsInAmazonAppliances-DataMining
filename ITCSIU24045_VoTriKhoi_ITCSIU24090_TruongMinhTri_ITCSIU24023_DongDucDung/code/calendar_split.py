"""Run the separate calendar diagnostic without changing the primary CV."""
import argparse
from pathlib import Path

from config import load_config, utc_ms
from data_io import read_csv, read_products, staged_output, write_json, write_products
from evaluation import evaluate_split
from models import REGISTRY

ROOT = Path(__file__).resolve().parent


def calendar(products, dates, out, config, cutoff):
    samples = read_products(products)
    timeline = {}
    for line, row in read_csv(dates, ("parent_asin", "t10_ms", "t15_ms")):
        pid = row["parent_asin"]
        begin, end = int(row["t10_ms"]), int(row["t15_ms"])
        if pid in timeline or begin >= end:
            raise ValueError(f"{dates}:{line}: duplicate or unordered product timeline")
        timeline[pid] = begin, end
    if timeline.keys() != {sample.parent_asin for sample in samples}:
        raise ValueError("Product timelines do not match the labeled cohort")
    train, test = [], []
    boundary = utc_ms(cutoff)
    for sample in samples:
        t10, t15 = timeline[sample.parent_asin]
        if t10 != sample.history.timestamps_ms[-1]:
            raise ValueError(f"{sample.parent_asin}: t10 disagrees with history")
        if t15 < boundary:
            train.append(sample)
        elif t10 >= boundary:
            test.append(sample)
    with staged_output(out) as stage:
        train_path, test_path = stage / "train_calendar.csv.gz", stage / "test_calendar.csv.gz"
        write_products(train_path, train)
        write_products(test_path, test)
        evaluate_split(train_path, test_path, stage, config, list(REGISTRY.values()), "products")
        write_json(stage / "temporal_info.json", {"cutoff_utc": cutoff, "train_products": len(train),
                   "test_products": len(test), "crossing_products": len(samples) - len(train) - len(test)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--products", type=Path, default=ROOT / "data" / "prepared" / "products.csv.gz")
    cli.add_argument("--dates", type=Path, default=ROOT / "data" / "prepared" / "product_dates.csv")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=ROOT / "config.appliances.json")
    cli.add_argument("--cutoff", default="2021-01-01T00:00:00Z")
    inputs = cli.parse_args()
    calendar(inputs.products.resolve(), inputs.dates.resolve(), inputs.out.resolve(), load_config(inputs.config), inputs.cutoff)
    print(f"Published calendar diagnostic: {inputs.out}")
