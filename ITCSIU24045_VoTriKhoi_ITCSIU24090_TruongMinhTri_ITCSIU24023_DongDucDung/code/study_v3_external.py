"""Frozen Appliances-to-Gift Cards transfer sensitivity."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
from threadpoolctl import threadpool_limits

from config import load_config, utc_ms
from data_io import read_products, sha256_file, staged_output, write_json
from features import base_features, make_matrix
from preparation import group_to_sample, normalize_review
from revision_experiment import ROOT, csv_out, measure
from study_experiment import logistic
from study_model import Predictor
from study_transfer import bootstrap

GIFT_CARDS_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Gift_Cards.jsonl.gz"
GIFT_CARDS_SHA256 = "e03a258ebd7b1e2591b09862aab65d3dcde9c300744d800aa1fbaf374b7c2340"


def gift_cards_source(code):
    bundled = code / "data/raw/Gift_Cards.jsonl.gz"
    return bundled if bundled.exists() else code / "data/study_workspace/Gift_Cards.jsonl.gz"


def run(code, dest):
    prepared = code / "data/prepared"
    training = read_products(prepared / "products.csv.gz")
    appliances = {r.parent_asin for r in training}
    raw = gift_cards_source(code)
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        partial = raw.with_suffix(".pending")
        with urlopen(GIFT_CARDS_URL, timeout=90) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256_file(partial) != GIFT_CARDS_SHA256:
            raise ValueError("Gift Cards download differs from the evaluated release")
        partial.replace(raw)
    checksum = sha256_file(raw)
    if checksum != GIFT_CARDS_SHA256:
        raise ValueError("Gift Cards cache differs from the evaluated release")
    config = load_config(code / "config.appliances.json")
    options = (config["timestamp_field"], 1000 if config["timestamp_unit"]=="s" else 1,
               utc_ms(config["timestamp_min_utc"]), utc_ms(config["timestamp_max_exclusive_utc"]))
    products = defaultdict(dict)
    raw_rows = 0
    with gzip.open(raw, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            raw_rows += 1
            parsed = json.loads(line)
            event, _ = normalize_review(parsed, *options)
            if event is None or event[0] in appliances:
                continue
            parent, date, variant, reviewer, stars = event
            observation = {"parent_asin":parent,"timestamp":date,"asin":variant,"user_id":reviewer,"rating":stars,
                           "title":parsed.get("title"),"text":parsed.get("text"),"verified_purchase":parsed.get("verified_purchase")}
            products[parent].setdefault(event[1:], observation)
    predictor = Predictor(code/"models_text", "log_text")
    baseline = logistic(.5).fit(make_matrix(row.history for row in training), [row.label=="RISK" for row in training])
    ids, y, base, score = [], [], [], []
    for parent, reviews in sorted(products.items()):
        first = sorted(reviews)[:16]
        sample, _ = group_to_sample(parent, [(r[0],r[3]) for r in first],len(reviews))
        if sample is None:
            continue
        ids.append(parent)
        y.append(sample.label=="RISK")
        base.append(baseline.predict_proba([base_features(sample.history)])[0,1])
        score.append(predictor.predict([reviews[key] for key in first[:10]],"cost")["p_risk"])
    y, base, score, ids = np.asarray(y,dtype=int), np.asarray(base), np.asarray(score), np.asarray(ids)
    if np.unique(y).size != 2:
        raise ValueError("External cohort does not contain both classes")
    low, high = bootstrap(y,score,base)
    csv_out(dest/"metrics.csv", [{"model":name,**measure(y,p,ids)} for name,p in (("log_base",base),("log_text",score))])
    write_json(dest/"manifest.json", {"category":"Gift Cards","source":GIFT_CARDS_URL,"raw_sha256":checksum,
               "source_rows":raw_rows,"products":len(y),"risk":int(y.sum()),
               "delta_ap_ci":[low,high]})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with staged_output(args.out.resolve()) as stage, threadpool_limits(limits=2):
        run(ROOT,stage)
