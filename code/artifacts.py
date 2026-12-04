from math import isclose

from config import config_fingerprint, validate_config
from data_io import SCHEMA, LABELS, encode_history, path_component, product_digest, read_csv, read_history, read_json, read_products, sha256_file, write_csv, write_json
from evaluation import INNER_FIELDS, METRIC_FIELDS, environment, table_for, tune_models
from features import BASE_FEATURE_NAMES, extend_matrix, feature_names, history_matrix, write_arff
from models import REGISTRY, fit_model, load_model, read_arff, runtime, save_model, score_history
from prefixspan import SYMBOLS, mine_patterns, validate_patterns


def _read_run(path, products, config, specs, explicit_config):
    info_path = path / "run_info.json"
    info = read_json(info_path)
    if info.get("schema_version") != SCHEMA or info.get("mode") != "cv" or info.get("complete_cv") is not True:
        raise ValueError("The evaluation run must be a completed 10-fold CV")
    saved = validate_config(info["config"])
    if config_fingerprint(saved) != info["config_sha256"]:
        raise ValueError("The evaluation run has an inconsistent configuration digest")
    if explicit_config and config_fingerprint(config) != info["config_sha256"]:
        raise ValueError("Explicit configuration does not match the evaluation run")
    if product_digest(products, saved) != info["products_sha256"]:
        raise ValueError("Product table does not match the evaluation run")
    hashes = info["result_sha256"]
    if not {"metrics_by_fold.csv", "predictions.csv", "folds.csv", "summary.csv", "stage_times_by_fold.csv", "paired_deltas.csv"} <= hashes.keys():
        raise ValueError("The evaluation run is missing required result digests")
    for name, expected in hashes.items():
        if sha256_file(path_component(path, name)) != expected:
            raise ValueError(f"Changed evaluation artifact: {name}")
    registered = info["models"]
    if not registered or len(set(registered)) != len(registered) or any(name not in REGISTRY for name in registered):
        raise ValueError("Invalid model registry in evaluation run")
    wanted = specs or [REGISTRY[name] for name in registered]
    if any(spec.id not in registered for spec in wanted):
        raise ValueError("Selected model was not assessed in the supplied CV")
    rows = [(row["model"], int(row["fold_id"])) for _, row in read_csv(path / "metrics_by_fold.csv", METRIC_FIELDS)]
    expected = {(model, fold) for model in registered for fold in range(1, 11)}
    if set(rows) != expected or len(rows) != len(expected):
        raise ValueError("The evaluation run has incomplete or duplicate model-fold rows")
    policy = info["training_policy"]
    if policy not in {"fixed_v1", "shared_base_grid_v1"}:
        raise ValueError("Unrecognized training policy")
    if policy == "shared_base_grid_v1" and not {"inner_search.csv", "selected_params_by_fold.json"} <= hashes.keys():
        raise ValueError("The tuned evaluation run is missing its search artifacts")
    return saved, wanted, policy, sha256_file(info_path)


def train(products, out, config, specs=None, evaluation_run=None, explicit_config=False):
    policy, run_hash = "fixed_v1", None
    if evaluation_run:
        config, specs, policy, run_hash = _read_run(evaluation_run, products, config, specs, explicit_config)
    specs = specs or list(REGISTRY.values())
    digest = product_digest(products, config)
    samples = read_products(products)
    table = table_for(samples)
    if set(table.y) != {0, 1}:
        raise ValueError("Training data must contain both classes")
    effective = config
    if policy == "shared_base_grid_v1" and any(spec.family != "weka" for spec in specs):
        effective, rows, search = tune_models(table, specs, config, "final")
        write_csv(out / "final_inner_search.csv", INNER_FIELDS, rows)
        write_json(out / "final_selected_params.json", search)
    patterns, extended, patterns_hash = None, None, None
    if any(spec.sequence for spec in specs):
        patterns = mine_patterns(table.sequences, **effective["prefixspan"])
        validate_patterns(patterns)
        write_json(out / "patterns_final.json", patterns)
        patterns_hash = sha256_file(out / "patterns_final.json")
        extended = extend_matrix(table.base, table.sequences, patterns)
    checks, model_metadata = [], {}
    reps = [next(sample for sample in samples if sample.label == label) for label in LABELS]
    with runtime(specs, effective):
        for spec in specs:
            if spec.family == "weka":
                arff = out / "training_internal.arff"
                write_arff(arff, BASE_FEATURE_NAMES, table.base, table.y)
                x, _ = read_arff(arff, labels_required=True)
                arff.unlink()
            else:
                x = extended if spec.sequence else table.base
            model = fit_model(spec, x, table.y, effective)
            header = None
            if spec.family == "weka":
                from weka.core.dataset import Instances
                header = Instances.template_instances(x, capacity=0)
            check_rows = [(sample, history_matrix(sample.history, patterns if spec.sequence else None)) for sample in reps]
            original = [score_history(spec, model, header, matrix, effective) for _, matrix in check_rows]
            path = out / spec.filename
            save_model(spec, model, path, x)
            restored, stored_header = load_model(spec, path, effective)
            for (sample, matrix), before in zip(check_rows, original, strict=True):
                after = score_history(spec, restored, stored_header, matrix, effective)
                cutoff = effective["risk_threshold"]
                if not isclose(before, after, rel_tol=1e-6, abs_tol=1e-7) or (before >= cutoff) != (after >= cutoff):
                    raise RuntimeError(f"{spec.id}: prediction changed after save/load")
                checks.append({"model": spec.id, "input": encode_history(sample.parent_asin, sample.history),
                               "p_risk_before_save": before, "p_risk_after_load": after,
                               "predicted_label": LABELS[before >= cutoff]})
            model_metadata[spec.id] = {
                "id": spec.id, "algorithm": spec.family, "model_file": spec.filename,
                "model_sha256": sha256_file(path), "feature_names": feature_names(patterns if spec.sequence else None),
                "threshold": effective["risk_threshold"], "parameters": effective[spec.family],
                "patterns_file": "patterns_final.json" if spec.sequence else None,
                "patterns_sha256": patterns_hash if spec.sequence else None,
            }
        metadata = {
            "schema_version": SCHEMA, "product_schema_version": SCHEMA, "feature_schema_version": SCHEMA,
            "products_sha256": digest, "config_sha256": config_fingerprint(config), "training_policy": policy,
            "evaluation_run_sha256": run_hash, "environment": environment(specs), "history_count": 10,
            "timestamp_unit": "ms", "class_mapping": {"NORMAL": 0, "RISK": 1},
            "sequence_symbols": {str(key): value for key, value in SYMBOLS.items()}, "models": model_metadata,
        }
    write_json(out / "model_metadata.json", metadata)
    write_json(out / "model_verify.json", checks)
    return metadata


def predict(spec, root, input_path):
    metadata = read_json(root / "model_metadata.json")
    if (metadata["schema_version"], metadata["product_schema_version"], metadata["feature_schema_version"]) != (SCHEMA,) * 3:
        raise ValueError("Unrecognized model schema")
    if metadata["history_count"] != 10 or metadata["timestamp_unit"] != "ms" or metadata["class_mapping"] != {"NORMAL": 0, "RISK": 1}:
        raise ValueError("Invalid persisted input schema")
    if metadata["sequence_symbols"] != {str(key): value for key, value in SYMBOLS.items()}:
        raise ValueError("Invalid persisted sequence alphabet")
    details = metadata["models"].get(spec.id)
    if not details or details["id"] != spec.id or details["algorithm"] != spec.family:
        raise ValueError(f"Model {spec.id} is absent or disagrees with metadata")
    if details["model_file"] != spec.filename:
        raise ValueError("Model file name disagrees with the model registry")
    path = path_component(root, details["model_file"])
    if sha256_file(path) != details["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    patterns = None
    if spec.sequence:
        pattern_path = path_component(root, details["patterns_file"])
        if sha256_file(pattern_path) != details["patterns_sha256"]:
            raise ValueError("PrefixSpan checksum mismatch")
        patterns = validate_patterns(read_json(pattern_path))
    if tuple(details["feature_names"]) != feature_names(patterns):
        raise ValueError("Model feature schema mismatch")
    threshold = details["threshold"]
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("Invalid persisted risk threshold")
    pid, history = read_history(input_path)
    config = {spec.family: details["parameters"]}
    with runtime([spec], config):
        model, header = load_model(spec, path, config)
        score = score_history(spec, model, header, history_matrix(history, patterns), config)
    return {"parent_asin": pid, "model": spec.id, "p_risk": score, "threshold": threshold,
            "predicted_label": LABELS[score >= threshold]}
