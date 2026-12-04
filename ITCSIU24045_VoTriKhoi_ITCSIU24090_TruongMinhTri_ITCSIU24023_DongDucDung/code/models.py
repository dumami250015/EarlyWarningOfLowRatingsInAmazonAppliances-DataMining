from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import subprocess

import numpy as np

from data_io import LABELS
from features import BASE_FEATURE_NAMES, write_arff


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    sequence: bool
    filename: str


REGISTRY = {spec.id: spec for spec in (
    ModelSpec("j48", "weka", False, "DECISIONTREE.model"),
    ModelSpec("catboost", "catboost", False, "CATBOOST.cbm"),
    ModelSpec("catboost_prefixspan", "catboost", True, "CATBOOST_PREFIXSPAN.cbm"),
    ModelSpec("xgboost", "xgboost", False, "XGBOOST.ubj"),
    ModelSpec("xgboost_prefixspan", "xgboost", True, "XGBOOST_PREFIXSPAN.ubj"),
)}


def _ensure_java():
    import jpype

    try:
        jpype.getDefaultJVMPath()
    except jpype.JVMNotFoundException:
        try:
            settings = subprocess.run(["java", "-XshowSettings:properties", "-version"],
                                      capture_output=True, text=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("Weka needs a compatible JDK. Set JAVA_HOME to its installation directory.") from error
        match = re.search(r"^\s*java\.home\s*=\s*(.+?)\s*$", settings.stderr, re.MULTILINE)
        if match is None:
            raise RuntimeError("The Java launcher did not report java.home. Set JAVA_HOME before running Weka.")
        os.environ["JAVA_HOME"] = match.group(1)
        jpype.getDefaultJVMPath()


@contextmanager
def runtime(specs, config):
    if all(spec.family != "weka" for spec in specs):
        yield
        return
    import weka.core.jvm as jvm
    from jpype import JClass

    _ensure_java()
    jvm.start(packages=False, max_heap_size=config["weka"]["max_heap_size"])
    try:
        system = JClass("java.lang.System")
        system.setOut(system.err)
        yield
    finally:
        jvm.stop()


def _equal_headers(train, test):
    error = train.equal_headers(test)
    if error is not None:
        raise ValueError(f"ARFF header mismatch: {error}")


def read_arff(path, *, labels_required):
    from weka.core.converters import Loader

    loader = Loader(classname="weka.core.converters.ArffLoader")
    try:
        data = loader.load_file(str(path), class_index="last")
    except Exception as error:
        raise ValueError(f"{path}: invalid ARFF: {error}") from error
    attributes = [data.attribute(i) for i in range(data.num_attributes)]
    actual_names = tuple(attribute.name for attribute in attributes)
    if actual_names != BASE_FEATURE_NAMES + ("class",):
        raise ValueError(f"{path}: ARFF has unexpected attribute names/order")
    if not all(attribute.is_numeric and not attribute.is_date for attribute in attributes[:-1]):
        raise ValueError(f"{path}: all six initial attributes must be numeric")
    if not attributes[-1].is_nominal or tuple(attributes[-1].values) != LABELS:
        raise ValueError(f"{path}: class must be {{NORMAL,RISK}}")
    if not data.num_instances:
        raise ValueError(f"{path}: no ARFF rows")
    truth = []
    for index, row in enumerate(data, 1):
        if not all(np.isfinite(row.get_value(column)) for column in range(6)):
            raise ValueError(f"{path}: nonfinite/missing numeric value in row {index}")
        label = row.get_value(6)
        if labels_required and label not in (0, 1):
            raise ValueError(f"{path}: missing class in row {index}")
        if labels_required:
            truth.append(int(label))
    return data, np.asarray(truth, dtype=int)


def fit_model(spec, inputs, labels, config):
    if set(labels) != {0, 1}:
        raise ValueError(f"{spec.id}: training data must contain both classes")
    if spec.family == "weka":
        from weka.classifiers import Classifier

        model = Classifier(classname="weka.classifiers.trees.J48")
        model.build_classifier(inputs)
        return model
    if spec.family == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(**config["catboost"])
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier(**config["xgboost"])
    model.fit(inputs, labels)
    return model


def score_risk(spec, model, inputs, config):
    if spec.family == "weka":
        n_rows = inputs.num_instances
        scores = []
        for row in inputs:
            row.set_missing(row.class_index)
            dist = np.asarray(model.distribution_for_instance(row), dtype=float)
            if dist.shape != (2,) or not np.isfinite(dist).all() or np.any((dist < 0) | (dist > 1)) or not np.isclose(dist.sum(), 1):
                raise RuntimeError(f"{spec.id}: invalid class distribution")
            scores.append(float(dist[1]))
        scores = np.asarray(scores, dtype=float)
    else:
        n_rows = len(inputs)
        classes = list(model.classes_)
        if len(classes) != 2 or set(classes) != {0, 1}:
            raise RuntimeError(f"{spec.id}: expected classes 0 and 1")
        options = {"thread_count": config["catboost"]["thread_count"]} if spec.family == "catboost" else {}
        scores = model.predict_proba(inputs, **options)[:, classes.index(1)]
    if scores.shape != (n_rows,) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise RuntimeError(f"{spec.id}: invalid RISK scores")
    return scores


def save_model(spec, model, path, training_input):
    if spec.family == "weka":
        from weka.core.dataset import Instances

        header = Instances.template_instances(training_input, capacity=0)
        _equal_headers(training_input, header)
        if header.num_instances:
            raise RuntimeError("Expected an empty Weka schema")
        model.serialize(str(path), header=header)
    elif spec.family == "catboost":
        model.save_model(str(path), format="cbm")
    else:
        model.save_model(str(path))


def load_model(spec, path, config):
    if spec.family == "weka":
        from weka.classifiers import Classifier

        model, header = Classifier.deserialize(str(path))
        if header is None or header.num_instances:
            raise ValueError("Missing or invalid stored Weka header")
        return model, header
    if spec.family == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(str(path))
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(str(path))
        model.set_params(device="cpu", n_jobs=config["xgboost"]["n_jobs"])
    return model, None


def score_history(spec, model, header, matrix, config):
    if spec.family != "weka":
        # CatBoost resets n_features_in_ on native load, but restores feature names.
        count = len(model.feature_names_) if spec.family == "catboost" else model.n_features_in_
        if matrix.shape[1] != count:
            raise ValueError(f"{spec.id}: wrong number of input columns")
        return float(score_risk(spec, model, matrix, config)[0])
    with TemporaryDirectory() as temporary:
        arff = Path(temporary) / "history.arff"
        write_arff(arff, BASE_FEATURE_NAMES, matrix)
        data, _ = read_arff(arff, labels_required=False)
        _equal_headers(header, data)
        return float(score_risk(spec, model, data, config)[0])
