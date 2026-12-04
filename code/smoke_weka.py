from pathlib import Path
from tempfile import TemporaryDirectory
from models import _ensure_java

import weka.core.jvm as jvm
from weka.classifiers import Classifier
from weka.core.converters import Loader

arff = """@RELATION smoke
@ATTRIBUTE mean_rating NUMERIC
@ATTRIBUTE class {NORMAL,RISK}
@DATA
5.0,NORMAL
4.8,NORMAL
4.6,NORMAL
2.0,RISK
2.2,RISK
2.4,RISK
"""

_ensure_java()
jvm.start(packages=False, max_heap_size="512m")
try:
    with TemporaryDirectory() as folder:
        data_path = Path(folder) / "smoke.arff"
        model_path = Path(folder) / "DECISIONTREE.model"
        data_path.write_text(arff, encoding="ascii")
        loader = Loader(classname="weka.core.converters.ArffLoader")
        data = loader.load_file(str(data_path), class_index="last")

        j48 = Classifier(classname="weka.classifiers.trees.J48")
        j48.build_classifier(data)
        probabilities = [float(value) for value in j48.distribution_for_instance(data.get_instance(0))]
        j48.serialize(str(model_path), header=data)
        restored, _ = Classifier.deserialize(str(model_path))
        restored_probabilities = [float(value) for value in restored.distribution_for_instance(data.get_instance(0))]

        assert len(probabilities) == 2
        assert abs(sum(probabilities) - 1) < 1e-9
        assert probabilities == restored_probabilities
        assert model_path.stat().st_size > 0
        print("Weka J48: load ARFF, fit, predict, save and reload OK")
finally:
    jvm.stop()
