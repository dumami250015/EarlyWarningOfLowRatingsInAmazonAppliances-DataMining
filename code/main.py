import argparse
import json
import sys
from pathlib import Path

from config import load_config
from data_io import staged_output


def _path(value):
    return Path(value).expanduser().resolve()


def _require_file(path):
    if not path.is_file():
        raise ValueError(f"File does not exist: {path}")


def _parser():
    parser = argparse.ArgumentParser(description="Amazon Appliances review risk, IT160IU")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "evaluate", "evaluate-split", "train", "predict"):
        cli = commands.add_parser(name)
        if name != "predict":
            cli.add_argument("--out", type=_path, required=True)
            cli.add_argument("--config", type=_path)
        if name in ("evaluate", "evaluate-split", "train"):
            cli.add_argument("--models", nargs="+", metavar="ID")
        if name in ("evaluate", "train"):
            cli.add_argument("--products", type=_path, required=True)
        if name == "prepare":
            cli.add_argument("--raw", type=_path, required=True)
            cli.add_argument("--source-url")
        elif name == "evaluate":
            cli.add_argument("--fold", choices=range(1, 11), type=int)
            cli.add_argument("--folds-file", type=_path)
            cli.add_argument("--tune", action="store_true")
        elif name == "evaluate-split":
            cli.add_argument("--train", type=_path, required=True)
            cli.add_argument("--test", type=_path, required=True)
            cli.add_argument("--input-format", choices=("products", "arff"), default="products")
        elif name == "train":
            cli.add_argument("--evaluation-run", type=_path)
        else:
            cli.add_argument("--model", required=True)
            cli.add_argument("--model-dir", type=_path, required=True)
            cli.add_argument("--input", type=_path, required=True)
    return parser


def _specs(requested, default=True):
    from models import REGISTRY

    if not requested:
        return list(REGISTRY.values()) if default else None
    if len(requested) != len(set(requested)) or any(name not in REGISTRY for name in requested):
        raise ValueError(f"Unknown or repeated model ID. Choices: {', '.join(REGISTRY)}")
    return [REGISTRY[name] for name in requested]


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "predict":
            from artifacts import predict
            _require_file(args.input)
            _require_file(args.model_dir / "model_metadata.json")
            result = predict(_specs([args.model])[0], args.model_dir, args.input)
            print(json.dumps(result, ensure_ascii=True, allow_nan=False))
            return 0
        if args.config is not None:
            _require_file(args.config)
        config = load_config(args.config)
        with staged_output(args.out) as out:
            if args.command == "prepare":
                from preparation import prepare
                _require_file(args.raw)
                profile = prepare(args.raw, out, config, args.source_url)
                print(f"Prepared {profile['products_used']} products ({profile['risk_count']} RISK)", flush=True)
            elif args.command == "evaluate":
                from evaluation import evaluate
                _require_file(args.products)
                if args.folds_file:
                    _require_file(args.folds_file)
                evaluate(args.products, out, config, _specs(args.models),
                         fold=args.fold, folds_file=args.folds_file, tune=args.tune)
            elif args.command == "evaluate-split":
                from evaluation import evaluate_split
                _require_file(args.train)
                _require_file(args.test)
                models = _specs(args.models or (["j48"] if args.input_format == "arff" else None))
                if args.input_format == "arff":
                    if [model.id for model in models] != ["j48"] or any(path.suffix.lower() != ".arff" for path in (args.train, args.test)):
                        raise ValueError("ARFF mode requires two .arff files and only J48")
                evaluate_split(args.train, args.test, out, config, models, args.input_format)
            else:
                from artifacts import train
                _require_file(args.products)
                if args.evaluation_run:
                    _require_file(args.evaluation_run / "run_info.json")
                train(args.products, out, config, _specs(args.models, default=False),
                      args.evaluation_run, explicit_config=args.config is not None)
        print(f"Published {args.out}")
        return 0
    except (ValueError, KeyError, TypeError, UnicodeError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"{args.command}: interrupted", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{args.command}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
