#!/usr/bin/env python3
"""Bundle every YOLO flavor in this AI Processor and choose the default one.

The package ships the engine and configuration of every flavor under flavors/<id>/. A pipeline picks
one at run time with the `model_flavor` option (options.json, applied by callback.py). The option's
default is the flavor this checkout calls "active"; `use` sets it.

    python3 tools/flavors.py list                  # flavors and which one is the default
    python3 tools/flavors.py use yolo26            # make yolo26 the default flavor
    python3 tools/flavors.py check                 # fail if the repository files do not match the default flavor
    python3 tools/flavors.py active                # print the id of the default flavor
    python3 tools/flavors.py ids                   # print every flavor id, one per line
    python3 tools/flavors.py get yolo26 engine     # print one field of flavor.json (used by shell scripts)

`use` rewrites these files from flavors/<id>/:

    options.json                           model_flavor option: allowed values and default
    manifest.json, store.json              name, description, license and model of the bundle
    configs/config_infer_primary_detector_<id>.txt   every flavor's DeepStream nvinferserver configuration
    configs/triton_<id>.pbtxt              every flavor's Triton model configuration
    configs/config_infer_primary_detector.txt        the manifest config_plan: a copy of the default flavor's
    models/AIPV1EMI0001_Yolo_Detector/config.pbtxt   the Triton model configuration: a copy of the default flavor's
    LICENSE.weights                        licence texts of the packaged weights

The helper in aip_utils/model_flavor.py replaces the inference and Triton configuration copies
inside the pipeline's private AI Processor when another flavor is selected. The generated copies
are git-ignored so each setting has a single source in flavors/<id>/.
bin/build.sh runs `use` before every build. The committed options.json,
manifest.json, store.json and LICENSE.weights stay in git because they describe the published AI Processor.
"""
import argparse
import json
import re
import sys
from pathlib import Path

MODEL_DIR = "models/AIPV1EMI0001_Yolo_Detector"
DEFAULT_INFER_CONFIG = "config_infer_primary_detector.txt"
# Per-flavor names, mirrored by aip_utils/model_flavor.py (tests/test_model_flavor.py keeps both in step)
INFER_VARIANT = "config_infer_primary_detector_{id}.txt"
TRITON_VARIANT = "triton_{id}.pbtxt"
GENERATED_CONFIGS = re.compile(r"config_infer_primary_detector_[a-z0-9]+\.txt|triton_[a-z0-9]+\.pbtxt")
BUNDLE_NAME = "YOLO detector"
OPTION = "model_flavor"
EXPORT_DIR = "tmp/export"
CANDIDATES = 25200
COCO_CLASSES = 80
# Raw (pre-NMS) outputs per batch item, used by the benchmark and accuracy tools:
#   efficientnms  YOLOv7 graph without its EfficientNMS_TRT node: every anchor with its box and class scores
#   end2end       YOLOv10 / YOLO26 graph as exported: 300 rows of x1, y1, x2, y2, score, class
RAW_OUTPUTS = {
    "efficientnms": {"raw_boxes": (CANDIDATES, 4), "raw_scores": (CANDIDATES, COCO_CLASSES)},
    "end2end": {"output0": (300, 6)},
}
FAMILIES = set(RAW_OUTPUTS)


class FlavorError(Exception):
    pass


def default_root():
    return Path(__file__).resolve().parent.parent


def flavor_ids(root):
    flavors = Path(root) / "flavors"
    return sorted(path.parent.name for path in flavors.glob("*/flavor.json"))


def load(root, flavor_id):
    path = Path(root) / "flavors" / flavor_id / "flavor.json"
    if not path.is_file():
        raise FlavorError(f"unknown flavor '{flavor_id}'; available: {', '.join(flavor_ids(root)) or 'none'}")
    flavor = json.loads(path.read_text())
    if flavor.get("id") != flavor_id:
        raise FlavorError(f"{path}: id must be '{flavor_id}'")
    if flavor.get("family") not in FAMILIES:
        raise FlavorError(f"{path}: family must be one of {sorted(FAMILIES)}")
    if flavor.get("infer_config") != INFER_VARIANT.format(id=flavor_id):
        raise FlavorError(f"{path}: infer_config must be '{INFER_VARIANT.format(id=flavor_id)}'")
    return flavor


def onnx_path(root, flavor):
    """Where tools/export_model.py writes the flavor's ONNX graph (git-ignored)."""
    return Path(root) / EXPORT_DIR / flavor["id"] / flavor["onnx"]


def read_json(path):
    return json.loads(Path(path).read_text())


def dump_json(data, like=None):
    text = json.dumps(data, indent=4, ensure_ascii=False)
    return text + "\n" if like is None or like.endswith("\n") else text


def all_flavors(root):
    return [load(root, flavor_id) for flavor_id in flavor_ids(root)]


def weights_licenses(flavors):
    """SPDX identifiers of the weights, without the Apache-2.0 of this AI Processor's own code."""
    found = {part for flavor in flavors for part in flavor["license"].split(" AND ") if part != "Apache-2.0"}
    return sorted(found)


def render_manifest(manifest, flavors):
    manifest = json.loads(json.dumps(manifest))
    names = [flavor["display_name"] for flavor in flavors]
    manifest["name"] = BUNDLE_NAME
    manifest["description"] = f"General YOLO object detector (car, person, truck): {', '.join(names)}"
    manifest["license"] = " AND ".join(["Apache-2.0"] + weights_licenses(flavors))
    manifest["primary_processor"]["model"] = " / ".join(names)
    manifest["primary_processor"]["config_plan"] = DEFAULT_INFER_CONFIG
    return manifest


def render_store(store, flavors):
    store = json.loads(json.dumps(store))
    names = [flavor["display_name"] for flavor in flavors]
    store["name"] = BUNDLE_NAME
    store["description"] = f"General YOLO object detector (car, person, truck): {', '.join(names)}"
    return store


def render_options(options, flavors, default):
    options = json.loads(json.dumps(options))
    choices = ", ".join(f"{flavor['id']} ({flavor['display_name']})" for flavor in flavors)
    options[OPTION] = {
        "value_type": "literal",
        "default": default["id"],
        "allowed_values": [flavor["id"] for flavor in flavors],
        "description": f"YOLO detector this pipeline runs: {choices}",
    }
    return options


def render_license(root, flavors):
    """One LICENSE.weights covering every packaged weights file: a summary, then each licence text once."""
    root = Path(root)
    lines = ["This AI Processor packages the weights of several detectors, each under its own licence:", ""]
    for flavor in flavors:
        extra = [part for part in flavor["license"].split(" AND ") if part != "Apache-2.0"]
        lines.append(f"  {flavor['display_name']:<12} {' AND '.join(extra)}")
    lines += ["", "The full text of each licence follows.", ""]
    seen = set()
    for flavor in sorted(flavors, key=lambda item: item["weights_license"]):
        path = root / flavor["weights_license"]
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file():
            raise FlavorError(f"missing flavor source: {flavor['weights_license']}")
        lines += ["=" * 78, "", path.read_text().rstrip("\n"), ""]
    return "\n".join(lines)


def default_flavor_id(root):
    """Default of the model_flavor option, or None when options.json does not name a known flavor."""
    path = Path(root) / "options.json"
    if not path.is_file():
        return None
    default = read_json(path).get(OPTION, {}).get("default")
    return default if default in flavor_ids(root) else None


def active_id(root):
    """Flavor selected by default when a pipeline does not choose one, or None."""
    return default_flavor_id(root)


def targets(root, flavors, default):
    """Repository path -> expected bytes of every generated file."""
    root = Path(root)

    def source(flavor, name):
        path = root / "flavors" / flavor["id"] / name
        if not path.is_file():
            raise FlavorError(f"missing flavor source: {path.relative_to(root)}")
        return path.read_bytes()

    expected = {}
    for flavor in flavors:
        expected[f"configs/{flavor['infer_config']}"] = source(flavor, flavor["infer_config"])
        expected[f"configs/{TRITON_VARIANT.format(id=flavor['id'])}"] = source(flavor, "config.pbtxt")
    expected[f"configs/{DEFAULT_INFER_CONFIG}"] = source(default, default["infer_config"])
    expected[f"{MODEL_DIR}/config.pbtxt"] = source(default, "config.pbtxt")
    expected["LICENSE.weights"] = render_license(root, flavors).encode()
    return expected


def stale_configs(root, flavors):
    keep = {INFER_VARIANT.format(id=flavor["id"]) for flavor in flavors}
    keep |= {TRITON_VARIANT.format(id=flavor["id"]) for flavor in flavors}
    configs = Path(root) / "configs"
    return sorted(path.name for path in configs.iterdir()
                  if GENERATED_CONFIGS.fullmatch(path.name) and path.name not in keep)


def rendered_json(root, flavors, default):
    """Committed JSON file -> the content `use` gives it."""
    root = Path(root)
    options = root / "options.json"
    return {
        "options.json": render_options(read_json(options) if options.is_file() else {}, flavors, default),
        "manifest.json": render_manifest(read_json(root / "manifest.json"), flavors),
        "store.json": render_store(read_json(root / "store.json"), flavors),
    }


def differences(root, default):
    """List what differs between the repository and a bundle whose default flavor is `default`."""
    root = Path(root)
    flavors = all_flavors(root)
    problems = []
    for relative, expected in targets(root, flavors, default).items():
        target = root / relative
        if not target.is_file() or target.read_bytes() != expected:
            problems.append(f"{relative} does not match flavors/")
    for name, expected in rendered_json(root, flavors, default).items():
        path = root / name
        if not path.is_file() or read_json(path) != expected:
            problems.append(f"{name} does not describe this bundle")
    problems += [f"stale configs/{name}" for name in stale_configs(root, flavors)]
    return problems


def use(root, flavor_id):
    """Make `flavor_id` the default flavor and regenerate every bundled copy."""
    root = Path(root)
    flavors = all_flavors(root)
    default = load(root, flavor_id)
    for relative, content in targets(root, flavors, default).items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(content)
    for name in stale_configs(root, flavors):
        (root / "configs" / name).unlink()
    for name, content in rendered_json(root, flavors, default).items():
        path = root / name
        path.write_text(dump_json(content, like=path.read_text() if path.is_file() else None))
    return default


def check(root):
    root = Path(root)
    flavor_id = active_id(root)
    if flavor_id is None:
        raise FlavorError("options.json model_flavor default does not name any flavor")
    problems = differences(root, load(root, flavor_id))
    if problems:
        raise FlavorError(f"repository does not match the default flavor '{flavor_id}': " + "; ".join(problems))
    return flavor_id


def get(flavor, dotted):
    value = flavor
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise FlavorError(f"no field '{dotted}' in flavor {flavor['id']}")
        value = value[part]
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=str(default_root()), help="AIP source folder (default: this repository)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list flavors and show the default one")
    use_parser = commands.add_parser("use", help="make a flavor the default of the model_flavor option")
    use_parser.add_argument("flavor")
    commands.add_parser("check", help="verify the repository matches the default flavor")
    commands.add_parser("active", help="print the id of the default flavor")
    commands.add_parser("ids", help="print every flavor id")
    get_parser = commands.add_parser("get", help="print one flavor.json field")
    get_parser.add_argument("flavor")
    get_parser.add_argument("field", help="dotted path, e.g. engine or weights.url")
    args = parser.parse_args(argv)
    root = Path(args.root)
    try:
        if args.command == "list":
            active = active_id(root)
            for flavor_id in flavor_ids(root):
                flavor = load(root, flavor_id)
                print(f"{'*' if flavor_id == active else ' '} {flavor_id:<8} {flavor['display_name']:<12} "
                      f"{flavor['family']}")
        elif args.command == "use":
            flavor = use(root, args.flavor)
            print(f"Default flavor: {flavor['id']} ({flavor['display_name']})")
        elif args.command == "check":
            print(f"OK: repository matches the default flavor '{check(root)}'")
        elif args.command == "active":
            active = active_id(root)
            if active is None:
                raise FlavorError("options.json model_flavor default does not name any flavor")
            print(active)
        elif args.command == "ids":
            print("\n".join(flavor_ids(root)))
        else:
            value = get(load(root, args.flavor), args.field)
            print(value if isinstance(value, str) else json.dumps(value))
    except FlavorError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
