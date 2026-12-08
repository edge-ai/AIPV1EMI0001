"""Select a packaged detector in the pipeline-local AI Processor copy.

Import this helper at module scope in ``callback.py`` and call it from
``initialize()`` with the private AIP directory and the chosen ``model_flavor``.
Ship this module and ``aip_utils/__init__.py`` through ``.include``.
The configuration filenames follow the bundle written by ``tools/flavors.py``.
"""
import json
import os
import re
import shutil
import tempfile


# Layout written by tools/flavors.py (tests/test_model_flavor.py keeps both in step)
MODEL_FLAVOR_OPTION = "model_flavor"
SELECTED_INFER_CONFIG = "config_infer_primary_detector.txt"
INFER_VARIANT = "config_infer_primary_detector_{id}.txt"
TRITON_VARIANT = "triton_{id}.pbtxt"
FLAVOR_ID = re.compile(r"[a-z0-9]+")
ENGINE_FILE = re.compile(r'^\s*default_model_filename\s*:\s*"([^"/]+)"', re.MULTILINE)


def _replace_file(source: str, target: str) -> None:
    """Copy source over target through a temporary file, so a reader never sees half a file.

    os.replace swaps the directory entry, so a symlink at the target is replaced, never written through."""
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".flavor-")
    os.close(handle)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    except BaseException:
        if os.path.lexists(temporary):
            os.unlink(temporary)
        raise


def _model_dir_of(aip_dir: str) -> str:
    """The primary model's directory, named by the manifest like MS3 does, so a renamed copy of the package works."""
    with open(os.path.join(aip_dir, "manifest.json"), encoding="utf-8") as stream:
        name = json.load(stream)["primary_processor"]["name"]
    if not isinstance(name, str) or not name or name != os.path.basename(name):
        raise ValueError(f"invalid primary_processor name in manifest.json: {name!r}")
    return os.path.join(aip_dir, "models", name)


def select_model_flavor(aip_dir: str, flavor: str) -> str:
    """Make the pipeline's private copy of the AI Processor run the given flavor.

    MS3 gives every pipeline its own copy of the AI Processor and reads the DeepStream and Triton
    configurations only after initialize() returns, so replacing the two files below is enough: the
    package carries one engine and one pair of configurations per flavor. Both configurations and
    the engine are validated before either file is replaced. Returns the engine filename."""
    if not isinstance(flavor, str) or not FLAVOR_ID.fullmatch(flavor):
        raise ValueError(f"invalid {MODEL_FLAVOR_OPTION} option: {flavor!r}")
    configs = os.path.join(aip_dir, "configs")
    model_dir = _model_dir_of(aip_dir)
    infer = os.path.join(configs, INFER_VARIANT.format(id=flavor))
    triton = os.path.join(configs, TRITON_VARIANT.format(id=flavor))
    for path in (infer, triton):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"flavor '{flavor}' is not packaged: missing {os.path.relpath(path, aip_dir)}")
    with open(triton, encoding="utf-8") as stream:
        declared = ENGINE_FILE.search(stream.read())
    if declared is None:
        raise ValueError(f"{os.path.relpath(triton, aip_dir)} does not name an engine (default_model_filename)")
    engine = os.path.join(model_dir, "1", declared.group(1))
    if not os.path.isfile(engine) or os.path.getsize(engine) == 0:
        raise FileNotFoundError(f"flavor '{flavor}' has no engine: {os.path.relpath(engine, aip_dir)} is missing or empty")
    _replace_file(infer, os.path.join(configs, SELECTED_INFER_CONFIG))
    _replace_file(triton, os.path.join(model_dir, "config.pbtxt"))
    return declared.group(1)
