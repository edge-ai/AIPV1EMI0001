"""Shared notebook setup and checks; model export/build commands stay in the lessons."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import flavors

ROOT = Path(__file__).resolve().parents[1]
ENV_HELP = (
    "Select an AIP tutorial kernel in Jupyter (Kernel > Change Kernel), restart it, "
    "and run from the first cell. Updating the checkout does not switch an open notebook's kernel. "
    "If no compatible kernel is installed, create one from an App-Builder terminal with: "
    "python3 tools/notebook_helpers.py environment ~/.venvs/aip-tutorial. "
    "Do not downgrade the station's global NumPy or replace its NVIDIA GPU packages."
)


def use_kernel_python():
    """Keep %%bash Python and pip commands on the notebook kernel's interpreter."""
    os.environ["PYTHON"] = sys.executable
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]


def setup(flavor_id, workspace_mib=1024, cleanup=False):
    flavor = flavors.load(Path.cwd(), flavor_id)
    manifest = json.loads(Path("manifest.json").read_text())
    aip_id = manifest["unique_id"]
    model_dir = f"models/{manifest['primary_processor']['name']}"
    use_kernel_python()
    os.environ.update(
        AIP_ID=aip_id, FLAVOR=flavor_id, WORKSPACE_MIB=str(workspace_mib), MODEL_DIR=model_dir,
        ENGINE=f"{model_dir}/1/{flavor['engine']}",
        TRTEXEC=os.environ.get("TRTEXEC_BIN", "/usr/src/tensorrt/bin/trtexec"),
        MS3=os.environ.get("MS3", "http://ms3_videostreaming:8000"),
        CLEANUP_EAIS_RESOURCES=str(int(cleanup)),
    )
    print(f"{flavor['display_name']}: ONNX {flavor['onnx']}, engine {flavor['engine']}, "
          f"WORKSPACE_MIB={workspace_mib}")
    return flavor


def check_runtime(measurements=False):
    # Fail before loading NumPy-1.x native extensions, which may crash under NumPy 2.
    import numpy

    if int(numpy.__version__.split(".")[0]) != 1:
        raise RuntimeError(f"NumPy {numpy.__version__} is incompatible with this JetPack 6.0 "
                           f"tutorial's NVIDIA ONNX Runtime build. "
                           f"Current interpreter: {sys.executable}. {ENV_HELP}")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError(f"Select the isolated AIP tutorial kernel before running this lesson. {ENV_HELP}")
    modules = ["torch", "torchvision", "onnx", "onnxruntime", "onnxsim", "cv2",
               "pandas", "scipy", "seaborn", "tqdm"]
    if measurements:
        modules += ["pycocotools.mask", "matplotlib"]
    for name in modules:
        result = subprocess.run(
            [sys.executable, "-c",
             f"import {name}; print('{name}', getattr({name}, '__version__', 'import OK'))"],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"{name} failed in {sys.executable}:\n{result.stderr}\n"
                               "Keep the station's GPU builds. For TensorRT Python, the "
                               f"bindings must match the installed SDK. {ENV_HELP}")
        print(result.stdout.strip())
    import onnxruntime

    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"ONNX Runtime has no CUDA provider: {providers}. "
                           "Use the station's NVIDIA GPU build, not the CPU PyPI package.")
    if measurements:
        import benchmark

        benchmark.load_tensorrt(ROOT / "tmp/notebook-runtime",
                               os.environ.get("TRTEXEC_BIN", benchmark.DEFAULT_TRTEXEC))
    print(f"OK: notebook runtime (NumPy {numpy.__version__}, Python {sys.executable})")


def validate_configs(flavor):
    import yaml
    from eais_tools.ds_config_validator import validate_ds_config
    from eais_tools.services.configs_service import validate_model_config
    from eais_tools.triton_config_validator import validate_specified_triton_config

    root = Path.cwd()
    assert flavors.check(root) == flavor["id"], f"run tools/flavors.py use {flavor['id']}"
    manifest = json.loads(Path("manifest.json").read_text())
    detector, tracker = manifest["primary_processor"], manifest["tracker_engine"]
    pbtxt = str(Path("models", detector["name"], "config.pbtxt").resolve())
    triton = validate_specified_triton_config(pbtxt)
    assert triton.result and validate_model_config(detector["name"], pbtxt), triton.error_message
    ds = validate_ds_config(str(Path("configs", detector["config_plan"]).resolve()))
    assert ds.success, ds.message
    # The package also carries the configuration pair of every flavor the model_flavor option can select.
    for flavor_id in flavors.flavor_ids(root):
        variant = validate_specified_triton_config(str(Path("configs", flavors.TRITON_VARIANT.format(id=flavor_id)).resolve()))
        assert variant.result, f"{flavor_id}: {variant.error_message}"
        ds = validate_ds_config(str(Path("configs", flavors.INFER_VARIANT.format(id=flavor_id)).resolve()))
        assert ds.success, f"{flavor_id}: {ds.message}"
    nvdcf = yaml.safe_load(Path("configs", tracker["config_plan"]).read_text().removeprefix("%YAML:1.0"))
    assert {"BaseConfig", "TargetManagement", "StateEstimator", "VisualTracker"} <= nvdcf.keys()
    assert Path(tracker["lib_path"]).is_file(), tracker["lib_path"]
    print("OK: Triton, DeepStream and NvDCF configurations")
    return manifest


def check_callback(manifest):
    import requests

    text, pos, records, decoder = Path("tmp/callback_dump.json").read_text(), 0, [], json.JSONDecoder()
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        batch, pos = decoder.raw_decode(text, pos)
        records.extend(batch)
    assert records, "no callback messages received"
    peak = {c: 0 for c in manifest["primary_processor"]["classes"]}
    for record in records:
        assert {"since", "until", "data"} <= record.keys(), record.keys()
        for source in record["data"].values():
            assert source["obj_counter"].keys() == peak.keys(), source["obj_counter"].keys()
            assert {"objInROIcnt", "objLCCurrCnt"} <= source["analytics_obj_cnt"].keys()
            if not source["available"]:
                continue
            for name in peak:
                peak[name] = max(peak[name], source["obj_counter"][name]["max_val"])
    print(f"{len(records)} callback records, peak objects per frame: {peak}")
    assert any(peak.values()), "no objects detected"
    response = requests.get(f"{os.environ['MS3']}/pipelines", timeout=30)
    response.raise_for_status()
    (pipeline_id,) = [p["pk"] for p in response.json() if p["name"] == "eais_pipeline"]
    os.environ["PIPELINE_ID"] = pipeline_id
    print(f"OK: test pipeline {pipeline_id} delivers detections and valid metadata")
    return pipeline_id


def create_environment(directory, kernel_name):
    from jupyter_client.kernelspec import KernelSpecManager

    directory = Path(directory).expanduser().absolute()
    if directory.exists():
        raise FileExistsError(f"{directory} already exists; choose a new environment directory.")
    if kernel_name in KernelSpecManager().find_kernel_specs():
        raise FileExistsError(f"Kernel {kernel_name!r} already exists; choose a different --kernel-name.")
    # The station has pip but not ensurepip. Inherit its pip and NVIDIA packages,
    # install compatibility overlays locally, and exclude the shared user site.
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(directory)
    python = directory / "bin/python3"
    environment = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONPATH": "",
                   "PIP_REQUIRE_VIRTUALENV": "true"}
    subprocess.run(
        [str(python), "-m", "pip", "--isolated", "install", "--only-binary=:all:",
         "-r", str(ROOT / "tools/requirements-notebook.txt")],
        env=environment, check=True,
    )
    subprocess.run([str(python), str(Path(__file__).resolve()), "runtime"], env=environment, check=True)
    subprocess.run(
        [str(python), "-m", "ipykernel", "install", "--user", "--name", kernel_name,
         "--display-name", f"AIP tutorial ({kernel_name})", "--env", "PYTHONNOUSERSITE", "1",
         "--env", "PYTHONPATH", ""],
        env=environment, check=True,
    )
    print(f"Select the AIP tutorial ({kernel_name}) kernel, then restart and run from the first cell.")
    print(f"Environment: {directory}. Global station packages were not modified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    environment = commands.add_parser("environment", help="create an isolated station notebook kernel")
    environment.add_argument("directory")
    environment.add_argument("--kernel-name", default="aip-tutorial")
    runtime = commands.add_parser("runtime", help="check native imports without changing packages")
    runtime.add_argument("--measurements", action="store_true")
    args = parser.parse_args()
    if args.command == "environment":
        create_environment(args.directory, args.kernel_name)
    else:
        check_runtime(args.measurements)


if __name__ == "__main__":
    main()
