
import argparse
import os
from collections import Counter
from pathlib import Path


# ============================================================
# 0. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Inspect VisionPort model artefacts"
)

parser.add_argument(
    "--weights",
    default="yolov8n.pt",
    help="PyTorch checkpoint to inspect"
)

parser.add_argument(
    "--onnx",
    default=None,
    help="Path of an existing ONNX file"
)

parser.add_argument(
    "--export-onnx",
    action="store_true",
    help="Export the PyTorch checkpoint to ONNX"
)

args = parser.parse_args()


# ============================================================
# ARTEFACT INFORMATION
# ============================================================

ROLE = {
    ".pt": (
        "PyTorch checkpoint: contains model weights and "
        "checkpoint information."
    ),
    ".onnx": (
        "ONNX graph: framework-independent model representation."
    ),
    ".engine": (
        "TensorRT engine: GPU-optimised compiled model."
    ),
    ".plan": (
        "TensorRT engine: alternative TensorRT file extension."
    )
}


# ============================================================
# 1. PROJECT ARTEFACT INVENTORY
# ============================================================

print("\n" + "=" * 65)
print("1. ARTEFACT INVENTORY")
print("=" * 65)

found = []

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".idea",
    "node_modules"
}

for folder, subfolders, files in os.walk("."):

    # Prevent unnecessary directory scanning
    subfolders[:] = [
        directory
        for directory in subfolders
        if directory not in EXCLUDED_DIRS
    ]

    for name in files:

        path = Path(folder) / name

        if path.suffix.lower() in ROLE:
            found.append(path)


if not found:

    print("No model artefacts found.")

else:

    for path in found:

        size_mb = path.stat().st_size / (1024 * 1024)

        print(
            f"{str(path):<40}"
            f"{size_mb:>8.2f} MB  "
            f"{ROLE[path.suffix.lower()]}"
        )


# ============================================================
# 2. PYTORCH CHECKPOINT INSPECTION
# ============================================================

print("\n" + "=" * 65)
print(f"2. PYTORCH CHECKPOINT: {args.weights}")
print("=" * 65)

yolo = None

try:

    import torch
    from ultralytics import YOLO

    weights_path = Path(args.weights)

    if not weights_path.exists():

        print(
            f"Checkpoint not found locally: {weights_path}"
        )

        print(
            "Ultralytics will attempt to download the weights "
            "if the filename is a supported pretrained model."
        )

    # Load YOLO model
    yolo = YOLO(args.weights)

    # Locate the actual checkpoint file
    actual_weights_path = Path(yolo.ckpt_path)

    print("\nCheckpoint location:")
    print(actual_weights_path)

    # Load checkpoint information
    checkpoint = torch.load(
        actual_weights_path,
        map_location="cpu",
        weights_only=False
    )

    print("\nTop-level checkpoint contents:")

    for key, value in checkpoint.items():

        kind = type(value).__name__

        if isinstance(value, dict):
            detail = f"{len(value)} entries"
        else:
            detail = ""

        print(
            f"  {key:<16}"
            f"{kind:<20}"
            f"{detail}"
        )

    # Check training information
    optimizer_present = checkpoint.get("optimizer") is not None

    print(
        "\nTraining optimizer present:",
        "Yes" if optimizer_present else "No (stripped checkpoint)"
    )

    # Inspect stored model
    stored_model = (
        checkpoint.get("ema")
        if checkpoint.get("ema") is not None
        else checkpoint.get("model")
    )

    if stored_model is not None:

        first_stored_parameter = next(
            stored_model.parameters(),
            None
        )

        if first_stored_parameter is not None:

            print(
                "Stored checkpoint parameter dtype:",
                first_stored_parameter.dtype
            )

    # --------------------------------------------------------
    # 2A. MODEL ARCHITECTURE
    # --------------------------------------------------------

    model = yolo.model

    print("\nModel architecture:")

    print("Architecture type:", type(model).__name__)

    print("Top-level layers:", len(model.model))

    print("\nSelected layers:")

    selected_layers = sorted(
        set([
            0,
            1,
            2,
            len(model.model) - 1
        ])
    )

    for index in selected_layers:

        layer = model.model[index]

        parameter_count = sum(
            parameter.numel()
            for parameter in layer.parameters()
        )

        print(
            f"Layer {index:>3}: "
            f"{type(layer).__name__:<15}"
            f"{parameter_count:>12,} parameters"
        )

    # --------------------------------------------------------
    # 2B. MODEL PARAMETERS
    # --------------------------------------------------------

    state = model.state_dict()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    first_parameter = next(model.parameters())

    parameter_dtype = first_parameter.dtype

    parameter_memory = (
        total_parameters * first_parameter.element_size()
    )

    print("\nModel statistics:")

    print("Named tensors:", len(state))

    print(f"Total parameters: {total_parameters:,}")

    print("Loaded parameter dtype:", parameter_dtype)

    print(
        f"Approximate parameter memory: "
        f"{parameter_memory / (1024 * 1024):.2f} MB"
    )

    print("\nFirst three named tensors:")

    for name in list(state.keys())[:3]:

        print(
            f"{name:<40}"
            f"Shape: {tuple(state[name].shape)}"
        )

    # --------------------------------------------------------
    # 2C. MODEL CLASSES
    # --------------------------------------------------------

    print("\nModel classes:")

    print("Number of classes:", len(model.names))

    print(
        "Example classes:",
        list(model.names.values())[:10]
    )


except Exception as error:

    print(
        "\nCould not inspect PyTorch checkpoint:",
        type(error).__name__,
        error
    )

    print(
        "Check whether PyTorch, Ultralytics and model weights "
        "are installed and accessible."
    )


# ============================================================
# 3. ONNX MODEL INSPECTION
# ============================================================

print("\n" + "=" * 65)
print("3. ONNX GRAPH INSPECTION")
print("=" * 65)

onnx_path = Path(args.onnx) if args.onnx else None


# ------------------------------------------------------------
# 3A. EXPORT TO ONNX
# ------------------------------------------------------------

if args.export_onnx:

    if yolo is None:

        print(
            "Cannot export ONNX because the YOLO model "
            "could not be loaded."
        )

    else:

        print("\nExporting PyTorch checkpoint to ONNX...")

        try:

            exported_path = yolo.export(
                format="onnx",
                imgsz=640
            )

            onnx_path = Path(exported_path)

            print("ONNX export successful!")

            print("Exported file:", onnx_path)

        except Exception as error:

            print(
                "ONNX export failed:",
                type(error).__name__,
                error
            )


# ------------------------------------------------------------
# 3B. AUTOMATIC ONNX FILE DETECTION
# ------------------------------------------------------------

if onnx_path is None:

    guessed_path = Path(args.weights).with_suffix(".onnx")

    if guessed_path.exists():

        onnx_path = guessed_path


# ------------------------------------------------------------
# 3C. INSPECT ONNX GRAPH
# ------------------------------------------------------------

if onnx_path is None or not onnx_path.exists():

    print("\nNo ONNX model available.")

    print(
        "To export one, run:\n"
        "python inspect_artefacts.py --export-onnx"
    )

else:

    try:

        import onnx

        model_proto = onnx.load(str(onnx_path))

        # Validate ONNX structure
        onnx.checker.check_model(model_proto)

        print("\nONNX file:", onnx_path)

        print(
            "File size:",
            f"{onnx_path.stat().st_size / (1024 * 1024):.2f} MB"
        )

        print("Format validation: PASSED")

        # Opset information
        opset_versions = [
            opset.version
            for opset in model_proto.opset_import
        ]

        print("Opset versions:", opset_versions)

        # ----------------------------------------------------
        # INPUT AND OUTPUT TENSOR SHAPES
        # ----------------------------------------------------

        def describe_tensors(tensor_infos):

            rows = []

            for tensor in tensor_infos:

                dimensions = []

                for dimension in tensor.type.tensor_type.shape.dim:

                    if dimension.HasField("dim_value"):

                        dimensions.append(
                            dimension.dim_value
                        )

                    elif dimension.HasField("dim_param"):

                        dimensions.append(
                            dimension.dim_param
                        )

                    else:

                        dimensions.append("?")

                rows.append(
                    f"{tensor.name}: {dimensions}"
                )

            return rows

        # Exclude initializers from graph inputs
        weight_names = {
            weight.name
            for weight in model_proto.graph.initializer
        }

        inputs = [
            tensor
            for tensor in model_proto.graph.input
            if tensor.name not in weight_names
        ]

        outputs = model_proto.graph.output

        print("\nInputs:")

        for item in describe_tensors(inputs):
            print(" ", item)

        print("\nOutputs:")

        for item in describe_tensors(outputs):
            print(" ", item)

        # ----------------------------------------------------
        # GRAPH OPERATIONS
        # ----------------------------------------------------

        operations = Counter(
            node.op_type
            for node in model_proto.graph.node
        )

        print("\nGraph statistics:")

        print(
            "Number of operations:",
            len(model_proto.graph.node)
        )

        print(
            "Number of weight tensors:",
            len(model_proto.graph.initializer)
        )

        print(
            "Most common operations:",
            ", ".join(
                f"{name} x{count}"
                for name, count in operations.most_common(10)
            )
        )

    except Exception as error:

        print(
            "\nCould not inspect ONNX model:",
            type(error).__name__,
            error
        )

        print(
            "Install ONNX using: pip install onnx"
        )


# ============================================================
# 4. TENSORRT ENGINE INSPECTION
# ============================================================

print("\n" + "=" * 65)
print("4. TENSORRT ENGINE")
print("=" * 65)

engines = [
    path
    for path in found
    if path.suffix.lower() in (".engine", ".plan")
]

if engines:

    for path in engines:

        size_mb = path.stat().st_size / (1024 * 1024)

        print(f"\nEngine: {path}")

        print(f"Size: {size_mb:.2f} MB")

        print(
            "This is a compiled TensorRT engine. "
            "Inspect compatibility and execution using TensorRT "
            "on a suitable NVIDIA GPU."
        )

else:

    print("No TensorRT engine found.")

    print(
        "This is expected when no TensorRT engine has been built."
    )

    print(
        "An engine can be built from an exported model "
        "using TensorRT on compatible NVIDIA hardware."
    )


# ============================================================
# 5. MODEL ARTEFACT COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("5. ARTEFACT COMPARISON")
print("=" * 65)

rows = [

    (
        "PyTorch (.pt)",
        "Weights + checkpoint information",
        "PyTorch + Python",
        "Training, fine-tuning, inference, export"
    ),

    (
        "ONNX (.onnx)",
        "Graph + weights",
        "ONNX Runtime / TensorRT",
        "Portable model deployment"
    ),

    (
        "TensorRT (.engine)",
        "Compiled optimised engine",
        "Compatible NVIDIA GPU + TensorRT",
        "Accelerated inference"
    ),

]

print(
    f"{'Artefact':<22}"
    f"{'Contains':<32}"
    f"{'Requires':<35}"
    f"Purpose"
)

print("-" * 120)

for row in rows:

    print(
        f"{row[0]:<22}"
        f"{row[1]:<32}"
        f"{row[2]:<35}"
        f"{row[3]}"
    )


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("VISIONPORT ARTEFACT INSPECTION COMPLETED")
print("=" * 65)
