"""In-process Python CellBender adapter."""

from __future__ import annotations

import json
import logging
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from .. import _logging as feedback
from .._core import dependency
from .._device import select_gpu


def cellbender_file(
    input_file, output_file, *, expected_cells=None, total_droplets=None,
    epochs=150, fpr=0.01, use_cuda=None, n_threads=8, options=None, device=None,
):
    """Run CellBender 0.4.x training/posterior in this Python process.

    Input must be one unfiltered droplet library, including empty droplets.
    Returns the output H5 path. Upstream Python argument defaults/validation are
    reused; no command, R process, external script, or notebook is launched.
    Only the upstream HTML/notebook report callback is disabled, not inference,
    count estimation, figures, metrics, or checkpointing. Load using
    ``cs.io.read_cellbender`` to keep observed and corrected counts separate.
    Run libraries sequentially: the backend sets process-wide RNG/torch state.
    """
    use_cuda = select_gpu("CellBender", device=device, legacy=use_cuda, kind="torch")
    dependency("cellbender", "cellbender")
    installed = version("cellbender")
    if installed.split(".")[:2] != ["0", "4"]:
        raise ImportError("This in-process adapter is validated for cellbender==0.4.0")
    from cellbender.base_cli import get_populated_argparser
    from cellbender.remove_background import consts
    from cellbender.remove_background import run as run_module
    from cellbender.remove_background.cli import CLI

    input_file, output_file = Path(input_file).resolve(), Path(output_file).resolve()
    if not input_file.is_file():
        raise FileNotFoundError(input_file)
    if "filtered" in input_file.name.lower() and "unfiltered" not in input_file.name.lower():
        raise ValueError("CellBender requires unfiltered droplets, not a filtered cell matrix")
    if input_file == output_file or output_file.suffix != ".h5":
        raise ValueError("Use a distinct output .h5 file")
    if output_file.exists():
        raise FileExistsError("Output exists; load it or select a new output directory")
    if not isinstance(epochs, int) or epochs < 1 or not 0 <= fpr < 1:
        raise ValueError("epochs must be a positive integer and fpr must be in [0, 1)")
    if expected_cells is not None and (not isinstance(expected_cells, int) or expected_cells < 1):
        raise ValueError("expected_cells must be a positive integer or None")
    if total_droplets is not None and (
        not isinstance(total_droplets, int) or total_droplets < 1
        or (expected_cells is not None and total_droplets <= expected_cells)
    ):
        raise ValueError("total_droplets must exceed expected_cells")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    parser = get_populated_argparser()
    args = parser.parse_args([
        "remove-background", "--input", str(input_file), "--output", str(output_file)
    ])
    protected = {
        "input_file", "output_file", "tool", "use_cuda", "n_threads", "epochs", "fpr",
        "expected_cell_count", "total_droplets", "input_checkpoint_tarball",
        "force_use_checkpoint",
    }
    options = dict(options or {})
    if protected.intersection(options) or set(options).difference(vars(args)):
        raise ValueError("Unknown or protected CellBender option; use explicit adapter arguments")
    for key, value in options.items():
        setattr(args, key, value)
    args.expected_cell_count = expected_cells
    args.total_droplets = total_droplets
    args.epochs, args.fpr = epochs, [fpr]
    args.use_cuda, args.n_threads = use_cuda, n_threads
    args.input_checkpoint_tarball = str(output_file.with_suffix(".ckpt.tar.gz"))
    args = CLI.validate_args(args)
    manifest = {
        "backend": "cellbender", "version": installed, "status": "running",
        "input_file": str(input_file), "output_file": str(output_file),
        "parameters": vars(args).copy(), "upstream_seed": consts.RANDOM_SEED,
        "execution": "in-process Python", "upstream_notebook_report": False,
    }
    manifest_file = output_file.with_suffix(".cellscope.json")
    manifest_file.write_text(json.dumps(manifest, indent=2, default=str))
    logger = logging.getLogger("cellbender")
    old_level = logger.level
    handler = logging.FileHandler(output_file.with_suffix(".log"), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def report_filter(entry):
        # Upstream unconditionally logs report success after its callback.
        return not entry.getMessage().startswith("Succeeded in writing report to ")

    logger.addFilter(report_filter)
    try:
        logger.info("cellscope: notebook/HTML report disabled; inference runs in-process")
        with feedback.relay_backend(logger, "CellBender", epochs=args.epochs), patch.object(run_module, "run_notebook_make_html", lambda **kwargs: None):
            run_module.run_remove_background(args)
        if not output_file.is_file():
            raise RuntimeError("CellBender did not produce the expected corrected H5")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        logger.removeFilter(report_filter)
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)
        manifest_file.write_text(json.dumps(manifest, indent=2, default=str))
    return output_file
