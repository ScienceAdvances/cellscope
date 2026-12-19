"""Lazy embedded R backend with in-memory NumPy and SciPy conversion."""

from __future__ import annotations

import gzip
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache
from threading import RLock
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from . import _logging as feedback

_R_LOCK = RLock()


@dataclass(frozen=True)
class RObject:
    """A native R object stored as serialized R bytes."""

    rds: bytes
    classes: tuple[str, ...] = ()

    def __repr__(self):
        return f"RObject(classes={self.classes!r}, bytes={len(self.rds)})"


@cache
def _runtime():
    try:
        from rpy2 import robjects as ro
    except (ImportError, OSError, ValueError) as exc:
        raise ImportError("R methods require cellscope[r] and a working R installation. "
                          "Set R_HOME before importing rpy2 to select R.") from exc
    return ro


@contextmanager
def _console(*, report, log_file=None):
    from rpy2.rinterface_lib import callbacks

    manager = nullcontext() if log_file is None else log_file.open("w", encoding="utf-8", buffering=1)
    with manager as log:
        def writer():
            pending = ""

            def write(chunk):
                nonlocal pending
                if log is not None:
                    log.write(chunk)
                if report:
                    *lines, pending = (pending + chunk.replace("\r", "\n")).split("\n")
                    for line in lines:
                        line = line.strip()
                        if line and line != "|":
                            feedback.progress(f"R | {line}", live=True)

            def flush():
                if report and pending.strip():
                    feedback.progress(f"R | {pending.strip()}", live=True)

            return write, flush

        stdout, flush_stdout = writer()
        stderr, flush_stderr = writer()
        with (
            patch.object(callbacks, "consolewrite_print", stdout),
            patch.object(callbacks, "consolewrite_warnerror", stderr),
        ):
            try:
                yield
            finally:
                flush_stdout()
                flush_stderr()


def _to_r(value, ro):
    vectors = ro.vectors
    if value is None:
        return ro.NULL
    if isinstance(value, RObject):
        payload = gzip.decompress(value.rds) if value.rds.startswith(b"\x1f\x8b") else value.rds
        return ro.r["unserialize"](vectors.ByteVector(payload))
    if isinstance(value, dict):
        if not value:
            return vectors.ListVector.from_length(0)
        return vectors.ListVector({key: _to_r(item, ro) for key, item in value.items()})
    if isinstance(value, pd.DataFrame):
        if not value.index.is_unique or not value.columns.is_unique:
            raise ValueError("R data frames require unique row and column identifiers")
        columns = _to_r({str(col): value[col] for col in value}, ro)
        frame = ro.r("""function(x, ids) {
            result <- as.data.frame(x, check.names=FALSE, stringsAsFactors=FALSE)
            if (!length(x)) return(data.frame(row.names=ids))
            rownames(result) <- ids
            result
        }""")
        return frame(columns, vectors.StrVector(list(map(str, value.index))))
    if sparse.issparse(value):
        matrix = sparse.csc_matrix(value, dtype=np.float64, copy=True)
        matrix.sum_duplicates()
        matrix.sort_indices()
        if max(*matrix.shape, matrix.nnz) > np.iinfo(np.int32).max:
            raise ValueError("Matrix exceeds the limits of R's dgCMatrix")
        return ro.r("Matrix::sparseMatrix")(
            i=vectors.IntVector.from_object(matrix.indices.astype(np.int32, copy=False)),
            p=vectors.IntVector.from_object(matrix.indptr.astype(np.int32, copy=False)),
            x=vectors.FloatVector.from_object(matrix.data), dims=vectors.IntVector(matrix.shape),
            index1=False, repr="C",
        )
    if isinstance(value, (np.ndarray, pd.Index, pd.Series, list, tuple)):
        array = np.asarray(value)
        dtype = getattr(value, "dtype", array.dtype)
        if array.ndim == 2:
            if array.dtype.kind not in "biuf":
                raise TypeError("R matrix transport requires numeric data")
            from rpy2.robjects import numpy2ri
            from rpy2.robjects.conversion import localconverter

            with localconverter(ro.default_converter + numpy2ri.converter) as conversion:
                return conversion.py2rpy(array.astype(np.float64, copy=False))
        if array.ndim != 1:
            raise ValueError("Only vectors and two-dimensional matrices can be sent to R")
        if pd.api.types.is_bool_dtype(dtype):
            return vectors.BoolVector([ro.NA_Logical if pd.isna(v) else bool(v) for v in array])
        if pd.api.types.is_numeric_dtype(dtype) and array.dtype.kind != "c":
            numeric = pd.array(array, dtype="Float64").to_numpy(dtype=float, na_value=np.nan)
            return vectors.FloatVector.from_object(numeric)
        return vectors.StrVector([ro.NA_Character if pd.isna(v) else str(v) for v in array])
    if isinstance(value, (str, bool, int, float, np.generic)):
        return ro.conversion.get_conversion().py2rpy(value.item() if isinstance(value, np.generic) else value)
    raise TypeError(f"Unsupported R argument type: {type(value).__name__}")


def _from_r(value, ro):
    v = ro.vectors
    if value is ro.NULL:
        return None
    classes = tuple(map(str, value.rclass))
    if "data.frame" in classes:
        columns = {str(name): _from_r(column, ro) for name, column in zip(value.names, value)}
        columns = {key: col.array if isinstance(col, pd.Series) else col for key, col in columns.items()}
        return pd.DataFrame(columns, index=list(ro.r["rownames"](value)))
    if isinstance(value, ro.methods.RS4) and ro.r["inherits"](value, "sparseMatrix")[0]:
        as_type = ro.r["as"]
        matrix = as_type(as_type(as_type(value, "generalMatrix"), "dMatrix"), "CsparseMatrix")
        return sparse.csc_matrix(
            tuple(np.array(matrix.do_slot(slot), copy=True) for slot in ("x", "i", "p")),
            shape=tuple(matrix.do_slot("Dim")),
        )
    if isinstance(value, (ro.methods.RS4, ro.environments.Environment, ro.functions.Function)):
        return RObject(bytes(ro.r["serialize"](value, ro.NULL)), classes)
    if isinstance(value, v.ListVector):
        if not len(value):
            return {}
        items = [_from_r(item, ro) for item in value]
        return items if value.names is ro.NULL else dict(zip(map(str, value.names), items))
    if "factor" in classes or "ordered" in classes:
        value = ro.r["as.character"](value)
    if isinstance(value, v.Matrix) and isinstance(value, (v.IntVector, v.FloatVector)):
        result = np.array(np.asarray(value), dtype=float, copy=True)
        if isinstance(value, v.IntVector):
            result[result == np.iinfo(np.int32).min] = np.nan
        return result
    if isinstance(value, v.BoolVector):
        values = [None if item is ro.NA_Logical else bool(item) for item in value]
        result = pd.array(values, dtype="boolean") if None in values else np.array(values, dtype=bool)
    elif isinstance(value, v.IntVector):
        result = np.array(np.asarray(value), dtype=float, copy=True)
        result[result == np.iinfo(np.int32).min] = np.nan
    elif isinstance(value, v.FloatVector):
        result = np.array(np.asarray(value), dtype=float, copy=True)
    elif isinstance(value, v.StrVector):
        result = np.array([None if item is ro.NA_Character else str(item) for item in value])
    elif isinstance(value, (v.ComplexVector, v.ByteVector)):
        result = np.array(np.asarray(value), copy=True)
    else:
        return RObject(bytes(ro.r["serialize"](value, ro.NULL)), classes)
    return result if value.names is ro.NULL else pd.Series(result, index=list(value.names))


@cache
def _executor():
    return _runtime().r("""
    function(code, arguments, elapsed) {
        seed <- get0(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
        old_options <- options()
        on.exit({
            if (!is.null(elapsed)) setTimeLimit(cpu=Inf, elapsed=Inf)
            added_options <- setdiff(names(options()), names(old_options))
            if (length(added_options))
                options(setNames(rep(list(NULL), length(added_options)), added_options))
            options(old_options)
            if (!is.null(seed)) assign(".Random.seed", seed, envir=.GlobalEnv)
            else if (exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE))
                rm(".Random.seed", envir=.GlobalEnv)
        })
        if (!is.null(elapsed)) setTimeLimit(elapsed=elapsed)
        fun <- eval(parse(text=code), envir=new.env(parent=globalenv()))
        do.call(fun, arguments)
    }
    """)


def _call(code, *, packages=(), timeout=None, report=True, log_file=None, **arguments):
    """Run an internal R function in the embedded interpreter."""
    from math import isfinite

    if timeout is not None and (not isfinite(timeout) or timeout <= 0):
        raise ValueError("R timeout must be positive and finite")
    task = feedback.operation("rpy2", ", ".join(packages), live=True) if report else nullcontext()
    with task, _R_LOCK:
        ro = _runtime()
        from rpy2.rinterface_lib.embedded import RRuntimeError
        from rpy2.robjects.conversion import localconverter

        with _console(report=report, log_file=log_file), localconverter(ro.default_converter):
            try:
                if report:
                    feedback.progress("R | loading packages", live=True)
                require_namespace = ro.r["requireNamespace"]
                missing = [p for p in dict.fromkeys(("Matrix", *packages))
                           if not require_namespace(p, quietly=True)[0]]
                if missing:
                    raise ImportError("CELLSCOPE_MISSING_PACKAGES: " + ", ".join(missing))
                if report:
                    feedback.progress("R | transferring input", live=True)
                args = _to_r(arguments, ro)
                if report:
                    feedback.progress("R | running the R method", live=True)
                started = time.monotonic()
                result = _executor()(code, args, _to_r(timeout, ro))
                if timeout is not None and time.monotonic() - started >= timeout:
                    raise TimeoutError(f"R method exceeded {timeout:g} seconds")
                if report:
                    feedback.progress("R | converting results", live=True)
                return _from_r(result, ro)
            except RRuntimeError as exc:
                if timeout is not None and "reached elapsed time limit" in str(exc):
                    raise TimeoutError(f"R method exceeded {timeout:g} seconds") from exc
                raise RuntimeError(f"R backend failed: {str(exc).strip()}") from exc


def require_packages(packages):
    """Probe R namespaces and return their actual installed versions."""
    versions = _call(
        """function(names) as.list(setNames(vapply(names,
            function(p) as.character(utils::packageVersion(p)), ""), names))""",
        packages=packages,
        report=False,
        names=list(packages),
    )
    return {key: str(value[0]) for key, value in versions.items()}


def backend_status(
    packages=(
        "scran",
        "scry",
        "scDblFinder",
        "decontX",
        "slingshot",
        "tradeSeq",
        "nichenetr",
        "sctransform",
        "glmpca",
        "Seurat",
    ),
):
    """Explicitly probe R; importing cellscope leaves R uninitialized."""
    try:
        status = _call(
            """function(names) {
            result <- as.list(setNames(lapply(names, function(p)
                if(requireNamespace(p, quietly=TRUE)) as.character(utils::packageVersion(p))
                else NULL), names))
            c(list(R=R.version.string), result)
        }""",
            names=list(packages),
            report=False,
        )
        return {key: None if value is None else str(value[0]) for key, value in status.items()}
    except (ImportError, RuntimeError) as error:
        return {"error": str(error)}


def to_sce(data, *, mod="gex", layer="counts", logcounts_layer=None,
           target_sum=1e4, reductions=("X_pca", "X_umap")):
    """Return an R SCE containing counts, logcounts, typed metadata and reductions."""
    import tempfile
    from pathlib import Path

    from .io._r_export import export_r_bundle

    with tempfile.TemporaryDirectory(prefix="cellscope-sce-") as tmp:
        folder = export_r_bundle(data, Path(tmp) / "input", mod=mod, counts_layer=layer,
                                 logcounts_layer=logcounts_layer, target_sum=target_sum,
                                 reductions=reductions)
        return _call(
            """function(folder) {
            env <- new.env(parent=globalenv())
            sys.source(file.path(folder, "load_bundle.R"), envir=env)
            env$load_bundle(folder)
            }""",
            packages=["SingleCellExperiment", "jsonlite", "Matrix"], folder=str(folder),
        )


def from_sce(sce):
    """Convert a serialized R SingleCellExperiment to AnnData with named assays."""
    from anndata import AnnData

    if not isinstance(sce, RObject):
        raise TypeError("Expected a cellscope.io.RObject containing a SingleCellExperiment")
    result = _call(
        """function(sce) {
        stopifnot(methods::is(sce, "SingleCellExperiment"))
        list(assays=as.list(SummarizedExperiment::assays(sce)),
             obs=as.data.frame(SummarizedExperiment::colData(sce)),
             var=as.data.frame(SummarizedExperiment::rowData(sce)),
             reductions=as.list(SingleCellExperiment::reducedDims(sce)))
    }""",
        packages=["SingleCellExperiment"],
        sce=sce,
    )
    assays = result["assays"]
    first = "counts" if "counts" in assays else next(iter(assays))
    adata = AnnData(assays[first].T, obs=result["obs"], var=result["var"])
    for name, matrix in assays.items():
        adata.layers[name] = matrix.T
    for name, matrix in result["reductions"].items():
        adata.obsm[name if name.startswith("X_") else f"X_{name}"] = matrix
    return adata


def record_r(adata, key, params, packages):
    """Persist R package versions with the ordinary cellscope result record."""
    from ._core import record

    record(adata, key, params, backend="R:" + packages[0])
    adata.uns["cellscope"][key]["r_packages"] = require_packages(packages)
