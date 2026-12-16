//! Python bindings for the session storage crate.
//!
//! The crate is the storage library: Python calls these functions and classes
//! directly. Reports and manifests come back as plain `dict`s and `list`s.
//! Tables come back as [`ArrowTable`], which implements the Arrow PyCapsule
//! interface, so `pyarrow.table(result)` (or Polars, DuckDB, ...) consumes it
//! without copying and without an Arrow-specific pyo3 feature. Every failure
//! raises `StorageError`.
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyCapsule, PyDict, PyList, PyString};
use radio_storage::arrow_array::ffi_stream::FFI_ArrowArrayStream;
use radio_storage::arrow_array::{RecordBatch, RecordBatchIterator};
use radio_storage::arrow_schema::SchemaRef;
use radio_storage::{
    ArchiveOptions, ConvertOptions, EnsureStage, FrameQuery, MigrateOptions, Table,
    archive_manifest, convert_session_locked, ensure_frames, extract_archive, extract_session_file,
    frame_counts, migrate_archive, read_session_file, session_files, session_info,
    verify_against_source, verify_archive, verify_dir, vfs, write_archive_with,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pyo3::create_exception!(
    _radio_native,
    StorageError,
    PyRuntimeError,
    "A session could not be read, resolved, converted or archived."
);

fn failure(error: radio_storage::Error) -> PyErr {
    StorageError::new_err(error.to_string())
}

/// Register the storage classes, functions and exception on the module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("StorageError", module.py().get_type::<StorageError>())?;
    module.add_class::<ArrowTable>()?;
    module.add_class::<FrameStore>()?;
    module.add_function(wrap_pyfunction!(storage_convert, module)?)?;
    module.add_function(wrap_pyfunction!(storage_verify, module)?)?;
    module.add_function(wrap_pyfunction!(storage_files, module)?)?;
    module.add_function(wrap_pyfunction!(storage_read, module)?)?;
    module.add_function(wrap_pyfunction!(storage_read_many, module)?)?;
    module.add_function(wrap_pyfunction!(storage_read_file, module)?)?;
    module.add_function(wrap_pyfunction!(storage_extract_member, module)?)?;
    module.add_function(wrap_pyfunction!(storage_source_fingerprint, module)?)?;
    module.add_function(wrap_pyfunction!(storage_migrate, module)?)?;
    module.add_function(wrap_pyfunction!(storage_archive_session, module)?)?;
    module.add_function(wrap_pyfunction!(storage_extract_archive, module)?)?;
    module.add_function(wrap_pyfunction!(storage_verify_archive, module)?)?;
    module.add_function(wrap_pyfunction!(storage_archive_manifest, module)?)?;
    module.add_function(wrap_pyfunction!(storage_read_frames, module)?)?;
    module.add_function(wrap_pyfunction!(storage_session_info, module)?)?;
    module.add_function(wrap_pyfunction!(storage_frame_counts, module)?)?;
    Ok(())
}

/// Convert JSON into the equivalent Python `dict`, `list`, `str`, `int`,
/// `float`, `bool` and `None`.
fn to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(flag) => PyBool::new(py, *flag).to_owned().into_any(),
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                integer.into_pyobject(py)?.into_any()
            } else if let Some(unsigned) = number.as_u64() {
                unsigned.into_pyobject(py)?.into_any()
            } else {
                number
                    .as_f64()
                    .unwrap_or(f64::NAN)
                    .into_pyobject(py)?
                    .into_any()
            }
        }
        Value::String(text) => PyString::new(py, text).into_any(),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(to_py(py, item)?)?;
            }
            list.into_any()
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (key, item) in map {
                dict.set_item(key, to_py(py, item)?)?;
            }
            dict.into_any()
        }
    })
}

/// A table that exports itself through the Arrow PyCapsule interface.
///
/// Use `pyarrow.table(result)` to obtain a `pyarrow.Table`. It can be exported
/// any number of times.
#[pyclass(module = "fall_detection._radio_native", frozen)]
pub struct ArrowTable {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

impl ArrowTable {
    fn new(table: Table) -> Self {
        Self {
            schema: table.0,
            batches: table.1,
        }
    }
}

#[pymethods]
impl ArrowTable {
    /// Export an Arrow C stream capsule.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema; // the schema is exported as stored
        let reader = RecordBatchIterator::new(
            self.batches.clone().into_iter().map(Ok),
            self.schema.clone(),
        );
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value_and_destructor(py, stream, c"arrow_array_stream", |stream, _| {
            drop(stream)
        })
    }

    /// Number of rows.
    #[getter]
    fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    fn __len__(&self) -> usize {
        self.num_rows()
    }
}

fn query(
    receiver_id: Option<String>,
    capture_start_ns: Option<i64>,
    capture_end_ns: Option<i64>,
    columns: Option<Vec<String>>,
) -> FrameQuery {
    FrameQuery {
        receiver_id,
        capture_start_ns,
        capture_end_ns,
        columns,
    }
}

/// One converted session: its manifest and the derived tables.
///
/// The directory holds `frames.parquet` (every journal frame) and
/// `conversion.json`; see `docs/storage-layout-spec.md`. Attempts and phases
/// come from the session log, read by `fall_detection.recording`.
#[pyclass(module = "fall_detection._radio_native", frozen)]
pub struct FrameStore {
    inner: radio_storage::FrameStore,
}

#[pymethods]
impl FrameStore {
    /// Open a converted session directory.
    #[new]
    fn new(directory: PathBuf) -> PyResult<Self> {
        Self::open(directory)
    }

    /// Open a converted session directory.
    #[staticmethod]
    fn open(directory: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: radio_storage::FrameStore::open(&directory).map_err(failure)?,
        })
    }

    /// Support pickling, so parallel analysis can pass stores to workers.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        Ok((
            py.get_type::<Self>().into_any(),
            (self.inner.directory.display().to_string(),),
        ))
    }

    /// Open the tables of `source`, converting its journals only when needed.
    ///
    /// The tables are reused when `conversion.json` records the source's
    /// current fingerprint and the current schema version. The check and any
    /// conversion hold an exclusive lock on `<frames_dir>.lock`. `progress` is
    /// called once with a message if another conversion holds the lock, and
    /// again just before this call converts.
    #[staticmethod]
    #[pyo3(signature = (source, frames_dir, rebuild=false, progress=None))]
    fn ensure(
        py: Python<'_>,
        source: PathBuf,
        frames_dir: PathBuf,
        rebuild: bool,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let converting = format!("Converting {} into typed frame tables", source.display());
        let waiting = format!("Waiting for another conversion of {}", frames_dir.display());
        let (inner, _) = py
            .detach(|| {
                let opened = vfs::open(&source)?;
                ensure_frames(opened.as_ref(), &frames_dir, rebuild, &mut |stage| {
                    if let Some(callback) = &progress {
                        let message = match stage {
                            EnsureStage::Waiting => &waiting,
                            EnsureStage::Converting => &converting,
                        };
                        Python::attach(|py| {
                            let _ = callback.call1(py, (message.as_str(),));
                        });
                    }
                })
            })
            .map_err(failure)?;
        Ok(Self { inner })
    }

    /// The converted directory.
    #[getter]
    fn directory(&self) -> String {
        self.inner.directory.display().to_string()
    }

    /// Identifier of the source session.
    #[getter]
    fn session_id(&self) -> String {
        self.inner.session_id().to_string()
    }

    /// Fingerprint of the raw source the tables were derived from.
    #[getter]
    fn source_fingerprint(&self) -> String {
        self.inner.source_fingerprint().to_string()
    }

    /// The contents of `conversion.json`.
    #[getter]
    fn manifest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.inner.manifest)
    }

    /// Frames matching the filters, in journal order.
    ///
    /// Row groups ruled out by their statistics are skipped. Frames without a
    /// capture time never match a capture-time filter.
    #[pyo3(signature = (receiver_id=None, capture_start_ns=None, capture_end_ns=None, columns=None))]
    fn frames(
        &self,
        py: Python<'_>,
        receiver_id: Option<String>,
        capture_start_ns: Option<i64>,
        capture_end_ns: Option<i64>,
        columns: Option<Vec<String>>,
    ) -> PyResult<ArrowTable> {
        let query = query(receiver_id, capture_start_ns, capture_end_ns, columns);
        py.detach(|| self.inner.frames(&query))
            .map(ArrowTable::new)
            .map_err(failure)
    }
}

/// Convert a session directory or archive into `frames.parquet`.
///
/// Returns the conversion report, as stored in `conversion.json`.
#[pyfunction]
fn storage_convert<'py>(
    py: Python<'py>,
    source: PathBuf,
    out_dir: PathBuf,
) -> PyResult<Bound<'py, PyAny>> {
    let report = py
        .detach(|| {
            let source = vfs::open(&source)?;
            // Same lock as FrameStore.ensure, so the two cannot interleave.
            Ok::<_, radio_storage::Error>(
                convert_session_locked(
                    source.as_ref(),
                    &out_dir,
                    &ConvertOptions::default(),
                    &mut |_| {},
                )?
                .to_json(),
            )
        })
        .map_err(failure)?;
    to_py(py, &report)
}

/// Session id, protocol hash and receiver map (MAC to id) of a source, as the
/// frame conversion reads them.
#[pyfunction]
fn storage_session_info<'py>(py: Python<'py>, source: PathBuf) -> PyResult<Bound<'py, PyAny>> {
    let info = py
        .detach(|| {
            let opened = vfs::open(&source)?;
            session_info(opened.as_ref())
        })
        .map_err(failure)?;
    to_py(
        py,
        &serde_json::json!({
            "session_id": info.session_id,
            "protocol_hash": info.protocol_hash,
            "receiver_ids": info.receiver_ids,
        }),
    )
}

/// Verify a converted directory, optionally by re-converting `source`.
///
/// Returns `{"ok", "frames", "capture_backward_steps", "problems"}`.
#[pyfunction]
#[pyo3(signature = (out_dir, source=None))]
fn storage_verify<'py>(
    py: Python<'py>,
    out_dir: PathBuf,
    source: Option<PathBuf>,
) -> PyResult<Bound<'py, PyAny>> {
    let report = py
        .detach(|| {
            let report = match source {
                Some(source) => {
                    let source = vfs::open(&source)?;
                    verify_against_source(source.as_ref(), &out_dir, &ConvertOptions::default())?
                }
                None => verify_dir(&out_dir)?,
            };
            Ok::<_, radio_storage::Error>(serde_json::json!({
                "ok": report.ok(),
                "frames": report.frames,
                "capture_backward_steps": report.capture_backward_steps,
                "problems": report.problems,
            }))
        })
        .map_err(failure)?;
    to_py(py, &report)
}

/// Logical file paths of a session directory or archive, relative to its root.
#[pyfunction]
fn storage_files(py: Python<'_>, source: PathBuf) -> PyResult<Vec<String>> {
    py.detach(|| Ok::<_, radio_storage::Error>(session_files(vfs::open(&source)?.as_ref())))
        .map_err(failure)
}

/// Read one decoded file from a session directory or archive.
#[pyfunction]
fn storage_read<'py>(
    py: Python<'py>,
    source: PathBuf,
    member: String,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py
        .detach(|| read_session_file(vfs::open(&source)?.as_ref(), &member))
        .map_err(failure)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Read several decoded files of a session with one open of the source.
///
/// Returns `{member: bytes}` for the members that exist; missing ones are left
/// out. Opening an archive lists its whole central directory, so reading many
/// small manifests in one call is much cheaper than one `storage_read` each.
#[pyfunction]
fn storage_read_many<'py>(
    py: Python<'py>,
    source: PathBuf,
    members: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let found = py
        .detach(|| {
            let opened = vfs::open(&source)?;
            let mut found = Vec::new();
            for member in members {
                match read_session_file(opened.as_ref(), &member) {
                    Ok(bytes) => found.push((member, bytes)),
                    Err(_)
                        if !opened.exists(&member)
                            && !opened.exists(&format!("original/{member}")) => {}
                    Err(error) => return Err(error),
                }
            }
            Ok::<_, radio_storage::Error>(found)
        })
        .map_err(failure)?;
    let result = PyDict::new(py);
    for (member, bytes) in found {
        result.set_item(member, PyBytes::new(py, &bytes))?;
    }
    Ok(result)
}

/// Write one decoded file of a session directory or archive to `destination`.
///
/// Used to hand a single member, such as one attempt's video clip, to a reader
/// that needs a real file. The file appears only once complete. Returns its size.
#[pyfunction]
fn storage_extract_member(
    py: Python<'_>,
    source: PathBuf,
    member: String,
    destination: PathBuf,
) -> PyResult<u64> {
    py.detach(|| extract_session_file(vfs::open(&source)?.as_ref(), &member, &destination))
        .map_err(failure)
}

/// Read a recording file as logical bytes, independent of disk compression.
///
/// `path` may be the plain file or the logical name of a `<path>.zst` sibling;
/// concatenated Zstandard frames are decoded in order and a truncated final
/// frame raises `StorageError`.
#[pyfunction]
fn storage_read_file<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py.detach(|| vfs::read_file(&path)).map_err(failure)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Fingerprint of a session source, used to detect stale derived tables.
#[pyfunction]
fn storage_source_fingerprint(py: Python<'_>, source: PathBuf) -> PyResult<String> {
    py.detach(|| vfs::open(&source)?.fingerprint())
        .map_err(failure)
}

/// Write a version-3 archive from an older archive and prove the tables unchanged.
///
/// The per-receiver sidecars and `tables/` copies are dropped. Returns the
/// report with sizes and dropped member counts.
#[pyfunction]
#[pyo3(signature = (source, destination, zstd_level=9))]
fn storage_migrate<'py>(
    py: Python<'py>,
    source: PathBuf,
    destination: PathBuf,
    zstd_level: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let report = py
        .detach(|| {
            migrate_archive(&source, &destination, &MigrateOptions { zstd_level })
                .map(|report| report.to_json())
        })
        .map_err(failure)?;
    to_py(py, &report)
}

/// Write a verified archive of a session directory or archive.
///
/// The archive is published only after the frame tables converted from it
/// equal those converted from the source. `overrides` maps paths relative to
/// the session root to new contents (`bytes`) or to `None` to leave a member
/// out. Returns the archive report.
#[pyfunction]
#[pyo3(signature = (source, destination, zstd_level=9, drop_derived=false, overrides=None))]
fn storage_archive_session<'py>(
    py: Python<'py>,
    source: PathBuf,
    destination: PathBuf,
    zstd_level: i32,
    drop_derived: bool,
    overrides: Option<BTreeMap<String, Option<Vec<u8>>>>,
) -> PyResult<Bound<'py, PyAny>> {
    let overrides = overrides.unwrap_or_default();
    let report = py
        .detach(|| {
            write_archive_with(
                &source,
                &destination,
                &ArchiveOptions {
                    zstd_level,
                    drop_derived,
                },
                &overrides,
            )
            .map(|report| report.to_json())
        })
        .map_err(failure)?;
    to_py(py, &report)
}

/// Verify a version-3 archive and write its members as a session directory.
///
/// Zstandard logs keep their `.zst` form. `destination` must not exist.
/// Returns the number of members written.
#[pyfunction]
fn storage_extract_archive(
    py: Python<'_>,
    archive: PathBuf,
    destination: PathBuf,
) -> PyResult<usize> {
    py.detach(|| extract_archive(&archive, &destination))
        .map_err(failure)
}

/// Check a version-3 archive against its manifest; returns the problems found.
#[pyfunction]
fn storage_verify_archive(py: Python<'_>, path: PathBuf) -> PyResult<Vec<String>> {
    py.detach(|| verify_archive(&path)).map_err(failure)
}

/// The version-3 manifest of an archive.
#[pyfunction]
fn storage_archive_manifest<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyAny>> {
    let manifest = py.detach(|| archive_manifest(&path)).map_err(failure)?;
    to_py(py, &manifest)
}

/// Row count and row-group count of a frames table.
#[pyfunction]
fn storage_frame_counts(path: PathBuf) -> PyResult<(i64, usize)> {
    frame_counts(Path::new(&path)).map_err(failure)
}

/// Read frames from a `frames.parquet` file with optional filters.
#[pyfunction]
#[pyo3(signature = (path, receiver_id=None, capture_start_ns=None, capture_end_ns=None, columns=None))]
fn storage_read_frames(
    py: Python<'_>,
    path: PathBuf,
    receiver_id: Option<String>,
    capture_start_ns: Option<i64>,
    capture_end_ns: Option<i64>,
    columns: Option<Vec<String>>,
) -> PyResult<ArrowTable> {
    let query = query(receiver_id, capture_start_ns, capture_end_ns, columns);
    py.detach(|| radio_storage::read_frames_with_schema(&path, &query))
        .map(ArrowTable::new)
        .map_err(failure)
}
