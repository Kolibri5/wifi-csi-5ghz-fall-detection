//! Session storage: read raw journals and write typed tables.
pub use arrow_array;
pub use arrow_schema;

pub mod archive;
pub mod convert;
pub mod error;
pub mod read;
pub mod schema;
pub mod source;
pub mod store;
pub mod verify;
pub mod vfs;

pub use archive::{
    ArchiveOptions, MigrateOptions, MigrationReport, archive_manifest, extract_archive,
    migrate_archive, tables_differences, verify_archive, write_archive, write_archive_with,
};
pub use convert::{ConversionReport, ConvertOptions, convert_frames, convert_session};
pub use error::{Error, Result};
pub use read::{FrameQuery, frame_counts, read_frames, read_frames_with_schema};
pub use source::{
    SESSION_LOG, extract_session_file, read_session_file, session_files, session_info,
};
pub use store::{
    EnsureStage, FrameStore, Table, convert_session_locked, ensure_frames, tables_current,
};
pub use verify::{VerifyReport, verify_against_source, verify_dir};
