//! Read-only access to a session stored as a directory or a ZIP archive.
//!
//! Paths are logical: relative to the session root, with `/` separators and
//! with a trailing `.zst` removed. Zstandard members are decoded transparently.
use crate::error::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Read-only logical file system over one session.
pub trait Vfs: Send + Sync {
    /// Every logical file path, sorted.
    fn files(&self) -> &[String];
    /// Run `visit` on a decoded reader for `path`.
    fn read(&self, path: &str, visit: &mut dyn FnMut(&mut dyn Read) -> Result<()>) -> Result<()>;
    /// Cheap content identity of the whole source, stable across runs.
    fn fingerprint(&self) -> Result<String>;
    /// Size in bytes of the stored member or file behind `path`, before any
    /// Zstandard decoding.
    fn physical_size(&self, path: &str) -> Result<u64>;
    /// Size in bytes of the decoded content of `path`.
    fn logical_size(&self, path: &str) -> Result<u64> {
        let mut size = 0u64;
        self.read(path, &mut |reader| {
            size = std::io::copy(reader, &mut std::io::sink())?;
            Ok(())
        })?;
        Ok(size)
    }
    /// True when `path` exists.
    fn exists(&self, path: &str) -> bool {
        self.files()
            .binary_search_by(|f| f.as_str().cmp(path))
            .is_ok()
    }
    /// Read a whole file into memory.
    fn read_all(&self, path: &str) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.read(path, &mut |reader| {
            reader.read_to_end(&mut out)?;
            Ok(())
        })?;
        Ok(out)
    }
}

fn logical(name: &str) -> (&str, bool) {
    match name.strip_suffix(".zst") {
        Some(stripped) => (stripped, true),
        None => (name, false),
    }
}

/// Open `path` as a session directory or a ZIP archive.
pub fn open(path: &Path) -> Result<Box<dyn Vfs>> {
    if path.is_dir() {
        Ok(Box::new(DirVfs::new(path)?))
    } else if path.is_file() {
        Ok(Box::new(ZipVfs::new(path)?))
    } else {
        Err(Error(format!("no such session: {}", path.display())))
    }
}

/// Session stored as a plain directory.
pub struct DirVfs {
    root: PathBuf,
    files: Vec<String>,
    actual: HashMap<String, (PathBuf, bool)>,
}

impl DirVfs {
    fn new(root: &Path) -> Result<Self> {
        let mut found = Vec::new();
        walk(root, root, &mut found)?;
        let mut actual = HashMap::new();
        for (relative, path) in found {
            let (name, compressed) = logical(&relative);
            // A plain file wins over a `.zst` sibling with the same logical name.
            match actual.get(name) {
                Some((_, false)) if compressed => continue,
                _ => {
                    actual.insert(name.to_string(), (path, compressed));
                }
            }
        }
        let mut files: Vec<String> = actual.keys().cloned().collect();
        files.sort();
        Ok(Self {
            root: root.to_path_buf(),
            files,
            actual,
        })
    }
}

fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            walk(base, &path, out)?;
        } else {
            let relative = path
                .strip_prefix(base)
                .map_err(|e| Error(e.to_string()))?
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((relative, path));
        }
    }
    Ok(())
}

impl Vfs for DirVfs {
    fn files(&self) -> &[String] {
        &self.files
    }

    fn read(&self, path: &str, visit: &mut dyn FnMut(&mut dyn Read) -> Result<()>) -> Result<()> {
        let (actual, compressed) = self
            .actual
            .get(path)
            .ok_or_else(|| Error(format!("missing file {path} in {}", self.root.display())))?;
        let file = BufReader::with_capacity(1 << 20, File::open(actual)?);
        if *compressed {
            visit(&mut zstd::stream::read::Decoder::new(file)?)
        } else {
            let mut file = file;
            visit(&mut file)
        }
    }

    fn physical_size(&self, path: &str) -> Result<u64> {
        let (actual, _) = self
            .actual
            .get(path)
            .ok_or_else(|| Error(format!("missing file {path} in {}", self.root.display())))?;
        Ok(std::fs::metadata(actual)?.len())
    }

    fn logical_size(&self, path: &str) -> Result<u64> {
        let (actual, compressed) = self
            .actual
            .get(path)
            .ok_or_else(|| Error(format!("missing file {path} in {}", self.root.display())))?;
        if *compressed {
            let mut size = 0u64;
            self.read(path, &mut |reader| {
                size = std::io::copy(reader, &mut std::io::sink())?;
                Ok(())
            })?;
            Ok(size)
        } else {
            Ok(std::fs::metadata(actual)?.len())
        }
    }

    fn fingerprint(&self) -> Result<String> {
        conversion_fingerprint(self)
    }
}

/// Session stored as a ZIP archive.
pub struct ZipVfs {
    archive: Mutex<zip::ZipArchive<BufReader<File>>>,
    files: Vec<String>,
    members: HashMap<String, (usize, bool)>,
    /// Decoded sizes recorded in the archive manifest, by logical name.
    logical_sizes: HashMap<String, u64>,
}

impl ZipVfs {
    fn new(path: &Path) -> Result<Self> {
        let mut archive =
            zip::ZipArchive::new(BufReader::with_capacity(1 << 20, File::open(path)?))?;
        let mut members = HashMap::new();
        let mut plain_sizes = HashMap::new();
        for index in 0..archive.len() {
            let member = archive.by_index_raw(index)?;
            if member.is_dir() {
                continue;
            }
            let name = member.name()?.to_string();
            let (logical_name, compressed) = logical(&name);
            if !compressed {
                plain_sizes.insert(logical_name.to_string(), member.size());
            }
            members.insert(logical_name.to_string(), (index, compressed));
        }
        let mut logical_sizes = plain_sizes;
        if let Some((index, false)) = members.get("manifest.json").copied() {
            let mut bytes = Vec::new();
            archive.by_index(index)?.read_to_end(&mut bytes)?;
            if let Ok(manifest) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(entries) = manifest["members"].as_array()
            {
                for entry in entries {
                    if let (Some(name), Some(size)) =
                        (entry["logical"].as_str(), entry["logical_bytes"].as_u64())
                    {
                        logical_sizes.insert(name.to_string(), size);
                    }
                }
            }
        }
        let mut files: Vec<String> = members.keys().cloned().collect();
        files.sort();
        Ok(Self {
            archive: Mutex::new(archive),
            files,
            members,
            logical_sizes,
        })
    }
}

impl Vfs for ZipVfs {
    fn files(&self) -> &[String] {
        &self.files
    }

    fn read(&self, path: &str, visit: &mut dyn FnMut(&mut dyn Read) -> Result<()>) -> Result<()> {
        let (index, compressed) = *self
            .members
            .get(path)
            .ok_or_else(|| Error(format!("missing member {path}")))?;
        let mut archive = self
            .archive
            .lock()
            .map_err(|_| Error("archive lock poisoned".into()))?;
        let member = archive.by_index(index)?;
        if compressed {
            visit(&mut zstd::stream::read::Decoder::new(member)?)
        } else {
            let mut member = member;
            visit(&mut member)
        }
    }

    fn physical_size(&self, path: &str) -> Result<u64> {
        let (index, _) = *self
            .members
            .get(path)
            .ok_or_else(|| Error(format!("missing member {path}")))?;
        let mut archive = self
            .archive
            .lock()
            .map_err(|_| Error("archive lock poisoned".into()))?;
        Ok(archive.by_index_raw(index)?.size())
    }

    fn logical_size(&self, path: &str) -> Result<u64> {
        if let Some(size) = self.logical_sizes.get(path) {
            return Ok(*size);
        }
        let mut size = 0u64;
        self.read(path, &mut |reader| {
            size = std::io::copy(reader, &mut std::io::sink())?;
            Ok(())
        })?;
        Ok(size)
    }

    fn fingerprint(&self) -> Result<String> {
        conversion_fingerprint(self)
    }
}

/// Identity of everything the frame conversion reads.
///
/// It covers the logical name and decoded size of every transport file (the
/// journals only grow, so size identifies their content) and the session's
/// immutable identity: the first line of `session.log.jsonl`, or `session.json`
/// of a schema-2 session. Paths are taken relative to the session root, so a
/// session folder and the archive sealed from it share one fingerprint and
/// therefore one set of derived tables. Video, reviews and later log events do
/// not affect the frames and are left out.
pub fn conversion_fingerprint(vfs: &dyn Vfs) -> Result<String> {
    let prefix = session_prefix(vfs);
    let mut hash = Sha256::new();
    hash.update(b"session-fingerprint-v2\n");
    let transport = format!("{prefix}transport/");
    for name in vfs.files() {
        if let Some(rest) = name.strip_prefix(&transport) {
            hash.update(format!("transport/{rest}\t{}\n", vfs.logical_size(name)?));
        }
    }
    let log = format!("{prefix}{}", crate::source::SESSION_LOG);
    let manifest = format!("{prefix}session.json");
    if vfs.exists(&log) {
        hash.update(b"log\n");
        hash.update(crate::source::first_line(vfs, &log)?);
    } else if vfs.exists(&manifest) {
        hash.update(b"manifest\n");
        hash.update(vfs.read_all(&manifest)?);
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Logical session root inside a source: archives wrap the session in `original/`.
pub fn session_prefix(vfs: &dyn Vfs) -> &'static str {
    if vfs.exists("original/session.json") || vfs.exists("original/session.log.jsonl") {
        "original/"
    } else {
        ""
    }
}

/// Read a recording file as logical bytes, independent of disk compression.
///
/// `path` may name the plain file or the logical name of a `<path>.zst`
/// sibling. Concatenated independent Zstandard frames are decoded in order. A
/// truncated final frame is an error, so a crash mid-write is never mistaken
/// for a complete recording.
pub fn read_file(path: &Path) -> Result<Vec<u8>> {
    let (actual, compressed) = if path.exists() {
        let compressed = path.extension().is_some_and(|ext| ext == "zst");
        (path.to_path_buf(), compressed)
    } else {
        let mut name = path.as_os_str().to_os_string();
        name.push(".zst");
        (PathBuf::from(name), true)
    };
    let file = File::open(&actual)
        .map_err(|error| Error(format!("cannot read {}: {error}", actual.display())))?;
    let mut out = Vec::new();
    if compressed {
        zstd::stream::read::Decoder::new(BufReader::new(file))?
            .read_to_end(&mut out)
            .map_err(|error| Error(format!("{}: {error}", actual.display())))?;
    } else {
        BufReader::new(file).read_to_end(&mut out)?;
    }
    Ok(out)
}
