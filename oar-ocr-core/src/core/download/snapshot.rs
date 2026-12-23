//! Immutable repository snapshot downloads from ModelScope and Hugging Face.
//!
//! Snapshots live under `$OAR_HOME/models/<org>/<name>/<commit>` (`$OAR_HOME`
//! defaults to `~/.oar`). Each requested revision is resolved to an immutable
//! commit first, staged into `<commit>.partial` across retries, verified
//! against the hash and byte size advertised by the source API, and
//! atomically published via `fs::rename`. Inference subsets
//! can extend an existing commit with additional verified files. A subset
//! becomes usable once all of its requested paths are present.

use super::{cache_dir, encode_hex, sha256_file};
use crate::core::errors::OCRError;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where model repository snapshots are downloaded from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DownloadSource {
    /// ModelScope (`www.modelscope.cn`), the default.
    #[default]
    ModelScope,
    /// Hugging Face (`huggingface.co`).
    HuggingFace,
}

impl DownloadSource {
    /// Directory under `refs/` that records this source's resolutions.
    fn ref_dir(self) -> &'static str {
        match self {
            Self::ModelScope => "modelscope",
            Self::HuggingFace => "huggingface",
        }
    }

    /// The revision downloaded when none is pinned in the request.
    fn default_revision(self) -> &'static str {
        match self {
            Self::ModelScope => "master",
            Self::HuggingFace => "main",
        }
    }

    /// Resolves a revision (branch, tag, or commit) to its commit id.
    fn resolve_url(self, repo: &str, revision: &str) -> String {
        match self {
            // ModelScope's commits endpoint resolves the revision through
            // `Ref`; a `Revision` parameter is silently ignored there and
            // always yields the default branch's head.
            Self::ModelScope => format!(
                "https://www.modelscope.cn/api/v1/models/{}/commits?Ref={}&PageSize=1",
                encode_path(repo),
                encode_component(revision)
            ),
            Self::HuggingFace => format!(
                "https://huggingface.co/api/models/{}/revision/{}",
                encode_path(repo),
                encode_component(revision)
            ),
        }
    }

    fn files_url(self, repo: &str, revision: &str) -> String {
        match self {
            Self::ModelScope => format!(
                "https://www.modelscope.cn/api/v1/models/{}/repo/files?Revision={}&Recursive=true",
                encode_path(repo),
                encode_component(revision)
            ),
            Self::HuggingFace => format!(
                "https://huggingface.co/api/models/{}/tree/{}?recursive=true",
                encode_path(repo),
                encode_component(revision)
            ),
        }
    }

    fn file_url(self, repo: &str, revision: &str, path: &str) -> String {
        match self {
            Self::ModelScope => format!(
                "https://www.modelscope.cn/api/v1/models/{}/repo?Revision={}&FilePath={}",
                encode_path(repo),
                encode_component(revision),
                encode_path(path)
            ),
            Self::HuggingFace => format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                encode_path(repo),
                encode_component(revision),
                encode_path(path)
            ),
        }
    }
}

/// Percent-encodes one URL component; only unreserved characters pass through.
fn encode_component(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => {
                out.push('%');
                out.push(HEX[(byte >> 4) as usize] as char);
                out.push(HEX[(byte & 0xf) as usize] as char);
            }
        }
    }
    out
}

/// Encodes a multi-segment path (repo id, revision like `refs/pr/123`, or a
/// file path), keeping `/` separators literal.
fn encode_path(value: &str) -> String {
    value
        .split('/')
        .map(encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

#[derive(Deserialize)]
struct ModelScopeCommits {
    #[serde(rename = "Data")]
    data: ModelScopeCommitData,
}

#[derive(Deserialize)]
struct ModelScopeCommitData {
    #[serde(rename = "Commit")]
    commits: Vec<ModelScopeCommit>,
}

#[derive(Deserialize)]
struct ModelScopeCommit {
    #[serde(rename = "Id")]
    id: String,
}

#[derive(Deserialize)]
struct HuggingFaceRevision {
    sha: String,
}

/// One file in a repo snapshot.
#[derive(Debug, PartialEq, Eq)]
struct SnapshotFile {
    path: String,
    /// Advertised byte size when reported by the source API.
    size: Option<u64>,
    /// SHA-256 of the contents when the source API publishes it.
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct ModelScopeListing {
    #[serde(rename = "Data")]
    data: ModelScopeData,
}

#[derive(Deserialize)]
struct ModelScopeData {
    #[serde(rename = "Files")]
    files: Vec<ModelScopeEntry>,
}

#[derive(Deserialize)]
struct ModelScopeEntry {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "Sha256")]
    sha256: Option<String>,
    #[serde(rename = "Size")]
    size: u64,
    #[serde(rename = "Type", default)]
    kind: String,
}

#[derive(Deserialize)]
struct HuggingFaceEntry {
    path: String,
    size: Option<u64>,
    lfs: Option<HuggingFaceLfs>,
    #[serde(rename = "type", default)]
    kind: String,
}

#[derive(Deserialize)]
struct HuggingFaceLfs {
    oid: Option<String>,
}

/// Parses a ModelScope `repo/files` listing into snapshot files, plus the raw
/// entry count including filtered tree entries (ModelScope truncates raw entries).
fn parse_modelscope_listing(body: &str) -> Result<(Vec<SnapshotFile>, usize), OCRError> {
    let listing: ModelScopeListing = serde_json::from_str(body).map_err(|error| {
        OCRError::config_error(format!("parse ModelScope file listing: {error}"))
    })?;
    let raw_entries = listing.data.files.len();
    let files = listing
        .data
        .files
        .into_iter()
        .filter(|entry| entry.kind == "blob")
        .map(|entry| SnapshotFile {
            path: entry.path,
            size: Some(entry.size),
            sha256: entry.sha256,
        })
        .collect();
    Ok((files, raw_entries))
}

/// Parses a Hugging Face `tree` listing into snapshot files.
fn parse_huggingface_listing(body: &str) -> Result<Vec<SnapshotFile>, OCRError> {
    let entries: Vec<HuggingFaceEntry> = serde_json::from_str(body).map_err(|error| {
        OCRError::config_error(format!("parse Hugging Face file listing: {error}"))
    })?;
    Ok(entries
        .into_iter()
        .filter(|entry| entry.kind == "file")
        .map(|entry| SnapshotFile {
            path: entry.path,
            size: entry.size,
            sha256: entry.lfs.and_then(|lfs| lfs.oid),
        })
        .collect())
}

/// Maps a repo ID to the directory holding its commit snapshots.
fn snapshot_base(root: &Path, repo: &str) -> Result<PathBuf, OCRError> {
    validate_repo_id(repo)?;
    let (org, name) = repo.split_once('/').expect("validated ids split once");
    Ok(root.join("models").join(org).join(name))
}

/// Commit ids are hex strings from the source APIs; anything else would be
/// joined into the cache path unchecked.
fn validate_commit(commit: &str) -> Result<(), OCRError> {
    let hex =
        (40..=64).contains(&commit.len()) && commit.bytes().all(|byte| byte.is_ascii_hexdigit());
    hex.then_some(()).ok_or_else(|| {
        OCRError::config_error(format!("source returned a non-hex commit id {commit:?}"))
    })
}

/// Validates a repository id before it becomes a filesystem path: exactly two
/// non-empty `<org>/<name>` segments, neither `.` nor `..`, no backslash, no
/// colons, and not absolute.
fn validate_repo_id(repo: &str) -> Result<(), OCRError> {
    let invalid = || {
        OCRError::config_error(format!(
            "model id {repo:?} is not an <org>/<name> repository id"
        ))
    };
    if repo.is_empty() || repo.contains('\\') || repo.starts_with('/') {
        return Err(invalid());
    }
    let mut segments = repo.split('/');
    match [segments.next(), segments.next(), segments.next()] {
        [Some(org), Some(name), None]
            if !org.is_empty()
                && !name.is_empty()
                && !matches!(org, "." | "..")
                && !matches!(name, "." | "..") =>
        {
            if segments_contain_colon(repo) || !components_are_normal(repo) {
                return Err(invalid());
            }
            Ok(())
        }
        _ => Err(invalid()),
    }
}

fn segments_contain_colon(path: &str) -> bool {
    path.split('/').any(|segment| segment.contains(':'))
}

fn components_are_normal(path: &str) -> bool {
    Path::new(path)
        .components()
        .all(|component| matches!(component, std::path::Component::Normal(_)))
}

/// ModelScope's `repo/files` endpoint silently truncates at this many entries.
const MODELSCOPE_LISTING_LIMIT: usize = 3_000;
const DOWNLOAD_RETRIES: u32 = 3;
const READ_BUFFER_BYTES: usize = 64 * 1024;
const CONNECT_TIMEOUT_SECS: u64 = 30;
/// How long to wait for response headers; body reads are unbounded so multi-GB
/// shards survive slow links.
const RESPONSE_HEADER_TIMEOUT_SECS: u64 = 60;

/// Download a model repository snapshot into `$OAR_HOME/models/<org>/<name>/<commit>`.
///
/// `revision: None` selects the source's default branch (`main` for Hugging Face,
/// `master` for ModelScope). If revision resolution fails, a previously cached
/// snapshot for that revision is reused when present. No repository code is executed.
pub fn download_snapshot(
    source: DownloadSource,
    repo: &str,
    revision: Option<&str>,
) -> Result<PathBuf, OCRError> {
    download_snapshot_from(source, repo, repo, revision, &[])
}

/// Different inference variants can share one immutable commit. A directory
/// alone does not establish that the requested variant has been downloaded.
fn snapshot_ready(dir: &Path, required: &[&str]) -> bool {
    dir.is_dir() && required.iter().all(|path| dir.join(path).is_file())
}

// The snapshot lock serializes writers. New variants only add verified files,
// so existing readers can continue using their subset throughout publication.
fn publish_subset(staging: &Path, dir: &Path, required: &[&str]) -> io::Result<()> {
    for name in required {
        let target = dir.join(name);
        if !target.is_file() {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::rename(staging.join(name), target)?;
        }
    }
    Ok(())
}

/// Download a repository snapshot from `remote_repo` on `source` and cache it
/// under `cache_repo`. When `required` is non-empty, only those relative paths
/// are fetched and cached under an `inference/` subdirectory unless a full
/// snapshot for the pinned commit already exists.
pub fn download_snapshot_from(
    source: DownloadSource,
    cache_repo: &str,
    remote_repo: &str,
    revision: Option<&str>,
    required: &[&str],
) -> Result<PathBuf, OCRError> {
    validate_repo_id(remote_repo)?;
    for name in required {
        validate_listed_path(name)?;
    }
    let revision = revision.unwrap_or_else(|| source.default_revision());
    let mut base = snapshot_base(&cache_dir(), cache_repo)?;
    if !required.is_empty() {
        if validate_commit(revision).is_ok() && snapshot_ready(&base.join(revision), required) {
            return Ok(base.join(revision));
        }
        base = base.join("inference");
    }
    fs::create_dir_all(&base).map_err(|error| {
        OCRError::Io(io::Error::new(
            error.kind(),
            format!("create snapshot directory `{}`: {}", base.display(), error),
        ))
    })?;

    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_recv_response(Some(Duration::from_secs(RESPONSE_HEADER_TIMEOUT_SECS)))
        .build()
        .new_agent();

    if validate_commit(revision).is_ok() && snapshot_ready(&base.join(revision), required) {
        record_commit(&base, source, revision, revision);
        return Ok(base.join(revision));
    }
    let commit = match resolve_commit(&agent, source, remote_repo, revision) {
        Ok(commit) => commit,
        Err(error) => {
            if let Some(recorded) = recorded_commit(&base, source, revision)
                && snapshot_ready(&base.join(&recorded), required)
            {
                tracing::warn!(
                    repo = cache_repo,
                    revision,
                    commit = %recorded,
                    "revision resolution failed; reusing the recorded snapshot"
                );
                return Ok(base.join(recorded));
            }
            return Err(error);
        }
    };
    let dir = base.join(&commit);
    if snapshot_ready(&dir, required) {
        record_commit(&base, source, revision, &commit);
        return Ok(dir);
    }
    let _lock = SnapshotLock::acquire(&base)?;
    if snapshot_ready(&dir, required) {
        record_commit(&base, source, revision, &commit);
        return Ok(dir);
    }
    let mut files = list_files(&agent, source, remote_repo, &commit)?;
    if !required.is_empty() {
        files.retain(|file| required.contains(&file.path.as_str()));
        for &name in required {
            if !files.iter().any(|file| file.path == name) {
                return Err(OCRError::config_error(format!(
                    "{cache_repo} at {commit} is missing {name}"
                )));
            }
        }
    }
    stage_snapshot(&agent, remote_repo, &dir, &files, required, |path| {
        source.file_url(remote_repo, &commit, path)
    })?;
    record_commit(&base, source, revision, &commit);
    Ok(dir)
}

/// Called under SnapshotLock. Only files verified for the current listing
/// may travel with a directory rename, even after a different subset failed.
fn stage_snapshot(
    agent: &ureq::Agent,
    repo: &str,
    dir: &Path,
    files: &[SnapshotFile],
    required: &[&str],
    file_url: impl Fn(&str) -> String,
) -> Result<(), OCRError> {
    let staging = dir.with_extension("partial");
    let mut listed = HashSet::new();
    for file in files {
        validate_listed_path(&file.path)?;
        listed.insert(staging.join(&file.path));
    }
    fs::create_dir_all(&staging)?;
    if staging.is_symlink() {
        return Err(OCRError::config_error(
            "snapshot staging directory is a symlink",
        ));
    }
    clean_staging(&staging, &listed)?;
    for file in files {
        if !required.is_empty() && dir.join(&file.path).is_file() {
            continue;
        }
        ensure_file(agent, repo, &file_url(&file.path), &staging, file)?;
    }
    if !required.is_empty() && dir.is_dir() {
        let guard = TempDirGuard::new(staging);
        if let Err(error) = publish_subset(guard.path(), dir, required) {
            guard.disarm();
            return Err(error.into());
        }
    } else {
        fs::rename(&staging, dir).map_err(|error| {
            OCRError::Io(io::Error::new(
                error.kind(),
                format!(
                    "publish `{}` -> `{}`: {}",
                    staging.display(),
                    dir.display(),
                    error
                ),
            ))
        })?;
    }
    Ok(())
}

fn clean_staging(dir: &Path, listed: &HashSet<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            clean_staging(&path, listed)?;
            if path.read_dir()?.next().is_none() {
                fs::remove_dir(path)?;
            }
        } else if !kind.is_file() || !listed.contains(&path) {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn recorded_commit(base: &Path, source: DownloadSource, revision: &str) -> Option<String> {
    let path = base
        .join("refs")
        .join(source.ref_dir())
        .join(encode_component(revision));
    let recorded = fs::read_to_string(path).ok()?;
    let commit = recorded.trim();
    validate_commit(commit).is_ok().then(|| commit.to_string())
}

fn record_commit(base: &Path, source: DownloadSource, revision: &str, commit: &str) {
    let refs = base.join("refs").join(source.ref_dir());
    if let Err(error) = fs::create_dir_all(&refs)
        .and_then(|()| fs::write(refs.join(encode_component(revision)), commit))
    {
        tracing::debug!(error = %error, "failed to record the resolved revision");
    }
}

fn resolve_commit(
    agent: &ureq::Agent,
    source: DownloadSource,
    repo: &str,
    revision: &str,
) -> Result<String, OCRError> {
    let url = source.resolve_url(repo, revision);
    let response = agent.get(&url).call().map_err(|error| {
        let base = format!("resolve {repo} revision {revision} on {source:?}: {error}");
        if matches!(&error, ureq::Error::StatusCode(404)) {
            OCRError::config_error(format!(
                "{base}; the repository or revision is not published on the selected source — \
                 try DownloadSource::HuggingFace or DownloadSource::ModelScope"
            ))
        } else {
            OCRError::Io(io::Error::other(base))
        }
    })?;
    let body = response
        .into_body()
        .read_to_string()
        .map_err(|error| OCRError::Io(io::Error::other(format!("read {url}: {error}"))))?;
    let commit = match source {
        DownloadSource::ModelScope => {
            let commits: ModelScopeCommits = serde_json::from_str(&body).map_err(|error| {
                OCRError::config_error(format!("parse ModelScope commits: {error}"))
            })?;
            commits
                .data
                .commits
                .into_iter()
                .next()
                .map(|commit| commit.id)
                .ok_or_else(|| {
                    OCRError::config_error("ModelScope returned no commit for the revision")
                })?
        }
        DownloadSource::HuggingFace => {
            let revision: HuggingFaceRevision = serde_json::from_str(&body).map_err(|error| {
                OCRError::config_error(format!("parse Hugging Face revision: {error}"))
            })?;
            revision.sha
        }
    };
    validate_commit(&commit)?;
    Ok(commit)
}

fn list_files(
    agent: &ureq::Agent,
    source: DownloadSource,
    repo: &str,
    revision: &str,
) -> Result<Vec<SnapshotFile>, OCRError> {
    let mut url = source.files_url(repo, revision);
    let mut files = Vec::new();
    loop {
        let response = agent
            .get(&url)
            .call()
            .map_err(|error| listing_error(source, repo, error))?;
        let next = response
            .headers()
            .get("link")
            .and_then(|value| value.to_str().ok())
            .and_then(next_page)
            .map(str::to_string);
        let body = response
            .into_body()
            .read_to_string()
            .map_err(|error| OCRError::Io(io::Error::other(format!("read {url}: {error}"))))?;
        let page = match source {
            DownloadSource::ModelScope => {
                let (files, raw_entries) = parse_modelscope_listing(&body)?;
                if raw_entries >= MODELSCOPE_LISTING_LIMIT {
                    return Err(OCRError::config_error(format!(
                        "ModelScope listing for {repo} returned {raw_entries} entries and may \
                         be truncated; refusing to publish an incomplete snapshot"
                    )));
                }
                files
            }
            DownloadSource::HuggingFace => parse_huggingface_listing(&body)?,
        };
        files.extend(page);
        match next {
            Some(next_url) => url = next_url,
            None => return Ok(files),
        }
    }
}

fn next_page(link: &str) -> Option<&str> {
    link.split(',').find_map(|part| {
        let (url, rel) = part.split_once(';')?;
        rel.trim()
            .eq_ignore_ascii_case("rel=\"next\"")
            .then(|| url.trim().trim_start_matches('<').trim_end_matches('>'))
    })
}

fn listing_error(source: DownloadSource, repo: &str, error: ureq::Error) -> OCRError {
    let base = format!("list {repo} files on {source:?}: {error}");
    if matches!(&error, ureq::Error::StatusCode(404)) {
        return OCRError::config_error(format!(
            "{base}; the repository is not published under this id on the selected source — \
             try DownloadSource::HuggingFace or DownloadSource::ModelScope"
        ));
    }
    OCRError::Io(io::Error::other(base))
}

fn ensure_file(
    agent: &ureq::Agent,
    repo: &str,
    url: &str,
    staging: &Path,
    file: &SnapshotFile,
) -> Result<(), OCRError> {
    let target = staging.join(&file.path);
    // Keep transfer files outside the tree that will be published. A repo
    // can itself contain names such as "weights.part".
    let part = part_path(staging, file);
    if target.try_exists()? {
        if file.reusable(&target)? {
            return Ok(());
        }
        fs::remove_file(&target)?;
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            OCRError::Io(io::Error::new(
                error.kind(),
                format!("create `{}`: {}", parent.display(), error),
            ))
        })?;
    }

    let mut last_error: Option<OCRError> = None;
    for attempt in 1..=DOWNLOAD_RETRIES {
        tracing::info!(repo, file = %file.path, size = ?file.size, attempt, "downloading checkpoint file");
        match download_attempt(agent, url, file, &part, &target) {
            Ok(()) => return Ok(()),
            Err(error) => {
                tracing::warn!(repo, file = %file.path, attempt, error = %error, "download attempt failed");
                last_error = Some(error);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| {
        OCRError::config_error(format!("download of `{}` failed after retries", file.path))
    }))
}

fn validate_listed_path(path: &str) -> Result<(), OCRError> {
    let invalid = || {
        OCRError::config_error(format!(
            "listed file path {path:?} is not relative and simple"
        ))
    };
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return Err(invalid());
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(invalid());
        }
    }
    if segments_contain_colon(path) || !components_are_normal(path) {
        return Err(invalid());
    }
    Ok(())
}

fn part_path(staging: &Path, file: &SnapshotFile) -> PathBuf {
    let key = encode_hex(&Sha256::digest(file.path.as_bytes()));
    staging.with_extension(format!("{key}.part"))
}

impl SnapshotFile {
    fn verifiable(&self) -> bool {
        self.size.is_some() || self.sha256.is_some()
    }

    // A mismatch calls for a fresh download. A local I/O error should
    // leave the existing bytes intact.
    fn reusable(&self, path: &Path) -> Result<bool, OCRError> {
        if !self.verifiable() {
            return Ok(false);
        }
        match self.verify(path, None) {
            Ok(()) => Ok(true),
            Err(OCRError::ConfigError { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    // A fresh 200 can be hashed inline. Reused and resumed files must
    // instead be hashed from byte zero, including any previously saved prefix.
    fn verify(&self, path: &Path, streamed: Option<Sha256>) -> Result<(), OCRError> {
        if let Some(expected) = self.size {
            let actual = fs::metadata(path)?.len();
            if actual != expected {
                return Err(OCRError::config_error(format!(
                    "`{}` is {actual} bytes but the source lists {expected}",
                    self.path
                )));
            }
        }
        if let Some(expected) = &self.sha256 {
            let actual = match streamed {
                Some(hasher) => encode_hex(&hasher.finalize()),
                None => sha256_file(path)?,
            };
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(OCRError::config_error(format!(
                    "sha256 mismatch for `{}`: expected {expected}, got {actual}",
                    self.path
                )));
            }
        }
        Ok(())
    }
}

struct SnapshotLock {
    file: File,
}

impl SnapshotLock {
    fn acquire(dir: &Path) -> Result<Self, OCRError> {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let path = dir.with_file_name(format!("{name}.lock"));
        let file = File::create(&path).map_err(|error| {
            OCRError::Io(io::Error::new(
                error.kind(),
                format!("create `{}`: {}", path.display(), error),
            ))
        })?;
        file.lock().map_err(|error| {
            OCRError::Io(io::Error::other(format!(
                "lock `{}`: {}",
                path.display(),
                error
            )))
        })?;
        Ok(Self { file })
    }
}

impl Drop for SnapshotLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Cleans up after subset publication. Disarm on failure to retain pending files.
struct TempDirGuard {
    path: Option<PathBuf>,
}

impl TempDirGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("guard already disarmed")
    }

    fn disarm(mut self) {
        self.path = None;
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

/// Exclusive end and full length for a contiguous response. A server may
/// cap the number of bytes returned by an open-ended range request.
fn content_range(header: &str, offset: u64, size: Option<u64>) -> Option<(u64, u64)> {
    let (unit, range) = header.split_once(' ')?;
    let (range, total) = range.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let end = end.parse::<u64>().ok()?.checked_add(1)?;
    if !unit.eq_ignore_ascii_case("bytes") || start.parse::<u64>().ok()? != offset || end <= offset
    {
        return None;
    }
    let total = if total == "*" {
        size.unwrap_or(end)
    } else {
        total.parse::<u64>().ok()?
    };
    (end <= total && size.is_none_or(|size| size == total)).then_some((end, total))
}

fn download_attempt(
    agent: &ureq::Agent,
    url: &str,
    file: &SnapshotFile,
    part: &Path,
    target: &Path,
) -> Result<(), OCRError> {
    let mut offset = match fs::symlink_metadata(part) {
        // A previous process may have stopped between the last write and rename.
        Ok(meta) if meta.is_file() && file.size == Some(meta.len()) && file.reusable(part)? => {
            File::options().write(true).open(part)?.sync_all()?;
            return Ok(fs::rename(part, target)?);
        }
        Ok(meta)
            if meta.is_file()
                && file.verifiable()
                && file.size.is_none_or(|size| meta.len() < size)
                && meta.len() > 0 =>
        {
            meta.len()
        }
        Ok(_) => {
            fs::remove_file(part)?;
            0
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e.into()),
    };
    let mut buffer = vec![0u8; READ_BUFFER_BYTES];
    let mut expected_size = file.size;
    let hasher = loop {
        let mut request = agent.get(url).header("Accept-Encoding", "identity");
        if offset > 0 {
            request = request.header("Range", format!("bytes={offset}-"));
        }
        let response = match request.call() {
            Ok(response) if response.status() == 200 => {
                if offset > 0 {
                    fs::remove_file(part)?;
                    offset = 0;
                }
                Some((response, file.size.map(|size| (size, size))))
            }
            Ok(response) if response.status() == 206 && offset > 0 => {
                let range = response
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| content_range(v, offset, expected_size));
                range.map(|range| (response, Some(range)))
            }
            Err(ureq::Error::StatusCode(416)) if offset > 0 => None,
            Err(error) => return Err(io::Error::other(format!("GET {url}: {error}")).into()),
            Ok(response) => {
                return Err(io::Error::other(format!(
                    "GET {url}: unexpected {}",
                    response.status()
                ))
                .into());
            }
        };
        let Some((response, range)) = response else {
            // An unsatisfiable or inconsistent range gets one fresh GET.
            fs::remove_file(part)?;
            offset = 0;
            continue;
        };
        let hasher = write_body(
            response.into_body().into_reader(),
            file,
            part,
            offset,
            range,
            &mut buffer,
        )?;
        // content_range guarantees end > offset and write_body checks
        // that we reached end. A capped response costs no error retry.
        if let Some((end, total)) = range
            && end < total
        {
            offset = end;
            expected_size = Some(total);
            continue;
        }
        break hasher;
    };
    if let Err(error) = file.verify(part, hasher) {
        if matches!(error, OCRError::ConfigError { .. }) {
            fs::remove_file(part)?;
        }
        return Err(error);
    }
    fs::rename(part, target)?;
    Ok(())
}

fn write_body(
    mut body: impl Read,
    file: &SnapshotFile,
    part: &Path,
    offset: u64,
    range: Option<(u64, u64)>,
    buffer: &mut [u8],
) -> Result<Option<Sha256>, OCRError> {
    let mut handle = if offset > 0 {
        File::options().append(true).open(part)?
    } else {
        File::create_new(part)?
    };
    let mut hasher = (offset == 0 && file.sha256.is_some()).then(Sha256::new);
    let mut written = offset;
    loop {
        let read = body.read(buffer).map_err(|error| {
            OCRError::Io(io::Error::other(format!(
                "read body for `{}`: {}",
                file.path, error
            )))
        })?;
        if read == 0 {
            break;
        }
        written += read as u64;
        if range.is_some_and(|(end, _)| written > end) {
            drop(handle);
            fs::remove_file(part)?;
            return Err(io::Error::other(format!("oversized response for `{}`", file.path)).into());
        }
        if let Some(hasher) = &mut hasher {
            hasher.update(&buffer[..read]);
        }
        handle.write_all(&buffer[..read])?;
    }
    if let Some((end, _)) = range
        && written < end
    {
        return Err(io::Error::other(format!(
            "incomplete response for `{}` ({written}/{end} bytes)",
            file.path
        ))
        .into());
    }
    if range.is_none_or(|(end, total)| end == total) {
        handle.sync_all()?;
    }
    Ok(hasher)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::time::Instant;

    const FULL: &str = "200 OK\r\nContent-Length: 6\r\n\r\nabcdef";
    const TAIL: &str =
        "206 Partial Content\r\nContent-Range: bytes 3-5/6\r\nContent-Length: 3\r\n\r\ndef";

    fn shard(name: &str) -> SnapshotFile {
        SnapshotFile {
            path: name.into(),
            size: Some(6),
            sha256: Some(encode_hex(&Sha256::digest(b"abcdef"))),
        }
    }

    // Each expected GET names its path, optional Range offset and raw response.
    fn with_server(script: &[(&str, Option<u64>, &str)], test: impl FnOnce(&ureq::Agent, &str)) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let timeout = Duration::from_secs(5);
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(timeout))
            .build()
            .new_agent();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                listener.set_nonblocking(true).unwrap();
                for &(path, offset, reply) in script {
                    let start = Instant::now();
                    let mut stream = loop {
                        match listener.accept() {
                            Ok((stream, _)) => break stream,
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                assert!(start.elapsed() < timeout, "missing GET {path}");
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            Err(e) => panic!("{e}"),
                        }
                    };
                    stream.set_nonblocking(false).unwrap();
                    stream.set_read_timeout(Some(timeout)).unwrap();
                    let mut lines = BufReader::new(&stream).lines().map(Result::unwrap);
                    assert_eq!(lines.next().unwrap(), format!("GET /{path} HTTP/1.1"));
                    let range = lines.take_while(|line| !line.is_empty()).find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("range")
                            .then(|| value.trim().to_owned())
                    });
                    assert_eq!(range, offset.map(|n| format!("bytes={n}-")));
                    write!(stream, "HTTP/1.1 {reply}").unwrap();
                }
            });
            test(&agent, &base);
        });
    }

    #[test]
    fn retry_reuses_verified_shards_and_publishes_only_the_listing() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("commit");
        let staging = dir.with_extension("partial");
        let files = [shard("sub/a"), shard("b")];
        let mut script = vec![("sub/a", None, FULL)];
        for _ in 0..DOWNLOAD_RETRIES {
            script.push(("b", None, "503 Unavailable\r\nContent-Length: 0\r\n\r\n"));
        }
        script.push(("b", None, FULL));
        with_server(&script, |agent, base| {
            let run = || {
                stage_snapshot(agent, "org/repo", &dir, &files, &[], |p| {
                    format!("{base}/{p}")
                })
            };
            assert!(run().is_err());
            assert!(!dir.exists());
            assert_eq!(fs::read(staging.join("sub/a")).unwrap(), b"abcdef");
            fs::write(staging.join("sub/stale.part"), "unused").unwrap();
            run().unwrap();
        });
        assert!(snapshot_ready(&dir, &["sub/a", "b"]));
        assert!(!dir.join("sub/stale.part").exists());
        assert!(!staging.exists());
    }

    #[test]
    fn completed_parts_are_verified_before_recovery() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("commit");
        let staging = dir.with_extension("partial");
        let files = [shard("complete"), shard("corrupt")];
        fs::write(part_path(&staging, &files[0]), b"abcdef").unwrap();
        fs::write(part_path(&staging, &files[1]), b"broken").unwrap();
        // Only the same-length file whose hash fails should issue a GET.
        with_server(&[("corrupt", None, FULL)], |agent, base| {
            stage_snapshot(agent, "org/repo", &dir, &files, &[], |p| {
                format!("{base}/{p}")
            })
            .unwrap();
        });
        for file in &files {
            assert_eq!(fs::read(dir.join(&file.path)).unwrap(), b"abcdef");
            assert!(!part_path(&staging, file).exists());
        }
    }

    #[test]
    fn interrupted_body_resumes_and_checks_the_entire_file() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("commit");
        let files = [shard("weights")];
        let part = part_path(&dir.with_extension("partial"), &files[0]);
        // One interruption followed by more successful segments than DOWNLOAD_RETRIES.
        let segments: Vec<_> = "bcdef".chars().zip(1..).map(|(byte, i)| {
            format!("206 Partial Content\r\nContent-Range: bytes {i}-{i}/6\r\nContent-Length: 1\r\n\r\n{byte}")
        }).collect();
        let mut script = vec![("weights", None, "200 OK\r\nContent-Length: 6\r\n\r\na")];
        script.extend(
            segments
                .iter()
                .zip(1..)
                .map(|(reply, i)| ("weights", Some(i), reply.as_str())),
        );
        with_server(&script, |agent, base| {
            stage_snapshot(agent, "org/repo", &dir, &files, &[], |p| {
                format!("{base}/{p}")
            })
            .unwrap();
        });
        assert_eq!(fs::read(dir.join("weights")).unwrap(), b"abcdef");
        assert!(!part.exists());

        // A body that stops before its advertised end still costs a retry.
        let target = root.path().join("bad");
        fs::write(&part, b"abc").unwrap();
        let short =
            "206 Partial Content\r\nContent-Range: bytes 3-4/6\r\nContent-Length: 1\r\n\r\nd";
        with_server(&[("weights", Some(3), short)], |agent, base| {
            let err =
                download_attempt(agent, &format!("{base}/weights"), &files[0], &part, &target)
                    .unwrap_err();
            assert!(err.to_string().contains("incomplete response"), "{err}");
        });
        assert_eq!(fs::read(&part).unwrap(), b"abcd");
        assert!(!target.exists());

        // A successful range response cannot validate a corrupt prefix.
        fs::write(&part, b"bad").unwrap();
        with_server(&[("weights", Some(3), TAIL)], |agent, base| {
            let err =
                download_attempt(agent, &format!("{base}/weights"), &files[0], &part, &target)
                    .unwrap_err();
            assert!(err.to_string().contains("sha256 mismatch"), "{err}");
        });
        assert!(!target.exists() && !part.exists());
    }

    #[test]
    fn ignored_or_invalid_range_restarts_without_appending() {
        for reply in [
            FULL,
            "416 Range Not Satisfiable\r\nContent-Range: bytes */6\r\nContent-Length: 0\r\n\r\n",
            "206 Partial Content\r\nContent-Range: bytes 2-5/6\r\nContent-Length: 4\r\n\r\ncdef",
        ] {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("commit");
            let files = [shard("weights")];
            let part = part_path(&dir.with_extension("partial"), &files[0]);
            fs::write(&part, b"abc").unwrap();
            let mut script = vec![("weights", Some(3), reply)];
            if reply != FULL {
                script.push(("weights", None, FULL));
            }
            with_server(&script, |agent, base| {
                stage_snapshot(agent, "org/repo", &dir, &files, &[], |p| {
                    format!("{base}/{p}")
                })
                .unwrap();
            });
            assert_eq!(fs::read(dir.join("weights")).unwrap(), b"abcdef");
            assert!(!part.exists());
        }
    }

    #[test]
    fn staging_rechecks_hash_size_and_missing_metadata() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("commit");
        let staging = dir.with_extension("partial");
        fs::create_dir(&staging).unwrap();
        let mut files = ["corrupt", "short", "size-only", "unknown"].map(shard);
        for file in &mut files[1..] {
            file.sha256 = None;
        }
        files[3].size = None;
        for file in &files {
            fs::write(staging.join(&file.path), "oldold").unwrap();
        }
        fs::write(staging.join("short"), "old").unwrap();
        let script = [
            ("corrupt", None, FULL),
            ("short", None, FULL),
            ("unknown", None, FULL),
        ];
        with_server(&script, |agent, base| {
            stage_snapshot(agent, "org/repo", &dir, &files, &[], |p| {
                format!("{base}/{p}")
            })
            .unwrap();
        });
        for (path, _, _) in script {
            assert_eq!(fs::read(dir.join(path)).unwrap(), b"abcdef");
        }
        assert_eq!(fs::read(dir.join("size-only")).unwrap(), b"oldold");
    }

    #[test]
    fn inference_variants_extend_a_cached_commit_without_replacing_shared_weights() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("commit");
        let staging = root.path().join("partial");
        let ctc = ["det", "ctc"];
        let ar = ["det", "ar/model", "ar/dict"];
        fs::create_dir(&dir).unwrap();
        fs::create_dir_all(staging.join("ar")).unwrap();
        for path in ctc {
            fs::write(dir.join(path), "original").unwrap();
        }
        assert!(snapshot_ready(&dir, &ctc));
        assert!(!snapshot_ready(&dir, &ar));
        fs::write(staging.join("ar/model"), "weights").unwrap();
        assert!(publish_subset(&staging, &dir, &ar).is_err());
        assert!(!snapshot_ready(&dir, &ar));
        fs::write(staging.join("ar/dict"), "dict").unwrap();
        publish_subset(&staging, &dir, &ar).unwrap();
        assert!(snapshot_ready(&dir, &ar));
        assert!(snapshot_ready(&dir, &ctc));
        assert_eq!(fs::read_to_string(dir.join("det")).unwrap(), "original");
    }

    #[test]
    fn snapshot_bases_and_ids_are_validated() {
        let root = Path::new("/cache");
        assert_eq!(
            snapshot_base(root, "PaddlePaddle/PaddleOCR-VL-1.5").unwrap(),
            root.join("models/PaddlePaddle/PaddleOCR-VL-1.5")
        );
        let base = snapshot_base(root, "opendatalab/MinerU2.5-2509-1.2B").unwrap();
        assert_eq!(
            base.join("74851b0e4989e661958cd2de23a4a1e3ef4fd5a9"),
            root.join(
                "models/opendatalab/MinerU2.5-2509-1.2B/74851b0e4989e661958cd2de23a4a1e3ef4fd5a9"
            )
        );
        assert!(validate_commit("74851b0e4989e661958cd2de23a4a1e3ef4fd5a9").is_ok());
        for bad_commit in ["", "xyz", "../escape", "74851b0e"] {
            assert!(validate_commit(bad_commit).is_err(), "{bad_commit:?}");
        }
        for bad in [
            "no-slash",
            "/absolute/repo",
            "org/../neighbor",
            "..",
            r"org/name\with\backslash",
            "org//name",
            "org/name/extra",
            "org/.",
            "C:/payload",
            "org/na:me",
            "",
        ] {
            assert!(snapshot_base(root, bad).is_err(), "{bad:?}");
        }
        for bad in [
            "/absolute/file",
            "../escape",
            "a/./b",
            "a//b",
            "trailing/",
            "a/../b",
            r"a\b",
            "C:/Users/Public/payload",
            "drive:relative",
            "",
        ] {
            assert!(validate_listed_path(bad).is_err(), "{bad:?}");
        }
        assert!(validate_listed_path("config.json").is_ok());
        assert!(validate_listed_path("v1.0/model-00001-of-00004.safetensors").is_ok());
    }

    #[test]
    fn file_listings_parse_hashes_skip_directories_and_allow_missing_hf_size() {
        let listing = r#"{"Code":200,"Data":{"Files":[
            {"Path":".gitattributes","Sha256":"443f","Size":2082,"Type":"blob"},
            {"Path":"model.safetensors","Sha256":"5ea4","Size":133270468,"Type":"blob"},
            {"Path":"subdir","Sha256":null,"Size":0,"Type":"tree"}
        ]}}"#;
        let (files, raw_entries) = parse_modelscope_listing(listing).unwrap();
        assert_eq!(
            files,
            vec![
                SnapshotFile {
                    path: ".gitattributes".into(),
                    size: Some(2082),
                    sha256: Some("443f".into())
                },
                SnapshotFile {
                    path: "model.safetensors".into(),
                    size: Some(133_270_468),
                    sha256: Some("5ea4".into())
                },
            ]
        );
        assert_eq!(raw_entries, 3);

        let hf = r#"[
            {"path":"config.json","size":2460,"type":"file"},
            {"path":"README.md","type":"file"},
            {"path":"model.safetensors","size":133270468,"lfs":{"oid":"5ea4","size":133270468},"type":"file"},
            {"path":"subdir","type":"directory"}
        ]"#;
        assert_eq!(
            parse_huggingface_listing(hf).unwrap(),
            vec![
                SnapshotFile {
                    path: "config.json".into(),
                    size: Some(2460),
                    sha256: None
                },
                SnapshotFile {
                    path: "README.md".into(),
                    size: None,
                    sha256: None
                },
                SnapshotFile {
                    path: "model.safetensors".into(),
                    size: Some(133_270_468),
                    sha256: Some("5ea4".into())
                },
            ]
        );
    }

    #[test]
    fn urls_encode_revisions_as_one_component_and_pages_parse() {
        assert_eq!(
            DownloadSource::HuggingFace.files_url("org/name", "refs/pr 1"),
            "https://huggingface.co/api/models/org/name/tree/refs%2Fpr%201?recursive=true"
        );
        assert_eq!(
            DownloadSource::HuggingFace.resolve_url("org/name", "main"),
            "https://huggingface.co/api/models/org/name/revision/main"
        );
        assert_eq!(
            DownloadSource::ModelScope.resolve_url("org/name", "master"),
            "https://www.modelscope.cn/api/v1/models/org/name/commits?Ref=master&PageSize=1"
        );
        assert_eq!(
            DownloadSource::ModelScope.file_url("org/name", "abc123", "a b/c#d.bin"),
            "https://www.modelscope.cn/api/v1/models/org/name/repo?Revision=abc123&FilePath=a%20b/c%23d.bin"
        );
        let link = r#"<https://huggingface.co/api/models/m/tree/main?recursive=true&page=2>; rel="next", <https://huggingface.co/api/models/m/tree/main?recursive=true?page=1>; rel="prev""#;
        assert_eq!(
            next_page(link),
            Some("https://huggingface.co/api/models/m/tree/main?recursive=true&page=2")
        );
        assert_eq!(next_page(r#"<https://x?page=1>; rel="prev""#), None);
    }

    #[test]
    fn temp_dir_guard_removes_on_drop_and_keeps_when_disarmed() {
        let root = tempfile::tempdir().unwrap();
        let removed = root.path().join("failed.partial");
        fs::create_dir_all(&removed).unwrap();
        fs::write(removed.join("file.bin"), b"partial").unwrap();
        {
            let _guard = TempDirGuard::new(removed.clone());
        }
        assert!(!removed.exists());

        let kept = root.path().join("kept.partial");
        fs::create_dir_all(&kept).unwrap();
        {
            let guard = TempDirGuard::new(kept.clone());
            guard.disarm();
        }
        assert!(kept.is_dir());
    }
}
