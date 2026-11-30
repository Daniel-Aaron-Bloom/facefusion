use crate::registry::{ModelFile, Registry, Remote};
use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use std::{
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
};
use tokio::io::AsyncWriteExt;

/// The crc32 of a file as eight hex digits, read in pieces so that a model of any size takes a megabyte of memory.
fn crc_hex_of_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = crc32fast::Hasher::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut buffer)? {
            0 => break,
            n => hasher.update(&buffer[..n]),
        }
    }
    Ok(format!("{:08x}", hasher.finalize()))
}

/// Same rule as `hash_helper.validate_hash`: crc32 hex of the model equals the `.hash` file content.
pub async fn is_valid(file: &ModelFile, dir: &Path) -> bool {
    let model = dir.join(&file.source_path);
    let Some(hash_path) = &file.hash_path else {
        return model.is_file();
    };
    let hash_path = dir.join(hash_path);
    let check = move || -> std::io::Result<bool> {
        Ok(crc_hex_of_file(&model)? == std::fs::read_to_string(hash_path)?.trim())
    };
    tokio::task::spawn_blocking(check)
        .await
        .is_ok_and(|checked| checked.unwrap_or(false))
}

/// The file a download is written to until it is complete: `<name>.part` next to the destination. It is deleted
/// again if the download fails (or is dropped with its future), and only [`PartFile::finish`] moves it into place.
struct PartFile {
    path: PathBuf,
    keep: bool,
}

impl PartFile {
    fn beside(dest: &Path) -> Self {
        let mut name: OsString = dest.file_name().unwrap_or_default().to_owned();
        name.push(".part");
        Self {
            path: dest.with_file_name(name),
            keep: false,
        }
    }

    async fn finish(mut self, dest: &Path) -> std::io::Result<()> {
        tokio::fs::rename(&self.path, dest).await?;
        self.keep = true; // nothing is left at the old name to delete
        Ok(())
    }
}

impl Drop for PartFile {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Fetch `remote` into `dest`, trying every candidate url until one works.
pub async fn fetch(
    client: &reqwest::Client,
    registry: &Registry,
    remote: &Remote,
    dest: &Path,
    mut on_bytes: impl FnMut(u64, u64),
) -> Result<()> {
    let mut last = anyhow!("no download url");
    for url in registry.candidate_urls(remote) {
        match try_fetch(client, &url, dest, &mut on_bytes).await {
            Ok(()) => {
                tracing::info!("downloaded {url}");
                return Ok(());
            }
            Err(e) => last = e.context(url),
        }
    }
    Err(last)
}

async fn try_fetch(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    on_bytes: &mut impl FnMut(u64, u64),
) -> Result<()> {
    let response = client.get(url).send().await?.error_for_status()?;
    let total = response.content_length().unwrap_or(0);
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let part = PartFile::beside(dest);
    let mut out = tokio::fs::File::create(&part.path)
        .await
        .context("create temp file")?;
    let mut stream = response.bytes_stream();
    let mut done = 0u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        out.write_all(&chunk).await?;
        done += chunk.len() as u64;
        on_bytes(done, total);
    }
    out.flush().await?;
    drop(out);
    part.finish(dest).await?;
    Ok(())
}

/// Download a file (and its hash) unless it is already valid on disk.
/// `on_bytes(done, total)` reports progress of the model file itself.
pub async fn ensure_file(
    client: &reqwest::Client,
    registry: &Registry,
    file: &ModelFile,
    dir: &Path,
    mut on_bytes: impl FnMut(u64, u64),
) -> Result<()> {
    if is_valid(file, dir).await {
        return Ok(());
    }
    if let (Some(hash), Some(hash_path)) = (&file.hash, &file.hash_path) {
        fetch(client, registry, hash, &dir.join(hash_path), |_, _| {})
            .await
            .context("download hash")?;
    }
    fetch(
        client,
        registry,
        &file.source,
        &dir.join(&file.source_path),
        &mut on_bytes,
    )
    .await?;
    if !is_valid(file, dir).await {
        let _ = tokio::fs::remove_file(dir.join(&file.source_path)).await;
        return Err(anyhow!(
            "{} failed hash validation",
            file.source.file_name()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_of_a_file_is_computed_in_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.onnx");
        // bigger than one read, so that the pieces have to be combined
        let data: Vec<u8> = (0..(3 << 20) + 17).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        assert_eq!(
            crc_hex_of_file(&path).unwrap(),
            format!("{:08x}", crc32fast::hash(&data))
        );
    }

    #[test]
    fn a_part_file_does_not_outlive_a_failed_download() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        let part = PartFile::beside(&dest);
        assert_eq!(part.path, dir.path().join("model.onnx.part"));
        std::fs::write(&part.path, b"half").unwrap();
        let path = part.path.clone();
        drop(part);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn a_finished_download_is_moved_into_place() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        let part = PartFile::beside(&dest);
        std::fs::write(&part.path, b"whole").unwrap();
        part.finish(&dest).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"whole");
        assert!(!dir.path().join("model.onnx.part").exists());
    }
}
