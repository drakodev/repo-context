use crate::registry::RepositoryRecord;
use crate::repo::git_ls_files;
use crate::Result;
use sha2::{Digest, Sha256};
use std::fs;

#[derive(Debug, Clone)]
pub struct MerkleFile {
    pub path: String,
    pub hash: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct MerkleTree {
    pub repo_id: String,
    pub root_hash: String,
    pub file_count: usize,
    pub files: Vec<MerkleFile>,
}

pub fn repo_merkle_tree(repo: &RepositoryRecord, path_prefix: Option<&str>) -> Result<MerkleTree> {
    let mut files = Vec::new();
    for path in git_ls_files(&repo.canonical_path)? {
        if path_prefix.is_some_and(|prefix| !path.starts_with(prefix)) {
            continue;
        }
        let absolute_path = repo.canonical_path.join(&path);
        let Ok(bytes) = fs::read(&absolute_path) else {
            continue;
        };
        if bytes.iter().take(8192).any(|byte| *byte == 0) {
            continue;
        }
        files.push(MerkleFile {
            path,
            hash: sha256_hex(&bytes),
            size_bytes: bytes.len() as u64,
        });
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));

    let mut root = Sha256::new();
    for file in &files {
        root.update(file.path.as_bytes());
        root.update(b"\0");
        root.update(file.hash.as_bytes());
        root.update(b"\0");
    }
    let root_hash = format!("{:x}", root.finalize());

    Ok(MerkleTree {
        repo_id: repo.repo_id.clone(),
        root_hash,
        file_count: files.len(),
        files,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}
