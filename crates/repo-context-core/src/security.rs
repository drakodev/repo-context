use crate::repo::git_ls_files;
use crate::{registry::RepositoryRecord, Result};
use std::fs;

#[derive(Debug, Clone)]
pub struct SecurityReport {
    pub files_seen: usize,
    pub secret_paths: Vec<String>,
    pub env_paths: Vec<String>,
    pub generated_or_heavy_paths: Vec<String>,
    pub reference_or_vendor_paths: Vec<String>,
    pub gitignore_missing_patterns: Vec<String>,
    pub risky_indexed_paths: Vec<String>,
}

impl SecurityReport {
    pub fn risk_level(&self) -> &'static str {
        if !self.secret_paths.is_empty() || !self.risky_indexed_paths.is_empty() {
            "high"
        } else if !self.env_paths.is_empty()
            || !self.generated_or_heavy_paths.is_empty()
            || !self.gitignore_missing_patterns.is_empty()
        {
            "medium"
        } else if !self.reference_or_vendor_paths.is_empty() {
            "low"
        } else {
            "clean"
        }
    }
}

pub fn security_report(repo: &RepositoryRecord) -> Result<SecurityReport> {
    let files = git_ls_files(&repo.canonical_path)?;
    let gitignore = fs::read_to_string(repo.canonical_path.join(".gitignore")).unwrap_or_default();
    let secret_paths = files
        .iter()
        .filter(|path| is_secret_path(path))
        .take(50)
        .cloned()
        .collect::<Vec<_>>();
    let env_paths = files
        .iter()
        .filter(|path| is_env_path(path))
        .take(50)
        .cloned()
        .collect::<Vec<_>>();
    let generated_or_heavy_paths = files
        .iter()
        .filter(|path| is_generated_or_heavy_path(path))
        .take(50)
        .cloned()
        .collect::<Vec<_>>();
    let reference_or_vendor_paths = files
        .iter()
        .filter(|path| is_reference_or_vendor_path(path))
        .take(50)
        .cloned()
        .collect::<Vec<_>>();
    let gitignore_missing_patterns = recommended_gitignore_patterns()
        .iter()
        .filter(|pattern| !gitignore_has_pattern(&gitignore, pattern))
        .map(|pattern| (*pattern).to_string())
        .collect::<Vec<_>>();
    let risky_indexed_paths = files
        .iter()
        .filter(|path| is_sensitive_context_path(path))
        .take(50)
        .cloned()
        .collect::<Vec<_>>();

    Ok(SecurityReport {
        files_seen: files.len(),
        secret_paths,
        env_paths,
        generated_or_heavy_paths,
        reference_or_vendor_paths,
        gitignore_missing_patterns,
        risky_indexed_paths,
    })
}

pub fn recommended_gitignore_patterns() -> &'static [&'static str] {
    &[
        "target/",
        "node_modules/",
        "dist/",
        "build/",
        "coverage/",
        ".cache/",
        ".turbo/",
        ".next/",
        ".repo-context/",
        "repo-context-home/",
        "storage/",
        ".qdrant/",
        ".cargo/registry/",
        ".cargo/git/",
        "*.rlib",
        "*.rmeta",
        "*.profraw",
        "*.profdata",
        "flamegraph.svg",
        "perf.data",
        "*.dSYM/",
        "*.log",
        ".DS_Store",
        ".env",
        ".env.*",
        "!.env.example",
        "*.pem",
        "*.key",
        "*.p12",
        "*.pfx",
        "id_rsa",
        "id_ed25519",
        "secrets/",
    ]
}

pub fn gitignore_has_pattern(content: &str, pattern: &str) -> bool {
    content.lines().map(str::trim).any(|line| line == pattern)
}

pub fn is_generated_or_heavy_path(path: &str) -> bool {
    let normalized = normalize_path(path);
    normalized.starts_with("target/")
        || normalized.contains("/target/")
        || normalized.starts_with("node_modules/")
        || normalized.contains("/node_modules/")
        || normalized.starts_with("dist/")
        || normalized.contains("/dist/")
        || normalized.starts_with("build/")
        || normalized.contains("/build/")
        || normalized.starts_with("coverage/")
        || normalized.contains("/coverage/")
        || normalized.starts_with(".cache/")
        || normalized.contains("/.cache/")
        || normalized.starts_with(".turbo/")
        || normalized.contains("/.turbo/")
        || normalized.starts_with(".next/")
        || normalized.contains("/.next/")
        || normalized.starts_with("repo-context-home/")
        || normalized.contains("/repo-context-home/")
        || normalized.starts_with("storage/")
        || normalized.contains("/storage/")
        || normalized.starts_with(".qdrant/")
        || normalized.contains("/.qdrant/")
        || normalized.starts_with(".cargo/registry/")
        || normalized.contains("/.cargo/registry/")
        || normalized.starts_with(".cargo/git/")
        || normalized.contains("/.cargo/git/")
        || normalized.ends_with(".rlib")
        || normalized.ends_with(".rmeta")
        || normalized.ends_with(".profraw")
        || normalized.ends_with(".profdata")
        || normalized.ends_with(".dSYM")
        || normalized.contains(".dSYM/")
}

pub fn is_reference_or_vendor_path(path: &str) -> bool {
    let normalized = normalize_path(path);
    normalized.starts_with("other-references/")
        || normalized.contains("/other-references/")
        || normalized.starts_with("vendor/")
        || normalized.contains("/vendor/")
        || normalized.starts_with("third_party/")
        || normalized.contains("/third_party/")
        || normalized.starts_with("external/")
        || normalized.contains("/external/")
        || normalized.ends_with("/.DS_Store")
        || normalized == ".DS_Store"
}

pub fn is_env_path(path: &str) -> bool {
    let file_name = normalize_path(path)
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_string();
    file_name == ".env" || (file_name.starts_with(".env.") && file_name != ".env.example")
}

pub fn is_secret_path(path: &str) -> bool {
    let normalized = normalize_path(path);
    let file_name = normalized.rsplit('/').next().unwrap_or_default();
    normalized.starts_with("secrets/")
        || normalized.contains("/secrets/")
        || file_name == "id_rsa"
        || file_name == "id_ed25519"
        || file_name.ends_with(".pem")
        || file_name.ends_with(".key")
        || file_name.ends_with(".p12")
        || file_name.ends_with(".pfx")
        || file_name.ends_with(".kubeconfig")
        || file_name.contains("secret")
        || file_name.contains("credential")
}

pub fn is_sensitive_context_path(path: &str) -> bool {
    is_env_path(path) || is_secret_path(path)
}

fn normalize_path(path: &str) -> &str {
    path.trim_start_matches("./")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_and_env_detection_is_conservative() {
        assert!(is_env_path(".env.local"));
        assert!(!is_env_path(".env.example"));
        assert!(is_secret_path("certs/prod.pem"));
        assert!(is_secret_path("secrets/api-key.txt"));
        assert!(is_sensitive_context_path(".env"));
    }

    #[test]
    fn generated_and_reference_paths_match_cli_preflight() {
        assert!(is_generated_or_heavy_path("target/debug/app"));
        assert!(is_generated_or_heavy_path(
            "apps/web/node_modules/react/index.js"
        ));
        assert!(is_reference_or_vendor_path(
            "other-references/ContextSlice-main/README.md"
        ));
        assert!(is_reference_or_vendor_path("third_party/lib/foo.c"));
    }
}
