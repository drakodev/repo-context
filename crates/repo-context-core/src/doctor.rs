use crate::fs_layout::ContextHome;
use crate::registry::{ensure_registry, list_repositories};
use crate::vector::{
    embedding_provider_status, load_local_model_config, load_vector_config, local_model_status,
    qdrant_status,
};
use crate::Result;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct DoctorCheck {
    pub name: String,
    pub ok: bool,
    pub level: String,
    pub detail: String,
}

pub fn run_doctor(home: &ContextHome) -> Result<Vec<DoctorCheck>> {
    let mut checks = Vec::new();
    ensure_registry(home)?;

    checks.push(path_check(
        "home",
        home.root().exists(),
        home.root().display().to_string(),
    ));
    checks.push(path_check(
        "config",
        home.config_file().exists(),
        home.config_file().display().to_string(),
    ));
    checks.push(path_check(
        "registry",
        home.registry_file().exists(),
        home.registry_file().display().to_string(),
    ));
    checks.push(command_check("git", &["--version"]));

    match load_vector_config(home) {
        Ok(vector_config) => {
            let qdrant = qdrant_status(&vector_config.qdrant);
            checks.push(DoctorCheck {
                name: "qdrant".to_string(),
                ok: qdrant.reachable,
                level: if qdrant.reachable { "ok" } else { "fail" }.to_string(),
                detail: if qdrant.reachable {
                    format!(
                        "{} reachable status={}",
                        qdrant.url,
                        qdrant
                            .http_status
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "unknown".to_string())
                    )
                } else {
                    format!(
                        "{} unreachable: {}",
                        qdrant.url,
                        qdrant.error.unwrap_or_else(|| "unknown error".to_string())
                    )
                },
            });

            let embedding = embedding_provider_status(&vector_config, None);
            checks.push(DoctorCheck {
                name: "embedding provider".to_string(),
                ok: embedding.compatible_with_qdrant,
                level: if embedding.provider == "deterministic" {
                    "warn"
                } else if embedding.compatible_with_qdrant {
                    "ok"
                } else {
                    "fail"
                }
                .to_string(),
                detail: if embedding.provider == "deterministic" {
                    format!(
                        "deterministic hashing active dim={} semantic_similarity=limited; configure [embedding] provider=openai_compatible url=... for real semantic search",
                        embedding.dimension
                    )
                } else if embedding.compatible_with_qdrant {
                    format!(
                        "{} model={} dim={} compatible",
                        embedding.provider, embedding.model, embedding.dimension
                    )
                } else {
                    format!(
                        "{} model={} incompatible: {}",
                        embedding.provider,
                        embedding.model,
                        embedding.error.unwrap_or_else(|| "dimension mismatch".to_string())
                    )
                },
            });
        }
        Err(err) => checks.push(DoctorCheck {
            name: "vector config".to_string(),
            ok: false,
            level: "fail".to_string(),
            detail: err.to_string(),
        }),
    }

    match load_local_model_config(home) {
        Ok(local_model_config) => {
            let status = local_model_status(&local_model_config, None);
            checks.push(DoctorCheck {
                name: "coder layer".to_string(),
                ok: true,
                level: if status.enabled { "ok" } else { "warn" }.to_string(),
                detail: if status.enabled {
                    format!(
                        "{} model={} enabled usage={}",
                        status.provider,
                        status.model,
                        status.usage.join(",")
                    )
                } else {
                    format!(
                        "{} model={} disabled; deterministic/extractive fallbacks active",
                        status.provider, status.model
                    )
                },
            });
        }
        Err(err) => checks.push(DoctorCheck {
            name: "coder layer".to_string(),
            ok: false,
            level: "fail".to_string(),
            detail: err.to_string(),
        }),
    }

    checks.push(path_check(
        "embedding cache",
        home.cache_dir().join("embeddings").exists() || home.cache_dir().exists(),
        home.cache_dir().join("embeddings").display().to_string(),
    ));
    checks.push(path_check(
        "model cache",
        home.cache_dir().join("local-model").exists() || home.cache_dir().exists(),
        home.cache_dir().join("local-model").display().to_string(),
    ));

    let repositories = list_repositories(home)?;
    checks.push(DoctorCheck {
        name: "registered repositories".to_string(),
        ok: true,
        level: "ok".to_string(),
        detail: repositories.len().to_string(),
    });

    Ok(checks)
}

fn path_check(name: &str, ok: bool, detail: String) -> DoctorCheck {
    DoctorCheck {
        name: name.to_string(),
        ok,
        level: if ok { "ok" } else { "fail" }.to_string(),
        detail,
    }
}

fn command_check(command: &str, args: &[&str]) -> DoctorCheck {
    match Command::new(command).args(args).output() {
        Ok(output) if output.status.success() => DoctorCheck {
            name: command.to_string(),
            ok: true,
            level: "ok".to_string(),
            detail: String::from_utf8_lossy(&output.stdout).trim().to_string(),
        },
        Ok(output) => DoctorCheck {
            name: command.to_string(),
            ok: false,
            level: "fail".to_string(),
            detail: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        },
        Err(err) => DoctorCheck {
            name: command.to_string(),
            ok: false,
            level: "fail".to_string(),
            detail: err.to_string(),
        },
    }
}
