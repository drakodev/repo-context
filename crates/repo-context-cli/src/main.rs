use repo_context_core::ast_search::{grep_ast, AstSearchOptions};
use repo_context_core::config::ensure_default_config;
use repo_context_core::doctor::run_doctor;
use repo_context_core::fs_layout::ContextHome;
use repo_context_core::go_analyzer::{run_go_analyzer, GoAnalyzerOptions};
use repo_context_core::graph::{dependency_map, who_uses};
use repo_context_core::index::{go_package_index_status, index_repository};
use repo_context_core::merkle::repo_merkle_tree;
use repo_context_core::parser::language_for_path;
use repo_context_core::registry::{
    add_repository, list_repositories, refresh_repository, remove_repository, RepositoryRecord,
};
use repo_context_core::repo::git_ls_files;
use repo_context_core::repo_map::{index_status, SymbolEntry};
use repo_context_core::search::search_repository;
use repo_context_core::security::{
    gitignore_has_pattern, is_generated_or_heavy_path, is_reference_or_vendor_path,
    recommended_gitignore_patterns, security_report,
};
use repo_context_core::snapshot::{
    create_index_snapshot, ensure_snapshot_store, list_index_snapshots, restore_index_snapshot,
};
use repo_context_core::vector::{
    embedding_provider_status, load_local_model_config, load_vector_config, local_model_status,
    qdrant_status,
};
use repo_context_core::worktree::worktree_status;
use repo_context_core::{ContextError, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::path::PathBuf;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    let explicit_home = extract_home(&mut args)?;
    let should_remember_home = explicit_home.is_some();
    let home = ContextHome::resolve(explicit_home);

    let command = args.first().map(String::as_str).unwrap_or("help");
    if should_remember_home && !matches!(command, "install" | "setup") {
        remember_home_best_effort(&home);
    }

    match command {
        "help" | "-h" | "--help" => print_help(),
        "version" | "-V" | "--version" => version(),
        "setup" => setup(&home),
        "install" => install(&home),
        "doctor" => doctor(&home),
        "index" => index(&home, &args[1..]),
        "vector-index" | "vector_index" => vector_index(&home, &args[1..]),
        "verify" => verify(&home, &args[1..]),
        "validate" => validate(&home, &args[1..]),
        "go-analyze" | "go_analyze" => go_analyze(&home, &args[1..]),
        "repo" => repo(&home, &args[1..]),
        "search" => search(&home, &args[1..]),
        "serve" => serve(&home, &args[1..]),
        "snapshot" => snapshot(&home, &args[1..]),
        "bundle" => bundle(&home, &args[1..]),
        other => Err(ContextError::InvalidArgument(format!(
            "unknown command '{other}'"
        ))),
    }
}

fn extract_home(args: &mut Vec<String>) -> Result<Option<PathBuf>> {
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--home" {
            if index + 1 >= args.len() {
                return Err(ContextError::InvalidArgument(
                    "--home requires a path".to_string(),
                ));
            }
            let value = PathBuf::from(args.remove(index + 1));
            args.remove(index);
            return Ok(Some(value));
        }
        index += 1;
    }
    Ok(None)
}

fn print_help() -> Result<()> {
    println!(
        r#"repo-context

Usage:
  repo-context version
  repo-context [--home PATH] install
  repo-context [--home PATH] setup
  repo-context [--home PATH] doctor
  repo-context [--home PATH] index REPO_PATH_OR_ID [--allow-heavy-index]
  repo-context [--home PATH] vector-index REPO_PATH_OR_ID [--limit N] [--kinds summaries,symbols,chunks] [--no-clean-first]
  repo-context [--home PATH] verify REPO_PATH_OR_ID
  repo-context [--home PATH] validate REPO_PATH_OR_ID|all|release|beta [--query QUERY] [--markdown] [--strict]
  repo-context [--home PATH] validate go REPO_PATH_OR_ID --symbol SYMBOL [--path GO_FILE] [--markdown]
  repo-context [--home PATH] validate tsjs REPO_PATH_OR_ID --symbol SYMBOL [--path TS_OR_JS_FILE] [--markdown]
  repo-context [--home PATH] go-analyze REPO_PATH_OR_ID [--symbol SYMBOL] [--limit N]
  repo-context [--home PATH] repo add PATH
  repo-context [--home PATH] repo remove REPO_PATH_OR_ID [--delete-context]
  repo-context [--home PATH] repo refresh REPO_PATH_OR_ID [--no-vector] [--allow-heavy-index] [--vector-limit N]
  repo-context [--home PATH] repo status [REPO_PATH_OR_ID]
  repo-context [--home PATH] repo init-gitignore PATH
  repo-context [--home PATH] repo worktrees [REPO_PATH_OR_ID]
  repo-context [--home PATH] repo sync-worktrees REPO_PATH_OR_ID
  repo-context [--home PATH] repo list
  repo-context [--home PATH] search QUERY [--repo REPO_PATH_OR_ID] [--limit N]
  repo-context [--home PATH] serve stdio
  repo-context [--home PATH] snapshot init
  repo-context [--home PATH] bundle beta OUT_DIR
  repo-context [--home PATH] bundle verify OUT_DIR
  repo-context [--home PATH] bundle self-test OUT_DIR [--strict]

Commands:
  version              Print binary version and build metadata for beta reports.
  setup                Guided beta setup: choose context home, repo roots, language mode, then register/index/validate.
  install              Create repo-context home, config, registry, cache, model, Qdrant, and snapshot directories.
  doctor               Check local installation health: home, config, registry, git, Qdrant, embedding, coder layer, caches.
  index                Build or refresh the SQLite code index for one repository.
  vector-index         Upsert summaries, symbols, and chunks into the configured vector database.
  verify               Print terse index, Merkle, dirty-state, and Qdrant facts for one repository.
  validate             Run repo or release readiness checks: index, freshness, worktree, AST, languages, Qdrant, embedding, coder, search, docs, MCP tools. Use validate beta --markdown for beta handoff reports, and --strict for release-blocking gates.
  go-analyze           Run the embedded typed Go analyzer using the local Go toolchain and emit bounded JSON.
  repo add             Register a repository path in the local registry.
  repo remove          Unregister a repository. Add --delete-context to remove its local SQLite index directory.
  repo refresh         Refresh registry metadata, rebuild SQLite, and vector-index unless --no-vector is supplied.
  repo status          Print index freshness, dirty state, and indexed counts for one or all registered repositories.
  repo init-gitignore  Add recommended generated/heavy path ignores before indexing a new repository.
  repo list            List registered repositories.
  repo worktrees       Discover registered and unregistered Git worktrees for a repo.
  repo sync-worktrees  Register discovered sibling worktrees without indexing them.
  search               Run a local SQLite FTS search across one or more registered repositories.
  serve stdio          Start the MCP server over stdio for Claude Code, Codex, and IDE clients.
  snapshot init        Initialize the Git-backed SQLite index snapshot store.
  bundle beta          Copy the current binary and beta docs into a handoff folder with checksums.
  bundle verify        Verify a beta bundle manifest, checksums, file sizes, and executable binary.
  bundle self-test     Verify a beta bundle, run bundled binary version, doctor, and validate beta --markdown. Add --strict for release-gate validation.

Home resolution:
  --home PATH wins and is remembered in ~/.repo-context-home when that file is writable.
  REPO_CONTEXT_HOME wins when --home is omitted.
  The remembered home is used next, then ~/.repo-context as the fallback.

This is the initial single-binary spine for the local repository context MCP.
"#
    );
    Ok(())
}

fn version() -> Result<()> {
    for (key, value) in build_metadata() {
        println!("{key} {value}");
    }
    Ok(())
}

fn build_metadata() -> Vec<(&'static str, String)> {
    vec![
        ("name", env!("CARGO_PKG_NAME").to_string()),
        ("version", env!("CARGO_PKG_VERSION").to_string()),
        (
            "profile",
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .to_string(),
        ),
        (
            "target",
            format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        ),
        ("binary", current_binary_path()),
    ]
}

fn build_metadata_inline() -> String {
    build_metadata()
        .into_iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn install(home: &ContextHome) -> Result<()> {
    let report = ensure_install(home)?;
    let remembered = remember_home_best_effort(home);

    println!("repo-context installed at {}", home.root().display());
    println!("config: {}", created_status(report.config_created));
    println!("registry: {}", created_status(report.registry_created));
    println!(
        "snapshot store: {}",
        created_status(report.snapshots_created)
    );
    println!();
    println!("Codex MCP snippet:");
    println!("[mcp_servers.repo_context]");
    println!("command = \"repo-context\"");
    println!("args = [\"serve\", \"stdio\"]");
    println!();
    if remembered {
        println!(
            "remembered home: {}",
            ContextHome::remembered_home_file().display()
        );
        println!("next time you can omit --home unless you want to override it.");
    } else {
        println!(
            "remembered home: unavailable; use --home {} when running commands",
            home.root().display()
        );
    }
    Ok(())
}

struct InstallReport {
    config_created: bool,
    registry_created: bool,
    snapshots_created: bool,
}

fn ensure_install(home: &ContextHome) -> Result<InstallReport> {
    fs::create_dir_all(home.root())?;
    fs::create_dir_all(home.repos_dir())?;
    fs::create_dir_all(home.logs_dir())?;
    fs::create_dir_all(home.cache_dir())?;
    fs::create_dir_all(home.qdrant_dir())?;
    fs::create_dir_all(home.models_dir())?;

    let config_created = ensure_default_config(home)?;
    let registry_created = repo_context_core::registry::ensure_registry(home)?;
    let snapshots_created = ensure_snapshot_store(home)?;
    Ok(InstallReport {
        config_created,
        registry_created,
        snapshots_created,
    })
}

fn remember_home(home: &ContextHome) -> Result<()> {
    home.remember_as_default().map_err(|err| {
        ContextError::Io(std::io::Error::new(
            err.kind(),
            format!(
                "could not write remembered home {}: {err}",
                ContextHome::remembered_home_file().display()
            ),
        ))
    })
}

fn remember_home_best_effort(home: &ContextHome) -> bool {
    match remember_home(home) {
        Ok(()) => true,
        Err(err) => {
            eprintln!("warning: {err}");
            false
        }
    }
}

fn created_status(created: bool) -> &'static str {
    if created {
        "created"
    } else {
        "already exists"
    }
}

fn setup(default_home: &ContextHome) -> Result<()> {
    println!("repo-context beta setup");
    println!();
    println!("This will create a local context home, register repositories, index source files, and run validation.");
    println!("The context home stores repo-context config, registry, SQLite indexes, caches, snapshots, and local vector/model metadata.");
    println!();

    let home_input = prompt_default("Context home", &default_home.root().display().to_string())?;
    let home = ContextHome::resolve(Some(expand_user_path(&home_input)));
    println!();
    let install_report = ensure_install(&home)?;
    let remembered = remember_home_best_effort(&home);
    println!("repo-context installed at {}", home.root().display());
    println!("config: {}", created_status(install_report.config_created));
    println!(
        "registry: {}",
        created_status(install_report.registry_created)
    );
    println!(
        "snapshot store: {}",
        created_status(install_report.snapshots_created)
    );
    if remembered {
        println!(
            "remembered home: {}",
            ContextHome::remembered_home_file().display()
        );
    } else {
        println!(
            "remembered home: unavailable; use --home {} when running commands",
            home.root().display()
        );
    }

    configure_model_layers(&home)?;

    println!();
    println!("Repository input can be one repo path, multiple comma-separated repo paths, or a parent directory containing Git repos.");
    let repo_input = prompt_required("Repo path(s) or repo parent folder")?;
    let repo_candidates = discover_repo_paths(&repo_input)?;
    if repo_candidates.is_empty() {
        return Err(ContextError::NotFound(
            "no Git repositories found from setup repo input".to_string(),
        ));
    }

    let language_input = prompt_default(
        "Language mode",
        "auto (or comma list: typescript,javascript,python,go,rust,c,cpp,java)",
    )?;
    let language_mode =
        if language_input.trim().is_empty() || language_input.trim().starts_with("auto") {
            "auto".to_string()
        } else {
            language_input.trim().to_string()
        };

    println!();
    println!("setup choices");
    println!("home {}", home.root().display());
    println!("repos {}", repo_candidates.len());
    println!("language_mode {}", language_mode);
    println!();

    let mut repo_ids = Vec::new();
    for repo_path in repo_candidates {
        println!("registering {}", repo_path.display());
        let record = add_repository(&home, &repo_path)?;
        repo_ids.push(record.repo_id.clone());
        println!("registered {}", record.repo_id);
        let detected = detect_repo_languages(&record.canonical_path)?;
        if language_mode == "auto" {
            println!("detected languages {}", format_language_counts(&detected));
        } else {
            println!("selected languages {}", language_mode);
            println!("detected languages {}", format_language_counts(&detected));
        }
        print_language_capability_notes(&detected, &language_mode);

        match warn_index_preflight(&record, false) {
            Ok(()) => {
                let stats = index_repository(&home, &record)?;
                println!(
                    "indexed files={} chunks={} symbols={} edges={}",
                    stats.files_indexed,
                    stats.chunks_indexed,
                    stats.symbols_indexed,
                    stats.edges_indexed
                );
            }
            Err(err) => {
                println!("index skipped {}", err);
                println!(
                    "hint: run `repo-context repo init-gitignore {}` then re-run setup or index.",
                    record.canonical_path.display()
                );
            }
        }
        println!();
    }

    println!("validation");
    if repo_ids.len() == 1 {
        validate(&home, &[repo_ids[0].clone()])?;
    } else {
        validate(&home, &["all".to_string()])?;
    }

    println!();
    println!("MCP snippets");
    println!("Claude Code:");
    println!(
        "claude mcp add --transport stdio repo-context -- {} --home {} serve stdio",
        current_binary_path(),
        home.root().display()
    );
    println!();
    println!("Codex:");
    println!("[mcp_servers.repo_context]");
    println!("command = \"{}\"", current_binary_path());
    println!(
        "args = [\"--home\", \"{}\", \"serve\", \"stdio\"]",
        home.root().display()
    );
    Ok(())
}

fn configure_model_layers(home: &ContextHome) -> Result<()> {
    println!();
    println!("Embedding provider controls semantic search quality. Deterministic is offline-safe but limited.");
    let embedding_provider = prompt_default(
        "Embedding provider",
        "deterministic (or openai_compatible, ollama)",
    )?;
    let embedding_provider = embedding_provider.trim();
    if !embedding_provider.is_empty() && !embedding_provider.starts_with("deterministic") {
        let provider = embedding_provider
            .split_whitespace()
            .next()
            .unwrap_or(embedding_provider);
        let default_url = match provider {
            "ollama" => "http://127.0.0.1:11434",
            _ => "http://127.0.0.1:11434/v1",
        };
        let url = prompt_default("Embedding URL", default_url)?;
        let default_model = match provider {
            "ollama" => "nomic-embed-text",
            _ => "nomic-ai/CodeRankEmbed",
        };
        let model = prompt_default("Embedding model", default_model)?;
        update_config_values(
            home,
            &[
                ("embedding", "provider", provider),
                ("embedding", "url", url.trim()),
                ("embedding", "model", model.trim()),
            ],
        )?;
        println!(
            "embedding configured provider={provider} model={}",
            model.trim()
        );
    } else {
        println!("embedding kept deterministic; semantic similarity remains limited.");
    }

    println!();
    println!("Coder layer is optional. Enable only when a local model endpoint is running.");
    let coder = prompt_default("Enable coder layer", "false (or true)")?;
    if coder.trim().eq_ignore_ascii_case("true") {
        let provider = prompt_default("Coder provider", "ollama")?;
        let url = prompt_default("Coder URL", "http://127.0.0.1:11434")?;
        let model = prompt_default("Coder model", "gemma-coder")?;
        update_config_values(
            home,
            &[
                ("local_model", "enabled", "true"),
                ("local_model", "provider", provider.trim()),
                ("local_model", "url", url.trim()),
                ("local_model", "model", model.trim()),
            ],
        )?;
        println!(
            "coder layer configured provider={} model={}",
            provider.trim(),
            model.trim()
        );
    } else {
        println!("coder layer kept disabled; extractive/rule-based fallback remains active.");
    }
    Ok(())
}

fn update_config_values(home: &ContextHome, updates: &[(&str, &str, &str)]) -> Result<()> {
    let path = home.config_file();
    let mut content = fs::read_to_string(&path)?;
    for (section, key, value) in updates {
        content = update_config_value(&content, section, key, value);
    }
    fs::write(path, content)?;
    Ok(())
}

fn update_config_value(content: &str, section: &str, key: &str, value: &str) -> String {
    let mut output = Vec::new();
    let mut current_section = String::new();
    let mut replaced = false;
    let target_section = format!("[{section}]");
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if current_section == target_section && !replaced {
                output.push(format_config_line(key, value));
                replaced = true;
            }
            current_section = trimmed.to_string();
            output.push(line.to_string());
            continue;
        }
        if current_section == target_section && trimmed.starts_with(&format!("{key} =")) {
            output.push(format_config_line(key, value));
            replaced = true;
        } else {
            output.push(line.to_string());
        }
    }
    if current_section == target_section && !replaced {
        output.push(format_config_line(key, value));
    }
    output.join("\n") + "\n"
}

fn format_config_line(key: &str, value: &str) -> String {
    if matches!(value, "true" | "false") || value.parse::<usize>().is_ok() {
        format!("{key} = {value}")
    } else {
        format!("{key} = \"{}\"", value.replace('"', "\\\""))
    }
}

fn prompt_default(label: &str, default: &str) -> Result<String> {
    print!("{label} [{default}]: ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let trimmed = input.trim();
    if trimmed.is_empty() {
        Ok(default.to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

fn prompt_required(label: &str) -> Result<String> {
    print!("{label}: ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let trimmed = input.trim();
    if trimmed.is_empty() {
        Err(ContextError::InvalidArgument(format!(
            "{label} is required"
        )))
    } else {
        Ok(trimmed.to_string())
    }
}

fn current_binary_path() -> String {
    current_binary_pathbuf()
        .ok()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "repo-context".to_string())
}

fn current_binary_pathbuf() -> Result<PathBuf> {
    env::current_exe()?
        .canonicalize()
        .map_err(ContextError::from)
}

fn expand_user_path(value: &str) -> PathBuf {
    if value == "~" {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home);
        }
    }
    if let Some(stripped) = value.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home).join(stripped);
        }
    }
    PathBuf::from(value)
}

fn discover_repo_paths(input: &str) -> Result<Vec<PathBuf>> {
    let mut repos = Vec::new();
    for raw in input
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let path = expand_user_path(raw);
        let canonical = path.canonicalize().map_err(|_| {
            ContextError::NotFound(format!("repo setup path not found: {}", path.display()))
        })?;
        if is_git_repo_path(&canonical) {
            repos.push(canonical);
            continue;
        }
        if canonical.is_dir() {
            for entry in fs::read_dir(&canonical)? {
                let entry = entry?;
                let child = entry.path();
                if child.is_dir() && is_git_repo_path(&child) {
                    repos.push(child.canonicalize()?);
                }
            }
        }
    }
    repos.sort();
    repos.dedup();
    Ok(repos)
}

fn is_git_repo_path(path: &Path) -> bool {
    path.join(".git").exists()
}

fn detect_repo_languages(path: &Path) -> Result<Vec<(String, usize)>> {
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for file in git_ls_files(path)? {
        let language = language_for_path(&file).unwrap_or_else(|| "unknown".to_string());
        *counts.entry(language).or_insert(0) += 1;
    }
    let mut counts = counts.into_iter().collect::<Vec<_>>();
    counts.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Ok(counts)
}

fn format_language_counts(counts: &[(String, usize)]) -> String {
    if counts.is_empty() {
        return "none".to_string();
    }
    counts
        .iter()
        .take(8)
        .map(|(language, count)| format!("{language}:{count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_language_capability_notes(counts: &[(String, usize)], language_mode: &str) {
    let selected = language_mode
        .split(',')
        .map(|language| language.trim().to_ascii_lowercase())
        .collect::<Vec<_>>();
    let has_language = |name: &str| {
        language_mode == "auto"
            && counts
                .iter()
                .any(|(language, count)| language == name && *count > 0)
            || selected.iter().any(|language| language == name)
    };

    if has_language("go") {
        println!("capability go symbols/imports/same-file-refs enabled; cross-file method/type wiring uses grep_ast/search_code fallback");
    }
    if has_language("typescript") || has_language("javascript") {
        println!("capability ts/js symbols/imports/exports/reference graph enabled");
    }
}

fn doctor(home: &ContextHome) -> Result<()> {
    println!("{:>4}  {:<24} {}", "ok", "binary", build_metadata_inline());
    for check in run_doctor(home)? {
        let status = check.level.as_str();
        println!("{status:>4}  {:<24} {}", check.name, check.detail);
    }
    Ok(())
}

fn repo(home: &ContextHome, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("add") => {
            let path = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument("repo add requires PATH".to_string())
            })?;
            let record = add_repository(home, &PathBuf::from(path))?;
            println!("registered {}", record.repo_id);
            println!("path {}", record.canonical_path.display());
            if let Some(remote) = record.git_remote {
                println!("remote {remote}");
            }
            if let Some(head) = record.head_commit {
                println!("head {head}");
            }
            Ok(())
        }
        Some("remove") | Some("rm") => repo_remove(home, &args[1..]),
        Some("refresh") => repo_refresh(home, &args[1..]),
        Some("status") => repo_status(home, &args[1..]),
        Some("worktrees") | Some("wt") => repo_worktrees(home, &args[1..]),
        Some("sync-worktrees") | Some("sync-wt") => repo_sync_worktrees(home, &args[1..]),
        Some("init-gitignore") | Some("gitignore") => {
            let path = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument("repo init-gitignore requires PATH".to_string())
            })?;
            let report = init_repo_gitignore(&PathBuf::from(path))?;
            println!("gitignore {}", report.path.display());
            println!("created {}", report.created);
            println!("patterns_added {}", report.patterns_added.len());
            if !report.patterns_added.is_empty() {
                println!("added {}", report.patterns_added.join(", "));
            }
            if report.intent_to_add_cleanup_hint {
                println!();
                println!("warning: generated paths may already be visible to git.");
                println!("hint: run `git reset target node_modules dist build coverage .repo-context repo-context-home storage .qdrant 2>/dev/null` if you used `git add -N .` before creating .gitignore.");
            }
            Ok(())
        }
        Some("list") => {
            for record in list_repositories(home)? {
                print_repository_record(&record);
            }
            Ok(())
        }
        _ => Err(ContextError::InvalidArgument(
            "repo command must be add, remove, refresh, status, worktrees, sync-worktrees, init-gitignore, or list"
                .to_string(),
        )),
    }
}

fn print_repository_record(record: &RepositoryRecord) {
    let head = record
        .head_commit
        .as_deref()
        .map(short_commit)
        .unwrap_or("-");
    let remote = record.git_remote.as_deref().unwrap_or("-");
    println!(
        "{}\t{}\thead={}\tremote={}",
        record.repo_id,
        record.canonical_path.display(),
        head,
        remote
    );
}

fn repo_remove(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("repo remove requires REPO_PATH_OR_ID".to_string())
    })?;
    let delete_context = args.iter().any(|arg| arg == "--delete-context");
    let repo = resolve_repository(home, repo_arg)?;
    if remove_repository(home, &repo.repo_id)?.is_none() {
        return Err(ContextError::NotFound(format!(
            "repository not found: {repo_arg}"
        )));
    }
    println!("removed {}", repo.repo_id);
    println!("path {}", repo.canonical_path.display());
    if delete_context {
        let repo_dir = home.repo_dir(&repo.repo_id);
        if repo_dir.exists() {
            fs::remove_dir_all(&repo_dir)?;
            println!("context_deleted {}", repo_dir.display());
        } else {
            println!("context_deleted none");
        }
        println!("note vector points may remain; use MCP vector_gc if Qdrant cleanup is required.");
    } else {
        println!("context_kept {}", home.repo_dir(&repo.repo_id).display());
    }
    Ok(())
}

fn repo_refresh(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("repo refresh requires REPO_PATH_OR_ID".to_string())
    })?;
    let mut allow_heavy_index = false;
    let mut vector = true;
    let mut vector_limit = 5000usize;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--allow-heavy-index" => {
                allow_heavy_index = true;
                index += 1;
            }
            "--no-vector" => {
                vector = false;
                index += 1;
            }
            "--vector-limit" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--vector-limit requires a number".to_string())
                })?;
                vector_limit = value.parse().map_err(|_| {
                    ContextError::InvalidArgument("--vector-limit requires a number".to_string())
                })?;
                index += 2;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown repo refresh argument '{other}'"
                )));
            }
        }
    }

    let repo = resolve_repository(home, repo_arg)?;
    let repo = refresh_repository(home, &repo.repo_id)?;
    println!("refreshed {}", repo.repo_id);
    println!("path {}", repo.canonical_path.display());
    println!(
        "head {}",
        repo.head_commit.as_deref().map(short_commit).unwrap_or("-")
    );
    warn_index_preflight(&repo, allow_heavy_index)?;
    let stats = index_repository(home, &repo)?;
    println!(
        "indexed files={} chunks={} symbols={} edges={}",
        stats.files_indexed, stats.chunks_indexed, stats.symbols_indexed, stats.edges_indexed
    );
    if vector {
        let summary = repo_context_mcp::vector_index_cli_summary(
            home,
            &repo.repo_id,
            Vec::new(),
            vector_limit,
            true,
        )?;
        print!("{summary}");
    } else {
        println!("vector_index skipped");
    }
    Ok(())
}

fn repo_status(home: &ContextHome, args: &[String]) -> Result<()> {
    let repos = if let Some(repo_arg) = args.first() {
        vec![resolve_repository(home, repo_arg)?]
    } else {
        list_repositories(home)?
    };
    if repos.is_empty() {
        println!("repositories 0");
        return Ok(());
    }
    for repo in repos {
        match index_status(home, &repo) {
            Ok(status) => {
                println!(
                    "{}\t{}\tindexed_files={}\tchunks={}\tsymbols={}\tedges={}\tstale={}\tdirty={}\thead={}",
                    repo.repo_id,
                    repo.canonical_path.display(),
                    status.files_indexed,
                    status.chunks_indexed,
                    status.symbols_indexed,
                    status.edges_indexed,
                    status.stale,
                    status.dirty,
                    status.current_head.as_deref().map(short_commit).unwrap_or("-")
                );
                if status.dirty {
                    println!("  dirty_paths {}", status.dirty_paths.join(", "));
                }
            }
            Err(err) => {
                println!(
                    "{}\t{}\tstatus_error={}",
                    repo.repo_id,
                    repo.canonical_path.display(),
                    err
                );
            }
        }
    }
    Ok(())
}

fn repo_worktrees(home: &ContextHome, args: &[String]) -> Result<()> {
    let repos = if let Some(repo_arg) = args.first() {
        vec![resolve_repository(home, repo_arg)?]
    } else {
        list_repositories(home)?
    };
    for repo in repos {
        let status = worktree_status(home, &repo)?;
        println!("repo {}", status.repo_id);
        println!("family {}", status.repo_family_id);
        println!("branch {}", status.current_branch.as_deref().unwrap_or("-"));
        println!(
            "head {}",
            status
                .current_head
                .as_deref()
                .map(short_commit)
                .unwrap_or("-")
        );
        if let Some(path) = status.git_common_dir.as_ref() {
            println!("git_common_dir {}", path.display());
        }
        println!(
            "worktrees registered={} discovered_unregistered={}",
            status.registered_siblings, status.discovered_unregistered
        );
        for worktree in status.worktrees {
            let registered = worktree.registered_repo_id.as_deref().unwrap_or("-");
            let branch = worktree.branch.as_deref().unwrap_or(if worktree.detached {
                "DETACHED"
            } else {
                "-"
            });
            println!(
                "- {}\tbranch={}\thead={}\tregistered={}\tprunable={}",
                worktree.path.display(),
                branch,
                worktree.head.as_deref().map(short_commit).unwrap_or("-"),
                registered,
                worktree.prunable
            );
        }
        if status.discovered_unregistered > 0 {
            println!("hint: repo-context repo sync-worktrees {}", status.repo_id);
        }
    }
    Ok(())
}

fn repo_sync_worktrees(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("repo sync-worktrees requires REPO_PATH_OR_ID".to_string())
    })?;
    let repo = resolve_repository(home, repo_arg)?;
    let status = worktree_status(home, &repo)?;
    let mut added = 0usize;
    for worktree in status.worktrees {
        if worktree.registered_repo_id.is_some() || worktree.prunable {
            continue;
        }
        let record = add_repository(home, &worktree.path)?;
        println!("registered {}", record.repo_id);
        println!("path {}", record.canonical_path.display());
        added += 1;
    }
    println!("worktrees_added {}", added);
    if added > 0 {
        println!("note: sync registers worktrees only; run `repo-context index <repo_id>` when you want to build context.");
    }
    Ok(())
}

fn short_commit(value: &str) -> &str {
    value.get(..7).unwrap_or(value)
}

fn index(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("index requires REPO_PATH_OR_ID".to_string())
    })?;
    let allow_heavy_index = args.iter().any(|arg| arg == "--allow-heavy-index");
    let repo = resolve_repository(home, repo_arg)?;
    warn_index_preflight(&repo, allow_heavy_index)?;
    let stats = index_repository(home, &repo)?;

    println!("indexed {}", stats.repo_id);
    println!("index {}", stats.index_file.display());
    println!("files seen {}", stats.files_seen);
    println!("files indexed {}", stats.files_indexed);
    println!("files skipped {}", stats.files_skipped);
    println!("chunks indexed {}", stats.chunks_indexed);
    println!("symbols indexed {}", stats.symbols_indexed);
    println!("edges indexed {}", stats.edges_indexed);
    if stats.files_seen == 0 {
        println!();
        println!("warning: git reported 0 tracked files for this repository.");
        println!("hint: run `git add -N .` to expose untracked files without staging content, or `git add .` before indexing.");
        println!(
            "hint: run `repo-context repo init-gitignore {}` before `git add -N .` on new repos.",
            repo.canonical_path.display()
        );
    }
    Ok(())
}

struct GitignoreInitReport {
    path: PathBuf,
    created: bool,
    patterns_added: Vec<String>,
    intent_to_add_cleanup_hint: bool,
}

fn init_repo_gitignore(path: &PathBuf) -> Result<GitignoreInitReport> {
    let canonical = if path.exists() {
        path.canonicalize()?
    } else {
        return Err(ContextError::NotFound(format!(
            "repository path not found: {}",
            path.display()
        )));
    };
    let gitignore_path = canonical.join(".gitignore");
    let existing = fs::read_to_string(&gitignore_path).unwrap_or_default();
    let created = !gitignore_path.exists();
    let mut patterns_added = Vec::<String>::new();
    let mut next = existing.clone();
    if !next.is_empty() && !next.ends_with('\n') {
        next.push('\n');
    }
    if !next.contains("# repo-context recommended ignores") {
        next.push_str("\n# repo-context recommended ignores\n");
    }
    for pattern in recommended_gitignore_patterns() {
        if !gitignore_has_pattern(&existing, pattern) {
            next.push_str(pattern);
            next.push('\n');
            patterns_added.push(pattern.to_string());
        }
    }
    if next != existing {
        fs::write(&gitignore_path, next)?;
    }
    let tracked = git_ls_files(&canonical).unwrap_or_default();
    let intent_to_add_cleanup_hint = tracked.iter().any(|path| is_generated_or_heavy_path(path));
    Ok(GitignoreInitReport {
        path: gitignore_path,
        created,
        patterns_added,
        intent_to_add_cleanup_hint,
    })
}

fn warn_index_preflight(
    repo: &repo_context_core::registry::RepositoryRecord,
    allow_heavy_index: bool,
) -> Result<()> {
    let files = git_ls_files(&repo.canonical_path)?;
    let heavy_paths = files
        .iter()
        .filter(|path| is_generated_or_heavy_path(path))
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    let reference_paths = files
        .iter()
        .filter(|path| is_reference_or_vendor_path(path))
        .take(10)
        .cloned()
        .collect::<Vec<_>>();
    if files.len() > 10_000 || !heavy_paths.is_empty() {
        println!(
            "warning: git is exposing {} files to the indexer.",
            files.len()
        );
        if !heavy_paths.is_empty() {
            println!(
                "warning: generated/heavy path sample: {}",
                heavy_paths.join(", ")
            );
        }
        println!(
            "hint: run `repo-context repo init-gitignore {}` before indexing fresh repositories.",
            repo.canonical_path.display()
        );
        println!("hint: if these were added with `git add -N .`, run `git reset target node_modules dist build coverage .repo-context repo-context-home storage .qdrant 2>/dev/null` before reindexing.");
        println!("hint: pass `--allow-heavy-index` only if you intentionally want generated files indexed.");
        println!();
        if !allow_heavy_index {
            return Err(ContextError::InvalidArgument(
                "refusing to index generated/heavy Git-visible paths".to_string(),
            ));
        }
    }
    if !reference_paths.is_empty() {
        println!(
            "warning: reference/vendor path sample is visible to the indexer: {}",
            reference_paths.join(", ")
        );
        println!("hint: keep copied comparison projects out of the main repo index unless you intentionally want cross-project context mixed in.");
        println!("hint: add them to .gitignore and run `git reset other-references vendor third_party 2>/dev/null` before reindexing.");
        println!();
    }
    Ok(())
}

fn vector_index(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("vector-index requires REPO_PATH_OR_ID".to_string())
    })?;
    let mut limit = 1000usize;
    let mut kinds = Vec::<String>::new();
    let mut clean_first = true;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--limit" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--limit requires a number".to_string())
                })?;
                limit = value.parse().map_err(|_| {
                    ContextError::InvalidArgument("--limit requires a number".to_string())
                })?;
                index += 2;
            }
            "--kinds" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument(
                        "--kinds requires comma-separated values".to_string(),
                    )
                })?;
                kinds = value
                    .split(',')
                    .map(str::trim)
                    .filter(|kind| !kind.is_empty())
                    .map(ToString::to_string)
                    .collect();
                index += 2;
            }
            "--no-clean-first" => {
                clean_first = false;
                index += 1;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown vector-index argument '{other}'"
                )));
            }
        }
    }
    let repo = resolve_repository(home, repo_arg)?;
    let summary =
        repo_context_mcp::vector_index_cli_summary(home, &repo.repo_id, kinds, limit, clean_first)?;
    print!("{summary}");
    Ok(())
}

fn verify(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("verify requires REPO_PATH_OR_ID".to_string())
    })?;
    let repo = resolve_repository(home, repo_arg)?;
    let status = index_status(home, &repo)?;
    let merkle = repo_merkle_tree(&repo, None)?;
    let vector_config = load_vector_config(home)?;
    let qdrant = qdrant_status(&vector_config.qdrant);

    println!("repo {}", repo.repo_id);
    println!("path {}", repo.canonical_path.display());
    println!(
        "index {}",
        if status.files_indexed > 0 {
            "present"
        } else {
            "empty"
        }
    );
    println!("files_indexed {}", status.files_indexed);
    println!("chunks_indexed {}", status.chunks_indexed);
    println!("symbols_indexed {}", status.symbols_indexed);
    println!("edges_indexed {}", status.edges_indexed);
    println!("stale {}", status.stale);
    println!("dirty {}", status.dirty);
    if status.dirty {
        println!("dirty_paths {}", status.dirty_paths.join(", "));
    }
    println!("merkle_root {}", merkle.root_hash);
    println!("merkle_files {}", merkle.file_count);
    println!("qdrant_url {}", qdrant.url);
    println!("qdrant_reachable {}", qdrant.reachable);
    if let Some(http_status) = qdrant.http_status {
        println!("qdrant_http_status {}", http_status);
    }
    if let Some(error) = qdrant.error {
        println!("qdrant_error {}", error);
    }
    println!(
        "ready {}",
        status.files_indexed > 0 && !status.stale && qdrant.reachable
    );
    let readiness = verify_readiness_label(
        status.files_indexed,
        status.stale,
        qdrant.reachable,
        status.dirty,
    );
    println!("readiness {readiness}");
    let actions = verify_actions(home, &repo, &status, qdrant.reachable);
    for action in actions.required {
        println!("next_action {action}");
    }
    for action in actions.optional {
        println!("optional_next_action {action}");
    }
    Ok(())
}

#[derive(Debug, Default)]
struct VerifyActions {
    required: Vec<String>,
    optional: Vec<String>,
}

fn verify_readiness_label(
    files_indexed: usize,
    stale: bool,
    qdrant_reachable: bool,
    dirty: bool,
) -> &'static str {
    if files_indexed == 0 {
        "needs_index"
    } else if stale {
        "needs_reindex"
    } else if !qdrant_reachable {
        "needs_qdrant"
    } else if dirty {
        "usable_with_dirty_worktree"
    } else {
        "ready"
    }
}

fn verify_actions(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    status: &repo_context_core::repo_map::IndexStatus,
    qdrant_reachable: bool,
) -> VerifyActions {
    let binary = current_binary_path();
    let home_arg = shell_arg(&home.root().display().to_string());
    let repo_arg = shell_arg(&repo.repo_id);
    let mut actions = VerifyActions::default();
    if status.files_indexed == 0 {
        actions
            .required
            .push(format!("{binary} --home {home_arg} index {repo_arg}"));
    } else if status.stale {
        actions
            .required
            .push(format!("{binary} --home {home_arg} index {repo_arg}"));
    }
    if !qdrant_reachable {
        actions
            .required
            .push("start Qdrant at the configured URL, then rerun verify".to_string());
    } else if status.files_indexed > 0 {
        actions.optional.push(format!(
            "{binary} --home {home_arg} vector-index {repo_arg} --limit 5000"
        ));
    }
    if status.dirty {
        actions.required.push(format!(
            "{binary} --home {home_arg} validate {repo_arg} --markdown"
        ));
    }
    if actions.required.is_empty() {
        actions
            .required
            .push("no required action; repo context is ready".to_string());
    }
    actions
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidationLevel {
    Pass,
    Warn,
    Fail,
}

impl ValidationLevel {
    fn label(self) -> &'static str {
        match self {
            ValidationLevel::Pass => "PASS",
            ValidationLevel::Warn => "WARN",
            ValidationLevel::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone)]
struct ValidationCheck {
    level: ValidationLevel,
    name: String,
    detail: String,
}

fn validate(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument("validate requires REPO_PATH_OR_ID or all".to_string())
    })?;
    if repo_arg == "go" {
        return validate_go(home, &args[1..]);
    }
    if matches!(repo_arg.as_str(), "tsjs" | "typescript" | "javascript") {
        return validate_tsjs(home, &args[1..]);
    }

    let mut query = None::<String>;
    let mut markdown = false;
    let mut strict = false;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--query" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--query requires text".to_string())
                })?;
                query = Some(value.clone());
                index += 2;
            }
            "--markdown" => {
                markdown = true;
                index += 1;
            }
            "--strict" => {
                strict = true;
                index += 1;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown validate argument '{other}'"
                )));
            }
        }
    }

    if matches!(repo_arg.as_str(), "release" | "beta") {
        return validate_release(home, repo_arg, query.as_deref(), markdown, strict);
    }

    let repositories = if repo_arg == "all" {
        let repositories = list_repositories(home)?;
        if repositories.is_empty() {
            return Err(ContextError::NotFound(
                "no repositories registered; run repo-context repo add PATH".to_string(),
            ));
        }
        repositories
    } else {
        vec![resolve_repository(home, repo_arg)?]
    };

    let mut overall_fail = false;
    let mut overall_warn = false;
    let mut repo_reports = Vec::new();
    for (repo_index, repo) in repositories.iter().enumerate() {
        if !markdown && repo_index > 0 {
            println!();
        }
        let checks = validate_repository(home, repo, query.as_deref())?;
        let repo_fail = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Fail);
        let repo_warn = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Warn);
        overall_fail |= repo_fail;
        overall_warn |= repo_warn;

        if markdown {
            repo_reports.push(ValidationRepoReport {
                repo_id: repo.repo_id.clone(),
                path: repo.canonical_path.display().to_string(),
                checks,
                verdict: validation_verdict(repo_fail, repo_warn),
                smoke_symbols: SmokeSymbolSuggestions::default(),
            });
        } else {
            println!("repo {}", repo.repo_id);
            println!("path {}", repo.canonical_path.display());
            for check in checks {
                println!(
                    "{:<4}  {:<24} {}",
                    check.level.label(),
                    check.name,
                    check.detail
                );
            }
            println!("overall {}", validation_verdict(repo_fail, repo_warn));
        }
    }

    if markdown {
        println!(
            "{}",
            render_validation_markdown(
                "repo-context validation report",
                None,
                &repo_reports,
                validation_verdict(overall_fail, overall_warn),
                !overall_fail,
                None,
            )
        );
    }

    if overall_fail {
        Err(ContextError::InvalidArgument(
            "validation failed; fix FAIL checks before trusting this repo context".to_string(),
        ))
    } else {
        if overall_warn {
            println!();
            println!(
                "note: WARN means usable with caveats; PASS means ready for routine agent use."
            );
        }
        Ok(())
    }
}

fn go_analyze(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument(
            "usage: repo-context go-analyze REPO_PATH_OR_ID [--symbol SYMBOL] [--limit N]"
                .to_string(),
        )
    })?;
    let mut symbol = None::<String>;
    let mut limit = 200usize;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--symbol" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--symbol requires a value".to_string())
                })?;
                symbol = Some(value.clone());
                index += 2;
            }
            "--limit" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--limit requires a number".to_string())
                })?;
                limit = value.parse::<usize>().map_err(|_| {
                    ContextError::InvalidArgument("--limit must be a positive integer".to_string())
                })?;
                index += 2;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown go-analyze argument '{other}'"
                )));
            }
        }
    }

    let repo = resolve_repository(home, repo_arg)?;
    let json = run_go_analyzer(home, &repo, &GoAnalyzerOptions { symbol, limit })?;
    print!("{json}");
    Ok(())
}

fn validate_go(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument(
            "usage: repo-context validate go REPO_PATH_OR_ID --symbol SYMBOL [--path GO_FILE] [--markdown]"
                .to_string(),
        )
    })?;
    let mut symbol = None::<String>;
    let mut path = None::<String>;
    let mut markdown = false;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--symbol" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--symbol requires text".to_string())
                })?;
                symbol = Some(value.clone());
                index += 2;
            }
            "--path" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument(
                        "--path requires a repository-relative Go file".to_string(),
                    )
                })?;
                path = Some(value.clone());
                index += 2;
            }
            "--markdown" => {
                markdown = true;
                index += 1;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown validate go argument '{other}'"
                )));
            }
        }
    }
    let symbol = symbol.ok_or_else(|| {
        ContextError::InvalidArgument(
            "validate go requires --symbol SYMBOL so the wiring smoke is repo-specific".to_string(),
        )
    })?;
    let repo = resolve_repository(home, repo_arg)?;
    let checks = validate_go_repository(home, &repo, &symbol, path.as_deref())?;
    let fail = checks
        .iter()
        .any(|check| check.level == ValidationLevel::Fail);
    let warn = checks
        .iter()
        .any(|check| check.level == ValidationLevel::Warn);
    let verdict = validation_verdict(fail, warn);

    if markdown {
        let report = ValidationRepoReport {
            repo_id: repo.repo_id.clone(),
            path: repo.canonical_path.display().to_string(),
            checks,
            verdict,
            smoke_symbols: SmokeSymbolSuggestions {
                go: Some(symbol.clone()),
                tsjs: None,
            },
        };
        println!(
            "{}",
            render_validation_markdown(
                "repo-context Go smoke report",
                None,
                &[report],
                verdict,
                !fail,
                None,
            )
        );
    } else {
        println!("repo-context Go smoke");
        println!("repo {}", repo.repo_id);
        println!("path {}", repo.canonical_path.display());
        println!("symbol {}", symbol);
        for check in &checks {
            print_validation_check(check);
        }
        println!("overall {verdict}");
        if warn && !fail {
            println!("note: WARN means usable with explicit Go caveats; package-aware imports and inferred receiver methods are indexed, but graph `who_uses` is conservative; use `go_analyze` for typed exact method queries.");
        }
    }

    if fail {
        Err(ContextError::InvalidArgument(
            "Go validation failed; fix FAIL checks before using this repo for Go beta feedback"
                .to_string(),
        ))
    } else {
        Ok(())
    }
}

fn validate_go_repository(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    symbol: &str,
    explicit_path: Option<&str>,
) -> Result<Vec<ValidationCheck>> {
    let mut checks = Vec::new();
    let languages = repo_language_counts(home, repo).unwrap_or_default();
    let go_files = languages
        .iter()
        .find(|(language, _)| language == "go")
        .map(|(_, count)| *count)
        .unwrap_or(0);
    checks.push(ValidationCheck {
        level: if go_files > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Fail
        },
        name: "go files".to_string(),
        detail: format!("count={go_files}"),
    });

    match index_status(home, repo) {
        Ok(status) => checks.push(ValidationCheck {
            level: if status.files_indexed > 0 && status.symbols_indexed > 0 {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "index".to_string(),
            detail: format!(
                "files={} chunks={} symbols={} edges={}",
                status.files_indexed,
                status.chunks_indexed,
                status.symbols_indexed,
                status.edges_indexed
            ),
        }),
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "index".to_string(),
            detail: err.to_string(),
        }),
    }

    let lexical = search_repository(home, repo, symbol, 5).unwrap_or_default();
    checks.push(ValidationCheck {
        level: if lexical.is_empty() {
            ValidationLevel::Warn
        } else {
            ValidationLevel::Pass
        },
        name: "lexical symbol search".to_string(),
        detail: format!(
            "query={symbol:?} results={} top={}",
            lexical.len(),
            lexical
                .first()
                .map(|result| result.path.as_str())
                .unwrap_or("none")
        ),
    });

    let go_package_status = go_package_index_status(home, repo).ok();
    checks.push(match &go_package_status {
        Some(status) if status.available => ValidationCheck {
            level: ValidationLevel::Pass,
            name: "go package index".to_string(),
            detail: format!(
                "go_list=available packages={} resolved_import_edges={}",
                status.packages, status.resolved_import_edges
            ),
        },
        Some(status) => ValidationCheck {
            level: ValidationLevel::Warn,
            name: "go package index".to_string(),
            detail: format!(
                "go_list=unavailable packages={} resolved_import_edges={} error={}",
                status.packages,
                status.resolved_import_edges,
                status.error.as_deref().unwrap_or("unknown")
            ),
        },
        None => ValidationCheck {
            level: ValidationLevel::Warn,
            name: "go package index".to_string(),
            detail: "status unavailable; reindex with Go installed for package-aware imports"
                .to_string(),
        },
    });

    let representative_path = explicit_path
        .map(ToString::to_string)
        .or_else(|| first_go_search_path(&lexical))
        .or_else(|| first_git_go_file(repo).ok().flatten());
    if let Some(path) = representative_path.as_deref() {
        match dependency_map(home, repo, path, true) {
            Ok(map) => checks.push(ValidationCheck {
                level: if map.imports.is_empty() {
                    ValidationLevel::Warn
                } else {
                    ValidationLevel::Pass
                },
                name: "go import edges".to_string(),
                detail: format!(
                    "path={} imports={} dependents={}",
                    path,
                    map.imports.len(),
                    map.dependents.len()
                ),
            }),
            Err(err) => checks.push(ValidationCheck {
                level: ValidationLevel::Warn,
                name: "go import edges".to_string(),
                detail: format!("path={path} {err}"),
            }),
        }
    } else {
        checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "go import edges".to_string(),
            detail: "no representative Go file found".to_string(),
        });
    }

    let reference_kinds = vec!["reference".to_string()];
    let cross_file_refs = who_uses(home, repo, symbol, 10, false, true, &reference_kinds)
        .map(|usage| usage.matches)
        .unwrap_or_default();
    let same_file_refs = who_uses(home, repo, symbol, 10, false, false, &reference_kinds)
        .map(|usage| usage.matches)
        .unwrap_or_default();
    checks.push(ValidationCheck {
        level: if !same_file_refs.is_empty() {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go same-file refs".to_string(),
        detail: format!(
            "symbol={} cross_file={} same_file={} caveat=graph who_uses is conservative for some Go cross-file refs; use go_analyze for typed exact method queries",
            symbol,
            cross_file_refs.len(),
            same_file_refs.len()
        ),
    });

    checks.push(go_typed_analyzer_check(home, repo, symbol));
    checks.push(go_ast_smoke_check(repo));
    checks.push(go_route_framework_smoke_check(home, repo));
    checks.push(go_test_context_smoke_check(repo));

    checks.push(ValidationCheck {
        level: if go_files > 0 && !lexical.is_empty() && representative_path.is_some() {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go release benchmark readiness".to_string(),
        detail: format!(
            "files={} lexical_results={} representative_path={} same_file_refs={} package_index={} fallback=wiring_search+grep_ast+search_code",
            go_files,
            lexical.len(),
            representative_path.as_deref().unwrap_or("none"),
            same_file_refs.len(),
            go_package_status
                .as_ref()
                .map(|status| if status.available { "available" } else { "unavailable" })
                .unwrap_or("unknown")
        ),
    });

    checks.push(ValidationCheck {
        level: ValidationLevel::Pass,
        name: "agent guidance".to_string(),
        detail:
            "use MCP wiring_search first; package-aware imports and inferred receiver methods are indexed, with grep_ast/search_code as fallback for unresolved Go wiring"
                .to_string(),
    });

    Ok(checks)
}

fn first_go_search_path(results: &[repo_context_core::search::SearchResult]) -> Option<String> {
    results
        .iter()
        .find(|result| language_for_path(&result.path).as_deref() == Some("go"))
        .map(|result| result.path.clone())
}

fn first_git_go_file(
    repo: &repo_context_core::registry::RepositoryRecord,
) -> Result<Option<String>> {
    Ok(git_ls_files(&repo.canonical_path)?
        .into_iter()
        .find(|path| language_for_path(path).as_deref() == Some("go")))
}

fn go_typed_analyzer_check(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    symbol: &str,
) -> ValidationCheck {
    let result = run_go_analyzer(
        home,
        repo,
        &GoAnalyzerOptions {
            symbol: Some(symbol.to_string()),
            limit: 20,
        },
    );
    let Ok(json) = result else {
        return ValidationCheck {
            level: ValidationLevel::Warn,
            name: "go typed analyzer".to_string(),
            detail: "embedded analyzer unavailable; use go-analyze for details".to_string(),
        };
    };
    let Ok(value) = serde_json::from_str::<Value>(&json) else {
        return ValidationCheck {
            level: ValidationLevel::Warn,
            name: "go typed analyzer".to_string(),
            detail: "embedded analyzer returned non-JSON output".to_string(),
        };
    };
    let metrics = value.get("metrics").unwrap_or(&Value::Null);
    let packages = metrics.get("packages").and_then(Value::as_u64).unwrap_or(0);
    let typed_packages = metrics
        .get("typed_packages")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let definitions = metrics
        .get("definitions")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let references = metrics
        .get("references")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let implementations = metrics
        .get("implementations")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let failures = metrics
        .get("type_check_failures")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let matched_packages = value
        .get("packages")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let facts = definitions + references + implementations;
    ValidationCheck {
        level: if facts > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go typed analyzer".to_string(),
        detail: format!(
            "symbol={} packages={} typed_packages={} matched_packages={} definitions={} references={} implementations={} type_check_failures={} caveat=partial when third-party export data is unavailable",
            symbol,
            packages,
            typed_packages,
            matched_packages,
            definitions,
            references,
            implementations,
            failures
        ),
    }
}

fn go_ast_smoke_check(repo: &repo_context_core::registry::RepositoryRecord) -> ValidationCheck {
    let patterns = [
        ("functions", "func $NAME($$$ARGS) { $$$BODY }"),
        (
            "receiver_methods",
            "func ($RECV) $NAME($$$ARGS) { $$$BODY }",
        ),
        ("structs", "type $NAME struct { $$$BODY }"),
    ];
    let mut details = Vec::new();
    let mut total_matches = 0usize;
    let mut scanned = 0usize;
    for (label, pattern) in patterns {
        match grep_ast(
            repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: Some("go".to_string()),
                path_prefix: None,
                limit: 8,
                max_excerpt_chars: 180,
            },
        ) {
            Ok(result) => {
                scanned = scanned.max(result.files_scanned);
                total_matches += result.matches.len();
                details.push(format!("{label}={}", result.matches.len()));
            }
            Err(err) => details.push(format!("{label}=error({err})")),
        }
    }
    ValidationCheck {
        level: if total_matches > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go ast fallback".to_string(),
        detail: format!(
            "files_scanned={} total_matches={} {}",
            scanned,
            total_matches,
            details.join(" ")
        ),
    }
}

fn go_route_framework_smoke_check(
    _home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
) -> ValidationCheck {
    let patterns = [
        ("gin_echo_fiber_chi_get", "$ROUTER.GET($$$ARGS)"),
        ("gin_echo_fiber_chi_post", "$ROUTER.POST($$$ARGS)"),
        ("stdlib_mux_handle", "$MUX.Handle($$$ARGS)"),
        ("stdlib_mux_handle_func", "$MUX.HandleFunc($$$ARGS)"),
        ("stdlib_handle_func", "http.HandleFunc($$$ARGS)"),
    ];
    let mut details = Vec::new();
    let mut total_matches = 0usize;
    let mut scanned = 0usize;
    for (label, pattern) in patterns {
        match grep_ast(
            repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: Some("go".to_string()),
                path_prefix: None,
                limit: 12,
                max_excerpt_chars: 180,
            },
        ) {
            Ok(result) => {
                scanned = scanned.max(result.files_scanned);
                total_matches += result.matches.len();
                details.push(format!("{label}={}", result.matches.len()));
            }
            Err(err) => details.push(format!("{label}=error({err})")),
        }
    }
    let source_hits = go_route_source_hits(repo);
    total_matches += source_hits.len();
    details.push(format!("source_hits={}", source_hits.len()));
    if !source_hits.is_empty() {
        details.push(format!(
            "sample={}",
            source_hits
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    ValidationCheck {
        level: if total_matches > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go route framework smoke".to_string(),
        detail: format!(
            "files_scanned={} route_matches={} {} frameworks=gin/echo/fiber/chi/net_http",
            scanned,
            total_matches,
            details.join(" ")
        ),
    }
}

fn go_route_source_hits(repo: &repo_context_core::registry::RepositoryRecord) -> Vec<String> {
    let route_tokens = [
        ".GET(",
        ".POST(",
        ".PUT(",
        ".PATCH(",
        ".DELETE(",
        ".Handle(",
        ".HandleFunc(",
        "http.HandleFunc(",
        "gin.Context",
        "echo.Context",
        "fiber.Ctx",
    ];
    git_ls_files(&repo.canonical_path)
        .unwrap_or_default()
        .into_iter()
        .filter(|path| path.ends_with(".go"))
        .filter_map(|path| {
            let full_path = repo.canonical_path.join(&path);
            let content = fs::read_to_string(full_path).ok()?;
            if route_tokens.iter().any(|token| content.contains(token)) {
                Some(path)
            } else {
                None
            }
        })
        .collect()
}

fn go_test_context_smoke_check(
    repo: &repo_context_core::registry::RepositoryRecord,
) -> ValidationCheck {
    let test_files = git_ls_files(&repo.canonical_path)
        .unwrap_or_default()
        .into_iter()
        .filter(|path| path.ends_with("_test.go"))
        .count();
    let patterns = [
        ("test_functions", "func Test$NAME($$$ARGS) { $$$BODY }"),
        ("table_cases", "[]struct { $$$BODY }"),
    ];
    let mut total_matches = 0usize;
    let mut details = Vec::new();
    for (label, pattern) in patterns {
        match grep_ast(
            repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: Some("go".to_string()),
                path_prefix: None,
                limit: 12,
                max_excerpt_chars: 180,
            },
        ) {
            Ok(result) => {
                total_matches += result.matches.len();
                details.push(format!("{label}={}", result.matches.len()));
            }
            Err(err) => details.push(format!("{label}=error({err})")),
        }
    }
    ValidationCheck {
        level: if test_files > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "go test context smoke".to_string(),
        detail: format!(
            "test_files={} ast_test_matches={} {}",
            test_files,
            total_matches,
            details.join(" ")
        ),
    }
}

fn validate_tsjs(home: &ContextHome, args: &[String]) -> Result<()> {
    let repo_arg = args.first().ok_or_else(|| {
        ContextError::InvalidArgument(
            "usage: repo-context validate tsjs REPO_PATH_OR_ID --symbol SYMBOL [--path TS_OR_JS_FILE] [--markdown]"
                .to_string(),
        )
    })?;
    let mut symbol = None::<String>;
    let mut path = None::<String>;
    let mut markdown = false;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--symbol" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--symbol requires text".to_string())
                })?;
                symbol = Some(value.clone());
                index += 2;
            }
            "--path" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument(
                        "--path requires a repository-relative TS/JS file".to_string(),
                    )
                })?;
                path = Some(value.clone());
                index += 2;
            }
            "--markdown" => {
                markdown = true;
                index += 1;
            }
            other => {
                return Err(ContextError::InvalidArgument(format!(
                    "unknown validate tsjs argument '{other}'"
                )));
            }
        }
    }
    let symbol = symbol.ok_or_else(|| {
        ContextError::InvalidArgument(
            "validate tsjs requires --symbol SYMBOL so the graph smoke is repo-specific"
                .to_string(),
        )
    })?;
    let repo = resolve_repository(home, repo_arg)?;
    let checks = validate_tsjs_repository(home, &repo, &symbol, path.as_deref())?;
    let fail = checks
        .iter()
        .any(|check| check.level == ValidationLevel::Fail);
    let warn = checks
        .iter()
        .any(|check| check.level == ValidationLevel::Warn);
    let verdict = validation_verdict(fail, warn);

    if markdown {
        let report = ValidationRepoReport {
            repo_id: repo.repo_id.clone(),
            path: repo.canonical_path.display().to_string(),
            checks,
            verdict,
            smoke_symbols: SmokeSymbolSuggestions {
                go: None,
                tsjs: Some(symbol.clone()),
            },
        };
        println!(
            "{}",
            render_validation_markdown(
                "repo-context TS/JS smoke report",
                None,
                &[report],
                verdict,
                !fail,
                None,
            )
        );
    } else {
        println!("repo-context TS/JS smoke");
        println!("repo {}", repo.repo_id);
        println!("path {}", repo.canonical_path.display());
        println!("symbol {}", symbol);
        for check in &checks {
            print_validation_check(check);
        }
        println!("overall {verdict}");
        if warn && !fail {
            println!("note: WARN means usable with explicit caveats; inspect missing reference or AST signals before beta handoff.");
        }
    }

    if fail {
        Err(ContextError::InvalidArgument(
            "TS/JS validation failed; fix FAIL checks before using this repo for TS/JS beta feedback"
                .to_string(),
        ))
    } else {
        Ok(())
    }
}

fn validate_tsjs_repository(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    symbol: &str,
    explicit_path: Option<&str>,
) -> Result<Vec<ValidationCheck>> {
    let mut checks = Vec::new();
    let languages = repo_language_counts(home, repo).unwrap_or_default();
    let tsjs_files = languages
        .iter()
        .filter(|(language, _)| {
            matches!(
                language.as_str(),
                "typescript" | "javascript" | "tsx" | "jsx"
            )
        })
        .map(|(_, count)| *count)
        .sum::<usize>();
    checks.push(ValidationCheck {
        level: if tsjs_files > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Fail
        },
        name: "ts/js files".to_string(),
        detail: format!("count={tsjs_files}"),
    });

    match index_status(home, repo) {
        Ok(status) => checks.push(ValidationCheck {
            level: if status.files_indexed > 0
                && status.symbols_indexed > 0
                && status.edges_indexed > 0
            {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "index graph".to_string(),
            detail: format!(
                "files={} chunks={} symbols={} edges={}",
                status.files_indexed,
                status.chunks_indexed,
                status.symbols_indexed,
                status.edges_indexed
            ),
        }),
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "index graph".to_string(),
            detail: err.to_string(),
        }),
    }

    let lexical = search_repository(home, repo, symbol, 5).unwrap_or_default();
    checks.push(ValidationCheck {
        level: if lexical.is_empty() {
            ValidationLevel::Warn
        } else {
            ValidationLevel::Pass
        },
        name: "lexical symbol search".to_string(),
        detail: format!(
            "query={symbol:?} results={} top={}",
            lexical.len(),
            lexical
                .first()
                .map(|result| result.path.as_str())
                .unwrap_or("none")
        ),
    });

    let representative_path = explicit_path
        .map(ToString::to_string)
        .or_else(|| first_tsjs_search_path(&lexical))
        .or_else(|| first_git_tsjs_file(repo).ok().flatten());
    if let Some(path) = representative_path.as_deref() {
        match dependency_map(home, repo, path, true) {
            Ok(map) => checks.push(ValidationCheck {
                level: if map.imports.is_empty()
                    && map.exports.is_empty()
                    && map.dependents.is_empty()
                {
                    ValidationLevel::Warn
                } else {
                    ValidationLevel::Pass
                },
                name: "ts/js graph edges".to_string(),
                detail: format!(
                    "path={} imports={} exports={} dependents={}",
                    path,
                    map.imports.len(),
                    map.exports.len(),
                    map.dependents.len()
                ),
            }),
            Err(err) => checks.push(ValidationCheck {
                level: ValidationLevel::Warn,
                name: "ts/js graph edges".to_string(),
                detail: format!("path={path} {err}"),
            }),
        }
    } else {
        checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "ts/js graph edges".to_string(),
            detail: "no representative TS/JS file found".to_string(),
        });
    }

    let reference_kinds = vec!["reference".to_string()];
    let cross_file_refs = who_uses(home, repo, symbol, 10, false, true, &reference_kinds)
        .map(|usage| usage.matches)
        .unwrap_or_default();
    let all_refs = who_uses(home, repo, symbol, 10, false, false, &reference_kinds)
        .map(|usage| usage.matches)
        .unwrap_or_default();
    checks.push(ValidationCheck {
        level: if !cross_file_refs.is_empty() || !all_refs.is_empty() {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "ts/js reference refs".to_string(),
        detail: format!(
            "symbol={} cross_file={} all_refs={}",
            symbol,
            cross_file_refs.len(),
            all_refs.len()
        ),
    });

    checks.push(tsjs_ast_smoke_check(repo));
    checks.push(ValidationCheck {
        level: ValidationLevel::Pass,
        name: "agent guidance".to_string(),
        detail:
            "use MCP hybrid_context_pack/context_report for architecture and dependency_map/who_uses/reference_context for wiring"
                .to_string(),
    });

    Ok(checks)
}

fn first_tsjs_search_path(results: &[repo_context_core::search::SearchResult]) -> Option<String> {
    results
        .iter()
        .find(|result| is_tsjs_language_path(&result.path))
        .map(|result| result.path.clone())
}

fn first_git_tsjs_file(
    repo: &repo_context_core::registry::RepositoryRecord,
) -> Result<Option<String>> {
    Ok(git_ls_files(&repo.canonical_path)?
        .into_iter()
        .find(|path| is_tsjs_language_path(path)))
}

fn is_tsjs_language_path(path: &str) -> bool {
    matches!(
        language_for_path(path).as_deref(),
        Some("typescript" | "javascript")
    )
}

fn tsjs_ast_smoke_check(repo: &repo_context_core::registry::RepositoryRecord) -> ValidationCheck {
    let patterns = [
        (
            "ts_functions",
            "function $NAME($$$ARGS) { $$$BODY }",
            "typescript",
        ),
        (
            "ts_imports",
            "import $$$IMPORTS from '$MODULE'",
            "typescript",
        ),
        (
            "js_functions",
            "function $NAME($$$ARGS) { $$$BODY }",
            "javascript",
        ),
        (
            "js_imports",
            "import $$$IMPORTS from '$MODULE'",
            "javascript",
        ),
    ];
    let mut details = Vec::new();
    let mut total_matches = 0usize;
    let mut scanned = 0usize;
    for (label, pattern, language) in patterns {
        match grep_ast(
            repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: Some(language.to_string()),
                path_prefix: None,
                limit: 8,
                max_excerpt_chars: 180,
            },
        ) {
            Ok(result) => {
                scanned = scanned.max(result.files_scanned);
                total_matches += result.matches.len();
                details.push(format!("{label}={}", result.matches.len()));
            }
            Err(err) => details.push(format!("{label}=error({err})")),
        }
    }
    ValidationCheck {
        level: if total_matches > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "ts/js ast fallback".to_string(),
        detail: format!(
            "files_scanned={} total_matches={} {}",
            scanned,
            total_matches,
            details.join(" ")
        ),
    }
}

fn tsjs_framework_smoke_check(
    repo: &repo_context_core::registry::RepositoryRecord,
) -> ValidationCheck {
    let patterns = [
        ("express_get", "$APP.get($$$ARGS)", "javascript"),
        ("express_post", "$APP.post($$$ARGS)", "javascript"),
        ("hono_get", "$APP.get($$$ARGS)", "typescript"),
        ("hono_post", "$APP.post($$$ARGS)", "typescript"),
        (
            "next_handler",
            "export function $NAME($$$ARGS) { $$$BODY }",
            "typescript",
        ),
        ("nestjs_controller", "@Controller($$$ARGS)", "typescript"),
    ];
    let mut details = Vec::new();
    let mut total_matches = 0usize;
    let mut scanned = 0usize;
    for (label, pattern, language) in patterns {
        match grep_ast(
            repo,
            &AstSearchOptions {
                pattern: pattern.to_string(),
                language: Some(language.to_string()),
                path_prefix: None,
                limit: 12,
                max_excerpt_chars: 180,
            },
        ) {
            Ok(result) => {
                scanned = scanned.max(result.files_scanned);
                total_matches += result.matches.len();
                details.push(format!("{label}={}", result.matches.len()));
            }
            Err(err) => details.push(format!("{label}=error({err})")),
        }
    }
    let source_hits = tsjs_framework_source_hits(repo);
    total_matches += source_hits.len();
    details.push(format!("source_hits={}", source_hits.len()));
    if !source_hits.is_empty() {
        details.push(format!(
            "sample={}",
            source_hits
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    ValidationCheck {
        level: if total_matches > 0 {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "ts/js framework smoke".to_string(),
        detail: format!(
            "files_scanned={} framework_matches={} {} frameworks=hono/express/next/nest",
            scanned,
            total_matches,
            details.join(" ")
        ),
    }
}

fn tsjs_framework_source_hits(repo: &repo_context_core::registry::RepositoryRecord) -> Vec<String> {
    let tokens = [
        "new Hono",
        "from 'hono'",
        "from \"hono\"",
        "express()",
        "from 'express'",
        "from \"express\"",
        "@Controller",
        "@Get(",
        "@Post(",
        "NextRequest",
        "NextResponse",
        "export async function GET",
        "export async function POST",
    ];
    git_ls_files(&repo.canonical_path)
        .unwrap_or_default()
        .into_iter()
        .filter(|path| is_tsjs_language_path(path))
        .filter_map(|path| {
            let content = fs::read_to_string(repo.canonical_path.join(&path)).ok()?;
            if tokens.iter().any(|token| content.contains(token)) {
                Some(path)
            } else {
                None
            }
        })
        .collect()
}

fn validate_release(
    home: &ContextHome,
    mode: &str,
    explicit_query: Option<&str>,
    markdown: bool,
    strict: bool,
) -> Result<()> {
    let repositories = list_repositories(home)?;
    let mut release_checks = Vec::<ValidationCheck>::new();
    release_checks.extend(validate_release_installation(home));
    release_checks.extend(validate_release_model_layers(home));
    release_checks.push(ValidationCheck {
        level: if repositories.is_empty() {
            ValidationLevel::Fail
        } else {
            ValidationLevel::Pass
        },
        name: "registered repos".to_string(),
        detail: repositories.len().to_string(),
    });
    release_checks.extend(validate_release_docs());
    release_checks.extend(validate_release_mcp_tools());
    if strict {
        release_checks.extend(strict_release_gates(&release_checks));
    }

    let mut overall_fail = release_checks
        .iter()
        .any(|check| check.level == ValidationLevel::Fail);
    let mut overall_warn = release_checks
        .iter()
        .any(|check| check.level == ValidationLevel::Warn);

    if !markdown {
        println!("repo-context {mode} validation");
        println!();
        println!("release checks");
        for check in &release_checks {
            print_validation_check(check);
        }
    }

    let mut repo_reports = Vec::new();
    for repo in &repositories {
        if !markdown {
            println!();
            println!("repo {}", repo.repo_id);
            println!("path {}", repo.canonical_path.display());
        }
        let mut checks = validate_repository(home, repo, explicit_query)?;
        checks.extend(validate_release_repository_extras(home, repo));
        if strict {
            checks.extend(strict_repository_gates(&checks));
        }
        let repo_fail = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Fail);
        let repo_warn = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Warn);
        overall_fail |= repo_fail;
        overall_warn |= repo_warn;
        if markdown {
            let smoke_symbols = smoke_symbol_suggestions(home, repo);
            repo_reports.push(ValidationRepoReport {
                repo_id: repo.repo_id.clone(),
                path: repo.canonical_path.display().to_string(),
                checks,
                verdict: validation_verdict(repo_fail, repo_warn),
                smoke_symbols,
            });
        } else {
            for check in &checks {
                print_validation_check(check);
            }
            println!("overall {}", validation_verdict(repo_fail, repo_warn));
        }
    }

    let verdict = validation_verdict(overall_fail, overall_warn);
    if markdown {
        println!(
            "{}",
            render_validation_markdown(
                if strict && mode == "beta" {
                    "repo-context beta strict validation report"
                } else if strict {
                    "repo-context release strict validation report"
                } else if mode == "beta" {
                    "repo-context beta validation report"
                } else {
                    "repo-context release validation report"
                },
                Some(&release_checks),
                &repo_reports,
                verdict,
                !overall_fail,
                Some(&format!(
                    "{} --home {}",
                    current_binary_path(),
                    home.root().display()
                )),
            )
        );
    } else {
        println!();
        if strict {
            println!("{mode} strict overall {verdict}");
        } else {
            println!("{mode} overall {verdict}");
        }
    }
    if overall_fail {
        Err(ContextError::InvalidArgument(format!(
            "{mode} validation failed; fix FAIL checks before beta handoff"
        )))
    } else {
        if !markdown {
            println!("usable_for_beta {}", !overall_fail);
            if overall_warn {
                println!("note: WARN means usable with explicit caveats; PASS means ready for routine beta use.");
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct ValidationRepoReport {
    repo_id: String,
    path: String,
    checks: Vec<ValidationCheck>,
    verdict: &'static str,
    smoke_symbols: SmokeSymbolSuggestions,
}

#[derive(Debug, Default, Clone)]
struct SmokeSymbolSuggestions {
    go: Option<String>,
    tsjs: Option<String>,
}

fn smoke_symbol_suggestions(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
) -> SmokeSymbolSuggestions {
    let map = repo_context_core::repo_map::repo_map(
        home,
        repo,
        &repo_context_core::repo_map::RepoMapOptions {
            symbol_limit: 10_000,
            roles: Vec::new(),
            focus: Vec::new(),
        },
    );
    let Ok(map) = map else {
        return SmokeSymbolSuggestions::default();
    };

    SmokeSymbolSuggestions {
        go: best_smoke_symbol(&map.symbols, &["go"]),
        tsjs: best_smoke_symbol(&map.symbols, &["typescript", "javascript", "tsx", "jsx"]),
    }
}

fn best_smoke_symbol(symbols: &[SymbolEntry], languages: &[&str]) -> Option<String> {
    symbols
        .iter()
        .filter(|symbol| {
            symbol
                .language
                .as_deref()
                .map(|language| languages.iter().any(|allowed| allowed == &language))
                .unwrap_or(false)
        })
        .filter(|symbol| !symbol.name.trim().is_empty())
        .filter(|symbol| !is_low_value_smoke_symbol_name(&symbol.name))
        .map(|symbol| (smoke_symbol_score(symbol), symbol))
        .filter(|(score, _)| *score > 0)
        .max_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| right.1.path.cmp(&left.1.path))
                .then_with(|| right.1.line_start.cmp(&left.1.line_start))
        })
        .map(|(_, symbol)| symbol.name.clone())
}

fn smoke_symbol_score(symbol: &SymbolEntry) -> i32 {
    let mut score = match symbol.symbol_kind.as_str() {
        "class" | "interface" | "struct" | "type" => 90,
        "function" | "method" => 80,
        "schema" | "model" => 70,
        "route" => 55,
        "constant" => 45,
        "variable" => 25,
        _ => 20,
    };

    if is_identifier_like(&symbol.name) {
        score += 20;
    } else {
        score -= 40;
    }
    if symbol
        .name
        .chars()
        .next()
        .map(|ch| ch.is_ascii_uppercase())
        .unwrap_or(false)
    {
        score += 15;
    }
    if symbol.name.len() >= 4 {
        score += 5;
    }

    let path = symbol.path.to_ascii_lowercase();
    let normalized_name = smoke_symbol_domain_name(&symbol.name);
    if !normalized_name.is_empty() && path.contains(&normalized_name) {
        score += 35;
    }
    if symbol.name.starts_with('I')
        && symbol
            .name
            .chars()
            .nth(1)
            .map(|ch| ch.is_ascii_uppercase())
            .unwrap_or(false)
    {
        score -= 10;
    }
    if path.contains("test") || path.contains("spec") || path.contains("mock") {
        score -= 45;
    }
    for marker in [
        "/routes/",
        "/handler/",
        "/server/",
        "/mcp",
        "/models/",
        "/schemas/",
        "/service",
        "/domain/",
    ] {
        if path.contains(marker) {
            score += 10;
        }
    }

    score
}

fn smoke_symbol_domain_name(name: &str) -> String {
    let without_interface_prefix = if name.starts_with('I')
        && name
            .chars()
            .nth(1)
            .map(|ch| ch.is_ascii_uppercase())
            .unwrap_or(false)
    {
        &name[1..]
    } else {
        name
    };
    without_interface_prefix
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

fn is_low_value_smoke_symbol_name(name: &str) -> bool {
    matches!(
        name,
        "main" | "init" | "default" | "run" | "setup" | "test" | "describe" | "it"
    )
}

fn is_identifier_like(value: &str) -> bool {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn validation_verdict(fail: bool, warn: bool) -> &'static str {
    if fail {
        "FAIL"
    } else if warn {
        "WARN"
    } else {
        "PASS"
    }
}

fn render_validation_markdown(
    title: &str,
    release_checks: Option<&[ValidationCheck]>,
    repo_reports: &[ValidationRepoReport],
    overall: &str,
    usable_for_beta: bool,
    command_prefix: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {title}\n\n"));
    out.push_str(&format!("- overall: `{overall}`\n"));
    out.push_str(&format!("- usable_for_beta: `{usable_for_beta}`\n"));
    out.push_str("- note: `WARN` means usable with explicit caveats; `FAIL` blocks trusted beta handoff.\n\n");

    if let Some(checks) = release_checks {
        out.push_str("## Release Checks\n\n");
        out.push_str("| Status | Check | Detail |\n");
        out.push_str("| --- | --- | --- |\n");
        for check in checks {
            out.push_str(&format!(
                "| {} | {} | {} |\n",
                check.level.label(),
                markdown_escape(&check.name),
                markdown_escape(&check.detail)
            ));
        }
        out.push('\n');
    }

    for report in repo_reports {
        out.push_str(&format!(
            "## Repository `{}`\n\n",
            markdown_escape(&report.repo_id)
        ));
        out.push_str(&format!("- path: `{}`\n", markdown_escape(&report.path)));
        out.push_str(&format!("- overall: `{}`\n\n", report.verdict));
        out.push_str("| Status | Check | Detail |\n");
        out.push_str("| --- | --- | --- |\n");
        for check in &report.checks {
            out.push_str(&format!(
                "| {} | {} | {} |\n",
                check.level.label(),
                markdown_escape(&check.name),
                markdown_escape(&check.detail)
            ));
        }
        out.push('\n');
    }

    append_validation_next_commands(
        &mut out,
        release_checks.is_some(),
        repo_reports,
        command_prefix,
    );
    append_security_remediation_commands(&mut out, repo_reports);

    out.push_str("## Beta Reviewer Notes\n\n");
    out.push_str("- Paste this report with the agent prompt used.\n");
    out.push_str("- Treat security warnings and generated/heavy indexing warnings as high-signal feedback.\n");
    out.push_str("- For Go wiring gaps, prefer `go_analyze`, `wiring_search`, `grep_ast`, and `search_code`; package-aware imports and common inferred receiver-method edges are indexed, while graph `who_uses` stays conservative for some cross-file refs.\n");
    out
}

fn append_security_remediation_commands(out: &mut String, repo_reports: &[ValidationRepoReport]) {
    let mut seen = std::collections::BTreeSet::<(String, String)>::new();
    let mut remediations = Vec::<(&str, String)>::new();
    for report in repo_reports {
        for check in &report.checks {
            let Some(command) = extract_remediation_command(&check.detail) else {
                continue;
            };
            if seen.insert((report.repo_id.clone(), command.clone())) {
                remediations.push((&report.repo_id, command));
            }
        }
    }
    if remediations.is_empty() {
        return;
    }

    out.push_str("## Security Remediation Commands\n\n");
    out.push_str("Run these only after reviewing the sensitive paths. They untrack files from Git but do not delete local copies.\n\n");
    for (repo_id, command) in remediations {
        out.push_str(&format!("Repository `{}`:\n\n", markdown_escape(repo_id)));
        out.push_str("```bash\n");
        out.push_str(&command);
        out.push_str("\n```\n\n");
    }
}

fn extract_remediation_command(detail: &str) -> Option<String> {
    let marker = "remediation=\"";
    let start = detail.find(marker)? + marker.len();
    let rest = &detail[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn append_validation_next_commands(
    out: &mut String,
    include_release_guidance: bool,
    repo_reports: &[ValidationRepoReport],
    command_prefix: Option<&str>,
) {
    if !include_release_guidance {
        return;
    }

    let mut commands = Vec::<String>::new();
    let cli = command_prefix.unwrap_or("repo-context --home <repo-context-home>");
    for report in repo_reports {
        let has_go = report
            .checks
            .iter()
            .any(|check| check.name == "go release smoke guidance");
        let has_tsjs = report
            .checks
            .iter()
            .any(|check| check.name == "ts/js release smoke guidance");
        let tsjs_is_secondary = report
            .checks
            .iter()
            .any(|check| check.name == "ts/js secondary baseline");
        if has_go {
            let symbol = report
                .smoke_symbols
                .go
                .as_deref()
                .unwrap_or("<important-go-symbol>");
            let symbol_arg = shell_arg(symbol);
            let symbol_json = json_string(symbol);
            commands.push(format!(
                "{cli} validate go {} --symbol {} --markdown",
                report.repo_id, symbol_arg
            ));
            commands.push(format!(
                "MCP: wiring_search {{\"repo_id\":\"{}\",\"query\":{},\"language\":\"go\"}}",
                report.repo_id, symbol_json
            ));
        }
        if has_tsjs && !tsjs_is_secondary {
            let symbol = report
                .smoke_symbols
                .tsjs
                .as_deref()
                .unwrap_or("<important-ts-js-symbol>");
            let symbol_arg = shell_arg(symbol);
            commands.push(format!(
                "{cli} validate tsjs {} --symbol {} --markdown",
                report.repo_id, symbol_arg
            ));
            commands.push(format!(
                "MCP: hybrid_context_pack {{\"repo_id\":\"{}\",\"query\":\"evaluate <domain> architecture\",\"discovery_limit\":12,\"limit\":8,\"token_budget\":8000}}",
                report.repo_id
            ));
        }
    }

    if commands.is_empty() {
        return;
    }

    out.push_str("## Next Commands\n\n");
    out.push_str("Run the language-specific smoke that matches the repo, then ask the agent to use the paired MCP workflow.\n\n");
    out.push_str("```text\n");
    for command in commands {
        out.push_str(&command);
        out.push('\n');
    }
    out.push_str("```\n\n");
}

fn markdown_escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('|', "\\|")
        .replace('\n', "<br>")
}

fn shell_arg(value: &str) -> String {
    if value.chars().all(|ch| {
        ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':' | '<' | '>')
    }) {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

fn print_validation_check(check: &ValidationCheck) {
    println!(
        "{:<4}  {:<24} {}",
        check.level.label(),
        check.name,
        check.detail
    );
}

fn strict_release_gates(checks: &[ValidationCheck]) -> Vec<ValidationCheck> {
    let docs_missing = checks
        .iter()
        .filter(|check| check.name.starts_with("doc ") && check.level != ValidationLevel::Pass)
        .map(|check| check.name.trim_start_matches("doc ").to_string())
        .collect::<Vec<_>>();
    let qdrant_ready = checks
        .iter()
        .any(|check| check.name == "doctor qdrant" && check.level == ValidationLevel::Pass);
    let critical_tools_ready = checks
        .iter()
        .any(|check| check.name == "mcp critical tools" && check.level == ValidationLevel::Pass);

    vec![
        ValidationCheck {
            level: if docs_missing.is_empty() {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "strict docs".to_string(),
            detail: if docs_missing.is_empty() {
                "all beta/release docs present".to_string()
            } else {
                format!("missing {}", docs_missing.join(", "))
            },
        },
        ValidationCheck {
            level: if qdrant_ready {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "strict qdrant".to_string(),
            detail: if qdrant_ready {
                "reachable; vector-backed validation can run".to_string()
            } else {
                "Qdrant must be reachable for strict TS/JS+Go beta release validation".to_string()
            },
        },
        ValidationCheck {
            level: if critical_tools_ready {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "strict mcp tools".to_string(),
            detail: if critical_tools_ready {
                "critical MCP tool surface present".to_string()
            } else {
                "critical MCP tools missing; agents cannot validate the release workflow"
                    .to_string()
            },
        },
    ]
}

fn strict_repository_gates(checks: &[ValidationCheck]) -> Vec<ValidationCheck> {
    let security_detail = checks
        .iter()
        .find(|check| check.name == "security")
        .map(|check| check.detail.as_str())
        .unwrap_or("security check missing");
    let security_blocks = security_detail.contains("risk=high")
        || !security_detail.contains("secrets=0")
        || !security_detail.contains("risky_indexed=0");

    let required_baselines = checks
        .iter()
        .filter(|check| {
            matches!(
                check.name.as_str(),
                "go retrieval baseline" | "ts/js retrieval baseline"
            )
        })
        .collect::<Vec<_>>();
    let failing_baselines = required_baselines
        .iter()
        .filter(|check| check.level != ValidationLevel::Pass)
        .map(|check| check.name.as_str())
        .collect::<Vec<_>>();
    let has_language_smoke = checks.iter().any(|check| {
        matches!(
            check.name.as_str(),
            "go release smoke guidance" | "ts/js release smoke guidance"
        )
    });

    vec![
        ValidationCheck {
            level: if security_blocks {
                ValidationLevel::Fail
            } else {
                ValidationLevel::Pass
            },
            name: "strict security".to_string(),
            detail: if security_blocks {
                format!(
                    "release-blocking indexed security risk; fix before external beta: {security_detail}"
                )
            } else {
                format!("no release-blocking indexed security risk: {security_detail}")
            },
        },
        ValidationCheck {
            level: if failing_baselines.is_empty() {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Fail
            },
            name: "strict baselines".to_string(),
            detail: if required_baselines.is_empty() {
                "no primary TS/JS or Go baseline required for this repo".to_string()
            } else if failing_baselines.is_empty() {
                format!(
                    "primary baselines pass: {}",
                    required_baselines
                        .iter()
                        .map(|check| check.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                format!("missing or incomplete {}", failing_baselines.join(", "))
            },
        },
        ValidationCheck {
            level: if has_language_smoke {
                ValidationLevel::Pass
            } else {
                ValidationLevel::Warn
            },
            name: "strict language smoke".to_string(),
            detail: if has_language_smoke {
                "repo has TS/JS or Go release smoke guidance".to_string()
            } else {
                "repo is outside the initial TS/JS+Go release focus".to_string()
            },
        },
    ]
}

fn validate_release_installation(home: &ContextHome) -> Vec<ValidationCheck> {
    let mut checks = Vec::new();
    checks.push(ValidationCheck {
        level: ValidationLevel::Pass,
        name: "binary version".to_string(),
        detail: build_metadata_inline(),
    });
    for doctor_check in run_doctor(home).unwrap_or_default() {
        if matches!(
            doctor_check.name.as_str(),
            "home" | "config" | "registry" | "git" | "qdrant" | "embedding" | "coder layer"
        ) {
            let level = match doctor_check.level.as_str() {
                "ok" => ValidationLevel::Pass,
                "warn" => ValidationLevel::Warn,
                _ => ValidationLevel::Fail,
            };
            checks.push(ValidationCheck {
                level,
                name: format!("doctor {}", doctor_check.name),
                detail: doctor_check.detail,
            });
        }
    }
    if checks.is_empty() {
        checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "doctor".to_string(),
            detail: "doctor checks unavailable".to_string(),
        });
    }
    checks
}

fn validate_release_docs() -> Vec<ValidationCheck> {
    [
        "README.md",
        "LICENSE",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "07-claude-validation-prompts.md",
        "08-release-install-checklist.md",
        "09-v0.1-release-runbook.md",
        "10-v0.1-release-notes.md",
        "11-beta-handoff.md",
    ]
    .iter()
    .map(|path| ValidationCheck {
        level: if Path::new(path).exists() {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: format!("doc {path}"),
        detail: if Path::new(path).exists() {
            "present".to_string()
        } else {
            "missing from current working directory; include it in beta handoff bundle".to_string()
        },
    })
    .collect()
}

fn validate_release_mcp_tools() -> Vec<ValidationCheck> {
    let available = repo_context_mcp::available_tool_names();
    let required = [
        "repo_health_report",
        "hybrid_context_pack",
        "wiring_search",
        "dependency_map",
        "grep_ast",
        "tool_usage_examples",
        "validation_report",
    ];
    let missing = required
        .iter()
        .filter(|tool| {
            !available
                .iter()
                .any(|available_tool| available_tool == **tool)
        })
        .copied()
        .collect::<Vec<_>>();
    vec![ValidationCheck {
        level: if missing.is_empty() {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Fail
        },
        name: "mcp critical tools".to_string(),
        detail: if missing.is_empty() {
            format!("present {}", required.join(", "))
        } else {
            format!("missing {}", missing.join(", "))
        },
    }]
}

fn validate_release_model_layers(home: &ContextHome) -> Vec<ValidationCheck> {
    let mut checks = Vec::new();
    match load_vector_config(home) {
        Ok(config) => {
            let status = embedding_provider_status(&config, None);
            checks.push(ValidationCheck {
                level: if status.provider == "deterministic" {
                    ValidationLevel::Warn
                } else if status.configured && status.compatible_with_qdrant {
                    ValidationLevel::Pass
                } else {
                    ValidationLevel::Warn
                },
                name: "semantic embedding readiness".to_string(),
                detail: if status.provider == "deterministic" {
                    format!(
                        "provider={} model={} semantic_similarity=limited next=configure embedding.provider=openai_compatible or ollama in config.toml",
                        status.provider, status.model
                    )
                } else {
                    format!(
                        "provider={} model={} configured={} qdrant_compatible={} probe_ok={} error={}",
                        status.provider,
                        status.model,
                        status.configured,
                        status.compatible_with_qdrant,
                        status.probe_ok,
                        status.error.as_deref().unwrap_or("none")
                    )
                },
            });
        }
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Warn,
            name: "semantic embedding readiness".to_string(),
            detail: err.to_string(),
        }),
    }

    match load_local_model_config(home) {
        Ok(config) => {
            let status = local_model_status(&config, None);
            checks.push(ValidationCheck {
                level: if status.enabled && status.configured {
                    ValidationLevel::Pass
                } else {
                    ValidationLevel::Warn
                },
                name: "coder layer readiness".to_string(),
                detail: format!(
                    "enabled={} provider={} model={} configured={} fallback={} next={}",
                    status.enabled,
                    status.provider,
                    status.model,
                    status.configured,
                    status.fallback,
                    if status.enabled {
                        "optional_probe_with_doctor"
                    } else {
                        "enable local_model in config.toml for Gemma/VibeThinker-style summaries/rerank"
                    }
                ),
            });
        }
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Warn,
            name: "coder layer readiness".to_string(),
            detail: err.to_string(),
        }),
    }
    checks
}

fn validate_release_repository_extras(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
) -> Vec<ValidationCheck> {
    let mut checks = Vec::new();
    let languages = repo_language_counts(home, repo).unwrap_or_default();
    checks.push(language_capability_check(&languages));
    checks.extend(validate_release_language_smokes(repo, &languages));
    checks.extend(validate_release_baselines(home, repo, &languages));
    match security_report(repo) {
        Ok(report) => checks.push(ValidationCheck {
            level: match report.risk_level() {
                "clean" | "low" => ValidationLevel::Pass,
                "medium" => ValidationLevel::Warn,
                _ => ValidationLevel::Warn,
            },
            name: "security".to_string(),
            detail: release_security_detail_for_repo(home, repo, &report),
        }),
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Warn,
            name: "security".to_string(),
            detail: err.to_string(),
        }),
    }
    checks
}

fn release_security_detail_for_repo(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    report: &repo_context_core::security::SecurityReport,
) -> String {
    let mut detail = release_security_detail(report);
    if !report.risky_indexed_paths.is_empty() || !report.secret_paths.is_empty() {
        let risky_paths = if report.risky_indexed_paths.is_empty() {
            report.secret_paths.as_slice()
        } else {
            report.risky_indexed_paths.as_slice()
        };
        detail.push_str(" remediation=\"");
        detail.push_str(&format!(
            "{} repo init-gitignore {}; cd {}; git rm --cached -- {}; {} --home {} index {}; {} --home {} vector-index {} --limit 5000; {} --home {} validate beta --markdown --strict",
            current_binary_path(),
            shell_arg(&repo.canonical_path.display().to_string()),
            shell_arg(&repo.canonical_path.display().to_string()),
            risky_paths
                .iter()
                .take(12)
                .map(|path| shell_arg(path))
                .collect::<Vec<_>>()
                .join(" "),
            current_binary_path(),
            shell_arg(&home.root().display().to_string()),
            shell_arg(&repo.repo_id),
            current_binary_path(),
            shell_arg(&home.root().display().to_string()),
            shell_arg(&repo.repo_id),
            current_binary_path(),
            shell_arg(&home.root().display().to_string()),
        ));
        if risky_paths.len() > 12 {
            detail.push_str(&format!(
                " note=only_first_12_sensitive_paths_listed_of_{}",
                risky_paths.len()
            ));
        }
        detail.push('"');
    }
    detail
}

fn release_security_detail(report: &repo_context_core::security::SecurityReport) -> String {
    let mut parts = vec![format!(
        "risk={} env={} secrets={} risky_indexed={} missing_ignores={}",
        report.risk_level(),
        report.env_paths.len(),
        report.secret_paths.len(),
        report.risky_indexed_paths.len(),
        report.gitignore_missing_patterns.len()
    )];
    push_sample(&mut parts, "env_sample", &report.env_paths, 3);
    push_sample(&mut parts, "secret_sample", &report.secret_paths, 3);
    push_sample(&mut parts, "risky_sample", &report.risky_indexed_paths, 3);
    push_sample(
        &mut parts,
        "missing_ignore_sample",
        &report.gitignore_missing_patterns,
        5,
    );
    parts.join(" ")
}

fn push_sample(parts: &mut Vec<String>, label: &str, values: &[String], limit: usize) {
    if values.is_empty() {
        return;
    }
    let sample = values
        .iter()
        .take(limit)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(",");
    let more = values.len().saturating_sub(limit);
    if more > 0 {
        parts.push(format!("{label}=[{sample},+{more} more]"));
    } else {
        parts.push(format!("{label}=[{sample}]"));
    }
}

fn language_capability_check(languages: &[(String, usize)]) -> ValidationCheck {
    let names = languages
        .iter()
        .map(|(language, _)| language.as_str())
        .collect::<Vec<_>>();
    let mut notes = Vec::new();
    if names
        .iter()
        .any(|language| matches!(*language, "typescript" | "javascript"))
    {
        notes.push("ts/js graph=strong");
    }
    if names.iter().any(|language| *language == "go") {
        notes.push("go graph=package-aware-imports+same-file-refs+inferred-method-refs fallback=wiring_search/grep_ast/search_code");
    }
    if names.iter().any(|language| *language == "rust") {
        notes.push("rust graph=ast/symbol baseline");
    }
    ValidationCheck {
        level: if notes.is_empty() {
            ValidationLevel::Warn
        } else {
            ValidationLevel::Pass
        },
        name: "language capabilities".to_string(),
        detail: if notes.is_empty() {
            "no TS/JS or Go capability note applies".to_string()
        } else {
            notes.join("; ")
        },
    }
}

fn validate_release_language_smokes(
    repo: &repo_context_core::registry::RepositoryRecord,
    languages: &[(String, usize)],
) -> Vec<ValidationCheck> {
    let mut checks = Vec::new();
    let has_tsjs = languages
        .iter()
        .any(|(language, _)| matches!(language.as_str(), "typescript" | "javascript"));
    let has_go = languages.iter().any(|(language, _)| language == "go");
    let has_rust = languages.iter().any(|(language, _)| language == "rust");

    if has_go {
        checks.push(go_ast_smoke_check(repo));
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "go release smoke guidance".to_string(),
            detail: "validate go --symbol <repo-specific-symbol>; for wiring use go_analyze and wiring_search, then grep_ast/search_code when graph refs are conservative".to_string(),
        });
    }

    if has_tsjs {
        checks.push(tsjs_ast_smoke_check(repo));
        checks.push(tsjs_framework_smoke_check(repo));
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "ts/js release smoke guidance".to_string(),
            detail: "validate tsjs --symbol <repo-specific-symbol>; use dependency_map/who_uses/reference_context for graph checks and hybrid_context_pack for packed context".to_string(),
        });
    }

    if has_rust && !has_go && !has_tsjs {
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "rust release smoke guidance".to_string(),
            detail: "Rust AST/symbol indexing is present; use validate <repo> plus grep_ast/search_code for beta feedback outside the TS/JS and Go focus".to_string(),
        });
    } else if !has_go && !has_tsjs {
        checks.push(ValidationCheck {
            level: ValidationLevel::Warn,
            name: "language release smoke".to_string(),
            detail: "no Go or TS/JS repo-level smoke applies; use validate <repo> plus language_coverage before beta feedback".to_string(),
        });
    }

    checks
}

#[derive(Debug, Clone)]
struct BaselineSummary {
    name: String,
    suite: String,
    suite_status: Option<String>,
    token_budget: Option<u64>,
    passed: Option<u64>,
    total: Option<u64>,
}

fn validate_release_baselines(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    languages: &[(String, usize)],
) -> Vec<ValidationCheck> {
    let baselines = match release_baselines(home, &repo.repo_id) {
        Ok(baselines) => baselines,
        Err(err) => {
            return vec![ValidationCheck {
                level: ValidationLevel::Warn,
                name: "retrieval baselines".to_string(),
                detail: err.to_string(),
            }];
        }
    };
    release_baseline_checks_for_languages(&baselines, languages)
}

fn release_baseline_checks_for_languages(
    baselines: &[BaselineSummary],
    languages: &[(String, usize)],
) -> Vec<ValidationCheck> {
    let has_tsjs = languages
        .iter()
        .any(|(language, _)| matches!(language.as_str(), "typescript" | "javascript"));
    let has_go = languages.iter().any(|(language, _)| language == "go");
    let all_code = languages
        .iter()
        .filter(|(language, _)| {
            matches!(
                language.as_str(),
                "typescript" | "javascript" | "go" | "rust" | "python" | "c" | "cpp" | "java"
            )
        })
        .map(|(_, count)| *count)
        .sum::<usize>();
    let total_code = languages
        .iter()
        .filter(|(language, _)| matches!(language.as_str(), "typescript" | "javascript" | "go"))
        .map(|(_, count)| *count)
        .sum::<usize>();
    let go_count = languages
        .iter()
        .filter(|(language, _)| language == "go")
        .map(|(_, count)| *count)
        .sum::<usize>();
    let tsjs_count = languages
        .iter()
        .filter(|(language, _)| matches!(language.as_str(), "typescript" | "javascript"))
        .map(|(_, count)| *count)
        .sum::<usize>();
    let go_significant =
        go_count >= 5 && go_count.saturating_mul(100) >= all_code.saturating_mul(10);
    let tsjs_significant =
        tsjs_count >= 5 && tsjs_count.saturating_mul(100) >= all_code.saturating_mul(10);
    let go_primary = go_count.saturating_mul(100) >= total_code.saturating_mul(60);
    let tsjs_primary = tsjs_count.saturating_mul(100) >= total_code.saturating_mul(60);
    let balanced = total_code > 0 && !go_primary && !tsjs_primary;
    let mut checks = Vec::new();

    if go_significant && (go_primary || balanced || !tsjs_significant) {
        checks.push(release_baseline_check(
            "go retrieval baseline",
            baselines,
            &["go"],
            "run retrieval_baseline_save suite=go name=go-beta-golden token_budget=8000",
        ));
    }
    if tsjs_significant && (tsjs_primary || balanced || !go_significant) {
        checks.push(release_baseline_check(
            "ts/js retrieval baseline",
            baselines,
            &["ts_js", "default"],
            "run retrieval_baseline_save suite=ts_js or suite=default after a clean TS/JS benchmark",
        ));
    }
    if go_significant && tsjs_significant && !balanced {
        let secondary = if go_primary { "ts/js" } else { "go" };
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: format!("{secondary} secondary baseline"),
            detail: "optional because another language is >=60% of indexed Go+TS/JS code"
                .to_string(),
        });
    }
    if has_go && !go_significant {
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "go secondary baseline".to_string(),
            detail: format!(
                "optional because Go is a support language in this repo: go_files={} code_files={}",
                go_count, all_code
            ),
        });
    }
    if has_tsjs && !tsjs_significant {
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "ts/js secondary baseline".to_string(),
            detail: format!(
                "optional because TS/JS is a support language in this repo: tsjs_files={} code_files={}",
                tsjs_count, all_code
            ),
        });
    }
    if !go_significant && !tsjs_significant && !baselines.is_empty() {
        checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "retrieval baselines".to_string(),
            detail: format!(
                "count={} {}",
                baselines.len(),
                format_baseline_summaries(baselines)
            ),
        });
    }
    checks
}

fn release_baseline_check(
    name: &str,
    baselines: &[BaselineSummary],
    accepted_suites: &[&str],
    missing_hint: &str,
) -> ValidationCheck {
    let matching = baselines
        .iter()
        .filter(|baseline| accepted_suites.contains(&baseline.suite.as_str()))
        .collect::<Vec<_>>();
    if matching.is_empty() {
        return ValidationCheck {
            level: ValidationLevel::Warn,
            name: name.to_string(),
            detail: format!("missing; {missing_hint}"),
        };
    }
    let complete = matching.iter().any(|baseline| {
        baseline.passed.is_some()
            && baseline.total.is_some()
            && baseline.passed == baseline.total
            && baseline.token_budget.is_some()
    });
    ValidationCheck {
        level: if complete {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: name.to_string(),
        detail: format_baseline_summaries(
            &matching
                .into_iter()
                .cloned()
                .collect::<Vec<BaselineSummary>>(),
        ),
    }
}

fn format_baseline_summaries(baselines: &[BaselineSummary]) -> String {
    baselines
        .iter()
        .map(|baseline| {
            format!(
                "{} suite={} status={} passed={}/{} token_budget={}",
                baseline.name,
                baseline.suite,
                baseline.suite_status.as_deref().unwrap_or("unknown"),
                baseline
                    .passed
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                baseline
                    .total
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                baseline
                    .token_budget
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_string())
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn release_baselines(home: &ContextHome, repo_id: &str) -> Result<Vec<BaselineSummary>> {
    let dir = home.repo_dir(repo_id).join("benchmarks");
    let mut baselines = Vec::new();
    if !dir.exists() {
        return Ok(baselines);
    }
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let value: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| path.file_stem().and_then(|name| name.to_str()))
            .unwrap_or("baseline")
            .to_string();
        let suite = value
            .get("suite")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        baselines.push(BaselineSummary {
            name,
            suite,
            suite_status: value
                .pointer("/suite_profile/status")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            token_budget: value
                .get("token_budget")
                .and_then(Value::as_u64)
                .or_else(|| {
                    value
                        .get("results")
                        .and_then(Value::as_array)
                        .and_then(|results| results.first())
                        .and_then(|row| row.get("token_budget"))
                        .and_then(Value::as_u64)
                }),
            passed: value.get("passed").and_then(Value::as_u64),
            total: value.get("total").and_then(Value::as_u64),
        });
    }
    baselines.sort_by(|left, right| {
        left.suite
            .cmp(&right.suite)
            .then_with(|| left.name.cmp(&right.name))
    });
    Ok(baselines)
}

fn validate_repository(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
    explicit_query: Option<&str>,
) -> Result<Vec<ValidationCheck>> {
    let mut checks = Vec::new();
    match index_status(home, repo) {
        Ok(status) => {
            checks.push(ValidationCheck {
                level: if status.files_indexed > 0 {
                    ValidationLevel::Pass
                } else {
                    ValidationLevel::Fail
                },
                name: "index".to_string(),
                detail: format!(
                    "files={} chunks={} symbols={} edges={}",
                    status.files_indexed,
                    status.chunks_indexed,
                    status.symbols_indexed,
                    status.edges_indexed
                ),
            });
            let head_unknown = status.indexed_head.is_none() && status.current_head.is_none();
            checks.push(ValidationCheck {
                level: if status.stale {
                    ValidationLevel::Fail
                } else if head_unknown {
                    ValidationLevel::Warn
                } else {
                    ValidationLevel::Pass
                },
                name: "freshness".to_string(),
                detail: if head_unknown {
                    "git HEAD unavailable; freshness check skipped".to_string()
                } else {
                    format!(
                        "stale={} indexed_head={} current_head={}",
                        status.stale,
                        status.indexed_head.as_deref().unwrap_or("unknown"),
                        status.current_head.as_deref().unwrap_or("unknown")
                    )
                },
            });
            checks.push(ValidationCheck {
                level: if status.dirty {
                    ValidationLevel::Warn
                } else {
                    ValidationLevel::Pass
                },
                name: "worktree".to_string(),
                detail: if status.dirty {
                    format!(
                        "dirty_paths={} sample={}",
                        status.dirty_files,
                        status
                            .dirty_paths
                            .iter()
                            .take(5)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    "clean".to_string()
                },
            });
            checks.push(ValidationCheck {
                level: if status.chunks_indexed > 0 && status.symbols_indexed > 0 {
                    ValidationLevel::Pass
                } else {
                    ValidationLevel::Warn
                },
                name: "ast index".to_string(),
                detail: format!(
                    "chunks={} symbols={} edges={}",
                    status.chunks_indexed, status.symbols_indexed, status.edges_indexed
                ),
            });
        }
        Err(err) => {
            checks.push(ValidationCheck {
                level: ValidationLevel::Fail,
                name: "index".to_string(),
                detail: err.to_string(),
            });
        }
    }

    let languages = repo_language_counts(home, repo).unwrap_or_default();
    checks.push(ValidationCheck {
        level: if languages.is_empty() {
            ValidationLevel::Warn
        } else {
            ValidationLevel::Pass
        },
        name: "languages".to_string(),
        detail: if languages.is_empty() {
            "none detected from index".to_string()
        } else {
            languages
                .iter()
                .take(6)
                .map(|(language, count)| format!("{language}:{count}"))
                .collect::<Vec<_>>()
                .join(", ")
        },
    });

    let vector_config = load_vector_config(home)?;
    let qdrant = qdrant_status(&vector_config.qdrant);
    checks.push(ValidationCheck {
        level: if qdrant.reachable {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "qdrant".to_string(),
        detail: if qdrant.reachable {
            format!("{} reachable", qdrant.url)
        } else {
            format!(
                "{} unreachable: {}",
                qdrant.url,
                qdrant.error.unwrap_or_else(|| "unknown error".to_string())
            )
        },
    });
    let embedding = embedding_provider_status(&vector_config, None);
    checks.push(ValidationCheck {
        level: if embedding.provider == "deterministic" {
            ValidationLevel::Warn
        } else if embedding.compatible_with_qdrant {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Fail
        },
        name: "embedding".to_string(),
        detail: if embedding.provider == "deterministic" {
            format!(
                "deterministic hashing dim={} semantic_similarity=limited",
                embedding.dimension
            )
        } else {
            format!(
                "{} model={} compatible={}",
                embedding.provider, embedding.model, embedding.compatible_with_qdrant
            )
        },
    });

    let local_model = local_model_status(&load_local_model_config(home)?, None);
    checks.push(ValidationCheck {
        level: if local_model.enabled {
            ValidationLevel::Pass
        } else {
            ValidationLevel::Warn
        },
        name: "coder layer".to_string(),
        detail: if local_model.enabled {
            format!(
                "{} model={} enabled",
                local_model.provider, local_model.model
            )
        } else {
            format!(
                "{} model={} disabled",
                local_model.provider, local_model.model
            )
        },
    });

    let smoke_query = explicit_query
        .map(ToString::to_string)
        .unwrap_or_else(|| default_smoke_query(&languages, repo));
    match search_repository(home, repo, &smoke_query, 3) {
        Ok(results) if !results.is_empty() => checks.push(ValidationCheck {
            level: ValidationLevel::Pass,
            name: "search smoke".to_string(),
            detail: format!(
                "query={smoke_query:?} results={} top={}",
                results.len(),
                results
                    .first()
                    .map(|result| result.path.as_str())
                    .unwrap_or("none")
            ),
        }),
        Ok(_) => checks.push(ValidationCheck {
            level: ValidationLevel::Warn,
            name: "search smoke".to_string(),
            detail: format!("query={smoke_query:?} returned 0 results"),
        }),
        Err(err) => checks.push(ValidationCheck {
            level: ValidationLevel::Fail,
            name: "search smoke".to_string(),
            detail: err.to_string(),
        }),
    }

    Ok(checks)
}

fn repo_language_counts(
    home: &ContextHome,
    repo: &repo_context_core::registry::RepositoryRecord,
) -> Result<Vec<(String, usize)>> {
    let map = repo_context_core::repo_map::repo_map(
        home,
        repo,
        &repo_context_core::repo_map::RepoMapOptions {
            symbol_limit: 0,
            roles: Vec::new(),
            focus: Vec::new(),
        },
    )?;
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for file in map.files {
        let language = file.language.unwrap_or_else(|| "unknown".to_string());
        *counts.entry(language).or_insert(0) += 1;
    }
    let mut counts = counts.into_iter().collect::<Vec<_>>();
    counts.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Ok(counts)
}

fn default_smoke_query(
    languages: &[(String, usize)],
    repo: &repo_context_core::registry::RepositoryRecord,
) -> String {
    let top_language = languages.first().map(|(language, _)| language.as_str());
    match top_language {
        Some("rust") => "fn".to_string(),
        Some("typescript" | "javascript" | "tsx" | "jsx") => "import".to_string(),
        Some("python") => "def".to_string(),
        Some("go") => "func".to_string(),
        Some("java" | "c" | "cpp") => "class".to_string(),
        _ => repo
            .canonical_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("repo")
            .to_string(),
    }
}

fn search(home: &ContextHome, args: &[String]) -> Result<()> {
    let mut query_parts = Vec::new();
    let mut repo_arg = None;
    let mut limit = 10usize;
    let mut index = 0;

    while index < args.len() {
        match args[index].as_str() {
            "--repo" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--repo requires REPO_PATH_OR_ID".to_string())
                })?;
                repo_arg = Some(value.clone());
                index += 2;
            }
            "--limit" => {
                let value = args.get(index + 1).ok_or_else(|| {
                    ContextError::InvalidArgument("--limit requires a number".to_string())
                })?;
                limit = value.parse().map_err(|_| {
                    ContextError::InvalidArgument("--limit requires a number".to_string())
                })?;
                index += 2;
            }
            value => {
                query_parts.push(value.to_string());
                index += 1;
            }
        }
    }

    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        return Err(ContextError::InvalidArgument(
            "search requires a query".to_string(),
        ));
    }

    let repos = if let Some(repo_arg) = repo_arg {
        vec![resolve_repository(home, &repo_arg)?]
    } else {
        list_repositories(home)?
    };

    if repos.is_empty() {
        return Err(ContextError::NotFound(
            "no repositories registered; run repo-context repo add PATH".to_string(),
        ));
    }

    let mut all_results = Vec::new();
    for repo in repos {
        match search_repository(home, &repo, &query, limit) {
            Ok(results) => all_results.extend(results),
            Err(err) => eprintln!("warning: search skipped {}: {err}", repo.repo_id),
        }
    }

    all_results.sort_by(|left, right| {
        left.score
            .partial_cmp(&right.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    all_results.truncate(limit);

    for (rank, result) in all_results.into_iter().enumerate() {
        println!(
            "{}\t{}:{}-{}\trank={}\tmatch={}",
            result.repo_id,
            result.path,
            result.line_start,
            result.line_end,
            rank + 1,
            cli_search_match_label(result.score)
        );
        if !result.snippet.trim().is_empty() {
            println!("  {}", result.snippet.replace('\n', " "));
        }
    }

    Ok(())
}

fn cli_search_match_label(score: f64) -> &'static str {
    if score < -10.0 {
        "excellent"
    } else if score < -2.0 {
        "strong"
    } else if score < -0.2 {
        "good"
    } else {
        "weak"
    }
}

fn serve(home: &ContextHome, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("stdio") => repo_context_mcp::serve_stdio(home.clone()),
        Some("http") => Err(ContextError::InvalidArgument(
            "http transport is planned but not implemented yet".to_string(),
        )),
        _ => Err(ContextError::InvalidArgument(
            "serve command must be 'stdio' or 'http'".to_string(),
        )),
    }
}

fn resolve_repository(
    home: &ContextHome,
    repo_arg: &str,
) -> Result<repo_context_core::registry::RepositoryRecord> {
    let repositories = list_repositories(home)?;
    if let Some(repository) = repositories.iter().find(|repo| repo.repo_id == repo_arg) {
        return Ok(repository.clone());
    }

    let path = PathBuf::from(repo_arg);
    let canonical_path = if path.exists() {
        Some(path.canonicalize()?)
    } else {
        None
    };

    if let Some(canonical_path) = canonical_path {
        if let Some(repository) = repositories
            .iter()
            .find(|repo| repo.canonical_path == canonical_path)
        {
            return Ok(repository.clone());
        }
        return add_repository(home, &canonical_path);
    }

    Err(ContextError::NotFound(format!(
        "repository not found: {repo_arg}"
    )))
}

fn snapshot(home: &ContextHome, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("init") => {
            let created = ensure_snapshot_store(home)?;
            println!("snapshot store {}", created_status(created));
            Ok(())
        }
        Some("create") => {
            let repo_arg = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument(
                    "usage: repo-context snapshot create <repo_id|path> [reason]".to_string(),
                )
            })?;
            let reason = args.get(2).map(String::as_str).unwrap_or("manual");
            let repo = resolve_repository(home, repo_arg)?;
            let snapshot = create_index_snapshot(home, &repo, reason)?;
            println!("snapshot {}", snapshot.snapshot_id);
            println!("repo {}", snapshot.repo_id);
            println!(
                "source {}",
                snapshot.source_commit_sha.as_deref().unwrap_or("unknown")
            );
            println!(
                "snapshot_commit {}",
                snapshot
                    .snapshot_git_commit_sha
                    .as_deref()
                    .unwrap_or("unknown")
            );
            Ok(())
        }
        Some("list") => {
            let repo_id = args.get(1).map(String::as_str);
            for snapshot in list_index_snapshots(home, repo_id)? {
                println!(
                    "{}\t{}\t{}\t{}",
                    snapshot.snapshot_id,
                    snapshot.repo_id,
                    snapshot.source_commit_sha.as_deref().unwrap_or("unknown"),
                    snapshot.reason
                );
            }
            Ok(())
        }
        Some("restore") => {
            let repo_id = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument(
                    "usage: repo-context snapshot restore <repo_id> <snapshot_id>".to_string(),
                )
            })?;
            let snapshot_id = args.get(2).ok_or_else(|| {
                ContextError::InvalidArgument(
                    "usage: repo-context snapshot restore <repo_id> <snapshot_id>".to_string(),
                )
            })?;
            let snapshot = restore_index_snapshot(home, repo_id, snapshot_id)?;
            println!("restored {}", snapshot.snapshot_id);
            println!("repo {}", snapshot.repo_id);
            Ok(())
        }
        _ => Err(ContextError::InvalidArgument(
            "snapshot command supports init, create, list, restore".to_string(),
        )),
    }
}

fn bundle(home: &ContextHome, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("beta") => {
            let out_dir = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument("usage: repo-context bundle beta OUT_DIR".to_string())
            })?;
            bundle_beta(home, &expand_user_path(out_dir))
        }
        Some("verify") => {
            let out_dir = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument(
                    "usage: repo-context bundle verify OUT_DIR".to_string(),
                )
            })?;
            bundle_verify(&expand_user_path(out_dir))
        }
        Some("self-test") | Some("self_test") => {
            let out_dir = args.get(1).ok_or_else(|| {
                ContextError::InvalidArgument(
                    "usage: repo-context bundle self-test OUT_DIR [--strict]".to_string(),
                )
            })?;
            let strict = args.iter().skip(2).any(|arg| arg == "--strict");
            bundle_self_test(home, &expand_user_path(out_dir), strict)
        }
        _ => Err(ContextError::InvalidArgument(
            "bundle command supports: beta OUT_DIR, verify OUT_DIR, self-test OUT_DIR".to_string(),
        )),
    }
}

fn bundle_beta(home: &ContextHome, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let binary_source = current_binary_pathbuf()?;
    let binary_target = out_dir.join(
        binary_source
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("repo-context"),
    );
    fs::copy(&binary_source, &binary_target)?;
    if let Ok(metadata) = fs::metadata(&binary_source) {
        let _ = fs::set_permissions(&binary_target, metadata.permissions());
    }

    let docs = beta_bundle_docs();
    let mut manifest = String::new();
    manifest.push_str("repo-context beta bundle\n");
    manifest.push_str(&format!("context_home_hint={}\n", home.root().display()));
    manifest.push_str(&format!("build={}\n", build_metadata_inline()));
    manifest.push_str(&format!("binary={}\n", binary_target.display()));
    manifest.push_str(&format!("binary_sha256={}\n", sha256_file(&binary_target)?));
    manifest.push_str(&format!(
        "binary_bytes={}\n",
        fs::metadata(&binary_target)?.len()
    ));
    manifest.push('\n');
    manifest.push_str("docs\n");

    let mut copied_docs = Vec::new();
    let mut missing_docs = Vec::new();
    for doc in docs {
        let source = Path::new(doc);
        if source.exists() {
            let target = out_dir.join(doc);
            fs::copy(source, &target)?;
            manifest.push_str(&format!(
                "{}\tsha256={}\tbytes={}\n",
                doc,
                sha256_file(&target)?,
                fs::metadata(&target)?.len()
            ));
            copied_docs.push(doc.to_string());
        } else {
            manifest.push_str(&format!("{doc}\tmissing\n"));
            missing_docs.push(doc.to_string());
        }
    }

    let baseline_summary = beta_bundle_baseline_summary(home);
    let baseline_path = out_dir.join("BASELINES.md");
    fs::write(&baseline_path, &baseline_summary)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "BASELINES.md",
        sha256_file(&baseline_path)?,
        fs::metadata(&baseline_path)?.len()
    ));

    let validation_snapshot = beta_bundle_validation_snapshot(home, &binary_target);
    let validation_path = out_dir.join("VALIDATION.md");
    fs::write(&validation_path, &validation_snapshot)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "VALIDATION.md",
        sha256_file(&validation_path)?,
        fs::metadata(&validation_path)?.len()
    ));

    let feedback = beta_bundle_feedback(&binary_target);
    let feedback_path = out_dir.join("FEEDBACK.md");
    fs::write(&feedback_path, feedback)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "FEEDBACK.md",
        sha256_file(&feedback_path)?,
        fs::metadata(&feedback_path)?.len()
    ));

    let language_smoke = beta_bundle_language_smoke(&binary_target);
    let language_smoke_path = out_dir.join("LANGUAGE-SMOKE.md");
    fs::write(&language_smoke_path, language_smoke)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "LANGUAGE-SMOKE.md",
        sha256_file(&language_smoke_path)?,
        fs::metadata(&language_smoke_path)?.len()
    ));

    let limitations = beta_bundle_limitations(&binary_target);
    let limitations_path = out_dir.join("LIMITATIONS.md");
    fs::write(&limitations_path, limitations)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "LIMITATIONS.md",
        sha256_file(&limitations_path)?,
        fs::metadata(&limitations_path)?.len()
    ));

    let prompt_pack = beta_bundle_prompt_pack(&binary_target);
    let prompt_pack_path = out_dir.join("MCP-PROMPTS.md");
    fs::write(&prompt_pack_path, prompt_pack)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "MCP-PROMPTS.md",
        sha256_file(&prompt_pack_path)?,
        fs::metadata(&prompt_pack_path)?.len()
    ));

    let readme = beta_bundle_readme(home, &binary_target, &copied_docs, &missing_docs);
    let readme_path = out_dir.join("README-beta.md");
    fs::write(&readme_path, readme)?;
    manifest.push_str(&format!(
        "{}\tsha256={}\tbytes={}\n",
        "README-beta.md",
        sha256_file(&readme_path)?,
        fs::metadata(&readme_path)?.len()
    ));
    fs::write(out_dir.join("BUNDLE-MANIFEST.txt"), manifest)?;

    println!("beta bundle {}", out_dir.display());
    println!("binary {}", binary_target.display());
    println!("docs_copied {}", copied_docs.len());
    if !missing_docs.is_empty() {
        println!("docs_missing {}", missing_docs.join(", "));
    }
    println!("baselines {}", baseline_path.display());
    println!("validation {}", validation_path.display());
    println!("feedback {}", feedback_path.display());
    println!("language_smoke {}", language_smoke_path.display());
    println!("limitations {}", limitations_path.display());
    println!("mcp_prompts {}", prompt_pack_path.display());
    println!("manifest {}", out_dir.join("BUNDLE-MANIFEST.txt").display());
    println!("readme {}", out_dir.join("README-beta.md").display());
    Ok(())
}

fn beta_bundle_docs() -> &'static [&'static str] {
    &[
        "README.md",
        "LICENSE",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "07-claude-validation-prompts.md",
        "08-release-install-checklist.md",
        "09-v0.1-release-runbook.md",
        "10-v0.1-release-notes.md",
        "11-beta-handoff.md",
    ]
}

fn beta_bundle_baseline_summary(home: &ContextHome) -> String {
    let mut out = String::new();
    out.push_str("# repo-context Benchmark Baselines\n\n");
    out.push_str("This generated file summarizes local saved retrieval baselines visible from the context home at bundle time.\n\n");
    out.push_str("Raw benchmark baseline JSON is not copied into the bundle. Recreate or compare baselines on the target machine using the MCP tools below.\n\n");
    let repositories = match baseline_summary_repositories(home) {
        Ok(repositories) => repositories,
        Err(err) => {
            out.push_str(&format!(
                "Baseline summary unavailable: `{}`.\n\n",
                markdown_escape(&err.to_string())
            ));
            out.push_str("Run `repo-context --home <home> validate beta --markdown` and `retrieval_baseline_list` from MCP on the target machine.\n");
            return out;
        }
    };
    if repositories.is_empty() {
        out.push_str("No repositories are registered in this context home.\n");
        return out;
    }

    for repo in repositories {
        out.push_str(&format!("## `{}`\n\n", repo.repo_id));
        if let Some(path) = repo.path {
            out.push_str(&format!("Path at bundle time: `{}`\n\n", path.display()));
        }
        let baselines = match release_baselines(home, &repo.repo_id) {
            Ok(baselines) => baselines,
            Err(err) => {
                out.push_str(&format!(
                    "Could not read saved baselines: `{}`.\n\n",
                    markdown_escape(&err.to_string())
                ));
                continue;
            }
        };
        if baselines.is_empty() {
            out.push_str("No saved baselines found.\n\n");
            out.push_str("Suggested MCP calls:\n\n");
            out.push_str("```json\n");
            out.push_str(&format!(
                "{{\"tool\":\"benchmark_suites\",\"repo_id\":\"{}\"}}\n",
                repo.repo_id
            ));
            out.push_str(&format!(
                "{{\"tool\":\"retrieval_baseline_save\",\"repo_id\":\"{}\",\"suite\":\"auto\",\"name\":\"initial-public-corpus\",\"token_budget\":8000}}\n",
                repo.repo_id
            ));
            out.push_str("```\n\n");
            continue;
        }

        out.push_str("| Name | Suite | Status | Passed | Token Budget |\n");
        out.push_str("| --- | --- | --- | --- | --- |\n");
        for baseline in &baselines {
            out.push_str(&format!(
                "| {} | {} | {} | {}/{} | {} |\n",
                markdown_escape(&baseline.name),
                markdown_escape(&baseline.suite),
                markdown_escape(baseline.suite_status.as_deref().unwrap_or("unknown")),
                baseline
                    .passed
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                baseline
                    .total
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                baseline
                    .token_budget
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_string())
            ));
        }
        out.push_str("\nCompare against a saved baseline:\n\n");
        out.push_str("```json\n");
        for baseline in &baselines {
            out.push_str(&format!(
                "{{\"tool\":\"retrieval_benchmark\",\"repo_id\":\"{}\",\"baseline_name\":\"{}\"}}\n",
                repo.repo_id, baseline.name
            ));
        }
        out.push_str("```\n\n");
    }

    out
}

fn beta_bundle_validation_snapshot(home: &ContextHome, binary_path: &Path) -> String {
    let repositories = match bundle_validation_repositories(home) {
        Ok(repositories) => repositories,
        Err(err) => {
            return format!(
                "# repo-context Beta Validation Snapshot\n\nValidation snapshot unavailable: `{}`.\n\nRun `repo-context --home <home> validate beta --markdown` on the target machine.\n",
                markdown_escape(&err.to_string())
            );
        }
    };

    let mut release_checks = Vec::<ValidationCheck>::new();
    release_checks.extend(validate_release_installation(home));
    release_checks.push(ValidationCheck {
        level: if repositories.is_empty() {
            ValidationLevel::Fail
        } else {
            ValidationLevel::Pass
        },
        name: "registered repos".to_string(),
        detail: repositories.len().to_string(),
    });
    release_checks.extend(validate_release_docs());
    release_checks.extend(validate_release_mcp_tools());

    let mut overall_fail = release_checks
        .iter()
        .any(|check| check.level == ValidationLevel::Fail);
    let mut overall_warn = release_checks
        .iter()
        .any(|check| check.level == ValidationLevel::Warn);
    let mut repo_reports = Vec::new();

    for repo in &repositories {
        let mut checks = match validate_repository(home, repo, None) {
            Ok(checks) => checks,
            Err(err) => vec![ValidationCheck {
                level: ValidationLevel::Fail,
                name: "repository validation".to_string(),
                detail: err.to_string(),
            }],
        };
        checks.extend(validate_release_repository_extras(home, repo));
        let repo_fail = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Fail);
        let repo_warn = checks
            .iter()
            .any(|check| check.level == ValidationLevel::Warn);
        overall_fail |= repo_fail;
        overall_warn |= repo_warn;
        repo_reports.push(ValidationRepoReport {
            repo_id: repo.repo_id.clone(),
            path: repo.canonical_path.display().to_string(),
            checks,
            verdict: validation_verdict(repo_fail, repo_warn),
            smoke_symbols: smoke_symbol_suggestions(home, repo),
        });
    }

    let mut out = String::new();
    out.push_str("<!-- Generated at bundle time from the source machine. Next Commands use this bundle's binary path. Re-run `repo-context --home <home> validate beta --markdown` on the target machine after setup. -->\n\n");
    out.push_str(&render_validation_markdown(
        "repo-context beta validation snapshot",
        Some(&release_checks),
        &repo_reports,
        validation_verdict(overall_fail, overall_warn),
        !overall_fail,
        Some(&format!(
            "{} --home {}",
            binary_path.display(),
            home.root().display()
        )),
    ));
    out
}

fn bundle_validation_repositories(home: &ContextHome) -> Result<Vec<RepositoryRecord>> {
    match list_repositories(home) {
        Ok(repositories) => Ok(repositories),
        Err(_) => legacy_registry_repositories(home),
    }
}

fn legacy_registry_repositories(home: &ContextHome) -> Result<Vec<RepositoryRecord>> {
    let path = home.legacy_registry_file();
    let contents = fs::read_to_string(&path).map_err(|err| {
        ContextError::NotFound(format!(
            "could not read registry database or legacy registry {}: {err}",
            path.display()
        ))
    })?;
    let mut repositories = Vec::new();
    for line in contents.lines() {
        let parts = line.split('\t').collect::<Vec<_>>();
        if parts.len() < 5 {
            continue;
        }
        repositories.push(RepositoryRecord {
            repo_id: parts[0].to_string(),
            canonical_path: PathBuf::from(parts[1]),
            git_remote: if parts[2].is_empty() {
                None
            } else {
                Some(parts[2].to_string())
            },
            head_commit: if parts[3].is_empty() {
                None
            } else {
                Some(parts[3].to_string())
            },
            created_at_epoch: parts[4].parse().unwrap_or_default(),
        });
    }
    repositories.sort_by(|left, right| left.canonical_path.cmp(&right.canonical_path));
    Ok(repositories)
}

struct BaselineSummaryRepo {
    repo_id: String,
    path: Option<PathBuf>,
}

fn baseline_summary_repositories(home: &ContextHome) -> Result<Vec<BaselineSummaryRepo>> {
    match list_repositories(home) {
        Ok(repositories) => Ok(repositories
            .into_iter()
            .map(|repo| BaselineSummaryRepo {
                repo_id: repo.repo_id,
                path: Some(repo.canonical_path),
            })
            .collect()),
        Err(_) => baseline_summary_repositories_from_live_dirs(home),
    }
}

fn baseline_summary_repositories_from_live_dirs(
    home: &ContextHome,
) -> Result<Vec<BaselineSummaryRepo>> {
    let repos_dir = home.repos_dir();
    let mut repos = Vec::new();
    if !repos_dir.exists() {
        return Ok(repos);
    }
    for entry in fs::read_dir(repos_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        if !entry.path().join("benchmarks").exists() {
            continue;
        }
        if let Some(repo_id) = entry.file_name().to_str() {
            repos.push(BaselineSummaryRepo {
                repo_id: repo_id.to_string(),
                path: None,
            });
        }
    }
    repos.sort_by(|left, right| left.repo_id.cmp(&right.repo_id));
    Ok(repos)
}

#[derive(Debug)]
struct BundleManifestEntry {
    path: String,
    sha256: Option<String>,
    bytes: Option<u64>,
    missing: bool,
}

fn bundle_verify(out_dir: &Path) -> Result<()> {
    let manifest_path = out_dir.join("BUNDLE-MANIFEST.txt");
    let manifest = fs::read_to_string(&manifest_path).map_err(|err| {
        ContextError::NotFound(format!(
            "bundle manifest not found at {}: {err}",
            manifest_path.display()
        ))
    })?;
    let (binary_path, binary_sha, binary_bytes, entries) =
        parse_bundle_manifest(out_dir, &manifest)?;
    let mut failures = Vec::<String>::new();
    let manifest_entries = entries.len();

    verify_manifest_file(
        "binary",
        &binary_path,
        Some(&binary_sha),
        Some(binary_bytes),
        &mut failures,
    );
    if !is_probably_executable(&binary_path) {
        failures.push(format!(
            "binary is not executable or not a file: {}",
            binary_path.display()
        ));
    }

    for entry in entries {
        let path = out_dir.join(&entry.path);
        if entry.missing {
            failures.push(format!("manifest marks {} as missing", entry.path));
            continue;
        }
        verify_manifest_file(
            &entry.path,
            &path,
            entry.sha256.as_deref(),
            entry.bytes,
            &mut failures,
        );
    }

    println!("bundle {}", out_dir.display());
    println!("manifest {}", manifest_path.display());
    if failures.is_empty() {
        println!("overall PASS");
        println!("binary {}", binary_path.display());
        println!("files_verified {}", manifest_entries);
        Ok(())
    } else {
        for failure in &failures {
            println!("FAIL {}", failure);
        }
        Err(ContextError::InvalidArgument(format!(
            "bundle verification failed with {} issue(s)",
            failures.len()
        )))
    }
}

fn bundle_self_test(home: &ContextHome, out_dir: &Path, strict: bool) -> Result<()> {
    println!("bundle self-test {}", out_dir.display());
    println!("strict {}", strict);
    bundle_verify(out_dir)?;

    let manifest_path = out_dir.join("BUNDLE-MANIFEST.txt");
    let manifest = fs::read_to_string(&manifest_path).map_err(|err| {
        ContextError::NotFound(format!(
            "bundle manifest not found at {}: {err}",
            manifest_path.display()
        ))
    })?;
    let (binary_path, _, _, _) = parse_bundle_manifest(out_dir, &manifest)?;
    let home_arg = home.root().display().to_string();

    run_bundle_self_test_step("version", &binary_path, &["version"])?;
    run_bundle_self_test_step("doctor", &binary_path, &["--home", &home_arg, "doctor"])?;
    let validate_args = if strict {
        vec![
            "--home",
            &home_arg,
            "validate",
            "beta",
            "--markdown",
            "--strict",
        ]
    } else {
        vec!["--home", &home_arg, "validate", "beta", "--markdown"]
    };
    run_bundle_self_test_step("validate beta", &binary_path, &validate_args)?;
    println!("self_test overall PASS");
    Ok(())
}

fn run_bundle_self_test_step(label: &str, binary_path: &Path, args: &[&str]) -> Result<()> {
    let output = std::process::Command::new(binary_path)
        .args(args)
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let summary = bundle_self_test_summary(&stdout, &stderr);
    if output.status.success() {
        println!("PASS self_test {label} {summary}");
        Ok(())
    } else {
        println!("FAIL self_test {label} {summary}");
        if let Some(hint) = bundle_self_test_failure_hint(&stdout) {
            println!("hint {hint}");
        }
        if !stderr.trim().is_empty() {
            println!("stderr {}", stderr.trim());
        }
        Err(ContextError::InvalidArgument(format!(
            "bundle self-test step failed: {label}"
        )))
    }
}

fn bundle_self_test_summary<'a>(stdout: &'a str, stderr: &'a str) -> &'a str {
    stdout
        .lines()
        .find(|line| line.trim_start().starts_with("| FAIL |"))
        .or_else(|| {
            stdout
                .lines()
                .find(|line| line.trim_start().starts_with("- overall: `FAIL`"))
        })
        .or_else(|| stdout.lines().find(|line| !line.trim().is_empty()))
        .or_else(|| stderr.lines().find(|line| !line.trim().is_empty()))
        .unwrap_or("no output")
}

fn bundle_self_test_failure_hint(stdout: &str) -> Option<&'static str> {
    if stdout.contains("## Security Remediation Commands") {
        Some("strict validation includes Security Remediation Commands; rerun the validate command or open VALIDATION.md for the copy-paste fix")
    } else if stdout.contains("| FAIL |") {
        Some("strict validation has FAIL rows; rerun validate beta --markdown --strict for full details")
    } else {
        None
    }
}

fn parse_bundle_manifest(
    out_dir: &Path,
    manifest: &str,
) -> Result<(PathBuf, String, u64, Vec<BundleManifestEntry>)> {
    let mut binary = None::<PathBuf>;
    let mut binary_sha = None::<String>;
    let mut binary_bytes = None::<u64>;
    let mut in_docs = false;
    let mut entries = Vec::new();

    for line in manifest.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if line == "docs" {
            in_docs = true;
            continue;
        }
        if !in_docs {
            if let Some(value) = line.strip_prefix("binary=") {
                let path = PathBuf::from(value);
                binary = Some(if path.is_absolute() {
                    path
                } else {
                    out_dir.join(path)
                });
            } else if let Some(value) = line.strip_prefix("binary_sha256=") {
                binary_sha = Some(value.to_string());
            } else if let Some(value) = line.strip_prefix("binary_bytes=") {
                binary_bytes = Some(value.parse().map_err(|_| {
                    ContextError::InvalidArgument(format!(
                        "invalid binary_bytes in bundle manifest: {value}"
                    ))
                })?);
            }
            continue;
        }

        let mut parts = line.split('\t');
        let Some(path) = parts.next() else {
            continue;
        };
        let mut entry = BundleManifestEntry {
            path: path.to_string(),
            sha256: None,
            bytes: None,
            missing: false,
        };
        for part in parts {
            if part == "missing" {
                entry.missing = true;
            } else if let Some(value) = part.strip_prefix("sha256=") {
                entry.sha256 = Some(value.to_string());
            } else if let Some(value) = part.strip_prefix("bytes=") {
                entry.bytes = Some(value.parse().map_err(|_| {
                    ContextError::InvalidArgument(format!(
                        "invalid bytes for {} in bundle manifest: {value}",
                        entry.path
                    ))
                })?);
            }
        }
        entries.push(entry);
    }

    Ok((
        binary.ok_or_else(|| {
            ContextError::InvalidArgument("bundle manifest missing binary path".to_string())
        })?,
        binary_sha.ok_or_else(|| {
            ContextError::InvalidArgument("bundle manifest missing binary sha256".to_string())
        })?,
        binary_bytes.ok_or_else(|| {
            ContextError::InvalidArgument("bundle manifest missing binary bytes".to_string())
        })?,
        entries,
    ))
}

fn verify_manifest_file(
    label: &str,
    path: &Path,
    expected_sha: Option<&str>,
    expected_bytes: Option<u64>,
    failures: &mut Vec<String>,
) {
    let Ok(metadata) = fs::metadata(path) else {
        failures.push(format!("{label} missing at {}", path.display()));
        return;
    };
    if !metadata.is_file() {
        failures.push(format!("{label} is not a file: {}", path.display()));
        return;
    }
    if let Some(expected_bytes) = expected_bytes {
        if metadata.len() != expected_bytes {
            failures.push(format!(
                "{label} byte mismatch expected={} actual={} path={}",
                expected_bytes,
                metadata.len(),
                path.display()
            ));
        }
    }
    if let Some(expected_sha) = expected_sha {
        match sha256_file(path) {
            Ok(actual_sha) if actual_sha == expected_sha => {}
            Ok(actual_sha) => failures.push(format!(
                "{label} sha256 mismatch expected={} actual={} path={}",
                expected_sha,
                actual_sha,
                path.display()
            )),
            Err(err) => failures.push(format!(
                "{label} sha256 unavailable path={} error={}",
                path.display(),
                err
            )),
        }
    }
}

#[cfg(unix)]
fn is_probably_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_probably_executable(path: &Path) -> bool {
    fs::metadata(path)
        .map(|metadata| metadata.is_file())
        .unwrap_or(false)
}

fn beta_bundle_readme(
    home: &ContextHome,
    binary_path: &Path,
    copied_docs: &[String],
    missing_docs: &[String],
) -> String {
    let bundle_dir = binary_path.parent().unwrap_or_else(|| Path::new("."));
    let target_home = "<your-context-home>";
    let docs_list = if copied_docs.is_empty() {
        "- none copied\n".to_string()
    } else {
        copied_docs
            .iter()
            .map(|doc| format!("- {doc}\n"))
            .collect::<String>()
    };
    let missing = if missing_docs.is_empty() {
        "none".to_string()
    } else {
        missing_docs.join(", ")
    };
    format!(
        r#"# repo-context Beta Bundle

This folder contains a `repo-context` beta binary and release handoff documents.

## Binary

```bash
{binary} --help
{binary} version
```

## Suggested Context Home

Choose this during `setup`. The default is usually `~/.repo-context`.

```text
{target_home}
```

Source-machine context home used to generate `VALIDATION.md`:

```text
{source_home}
```

## Fast Start

```bash
{binary} setup
{binary} version
{binary} --home {target_home} doctor
{binary} --home {target_home} validate beta --markdown
```

## Verify This Bundle

Run this before sharing logs:

```bash
{binary} bundle verify {bundle_dir}
```

## Language Smoke

TypeScript/JavaScript:

```bash
{binary} --home {target_home} validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
```

Go:

```bash
{binary} --home {target_home} validate go <repo-id-or-path> --symbol <symbol> --markdown
```

## Paste Back To The Project Maintainer

Please paste:

```text
OS and shell:
repo language(s):
repo size:
binary path:
binary version:
context home:
Qdrant running?:
```

Then paste the output of:

```bash
{binary} bundle verify {bundle_dir}
{binary} --home {target_home} bundle self-test {bundle_dir}
{binary} --home {target_home} bundle self-test {bundle_dir} --strict
{binary} version
{binary} --home {target_home} doctor
{binary} --home {target_home} validate beta --markdown
{binary} --home {target_home} validate beta --markdown --strict
{binary} --home {target_home} validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
{binary} --home {target_home} validate go <repo-id-or-path> --symbol <symbol> --markdown
```

Use only the language smoke that applies to your repo.

## Benchmark Baselines

See `BASELINES.md` for saved benchmark baseline summaries and MCP calls to compare against them.

## Bundle-Time Validation

See `VALIDATION.md` for the beta readiness snapshot generated on the source machine. Re-run `validate beta --markdown` after setup on the target machine because Qdrant, embeddings, dirty state, and registered repos are local.

Run `validate beta --markdown --strict` before external handoff. Strict mode fails release-blocking gates such as high-risk indexed security findings, missing primary TS/JS or Go baselines, missing docs, unreachable Qdrant, or missing critical MCP tools. Strict security failures include remediation commands to add ignores, untrack sensitive files, reindex, vector-index, and rerun strict validation.

## Feedback Template

Fill `FEEDBACK.md` after testing. It asks for environment details, validation output, language smoke output, and a repo-context versus local-file comparison.

## Language Smoke Guide

Use `LANGUAGE-SMOKE.md` for the shortest TS/JS and Go validation path. It includes CLI commands, MCP workflows, pass criteria, and known caveats for Go cross-file references.

## Known Limitations

Read `LIMITATIONS.md` before interpreting WARNs. It explains deterministic embeddings, Go cross-file reference limits, dirty worktree caveats, security gates, and when to use fallback search.

## MCP Prompt Pack

Use `MCP-PROMPTS.md` for paste-ready Claude Code, Codex, and IDE-agent validation prompts for TS/JS, Go, and repo-context versus local-file comparison.

## Agent Comparison Prompt

After attaching MCP, ask Claude Code, Codex, or your IDE agent:

```text
Use repo-context MCP for this repository. First run repo_health_report. Then solve the same architecture or debugging task once using repo-context tools and once using direct local-file browsing. Compare call count, elapsed time if available, approximate tokens, critical misses, noisy files, and whether the repo-context warnings were actionable. Report whether repo-context made you more or less confident than local file scanning.
```

## MCP

Claude Code:

```bash
claude mcp add --transport stdio repo-context -- {binary} --home {target_home} serve stdio
```

Codex:

```toml
[mcp_servers.repo_context]
command = "{binary}"
args = ["--home", "{target_home}", "serve", "stdio"]
```

## Included Docs

{docs_list}
Missing docs: {missing}

See `BUNDLE-MANIFEST.txt` for SHA-256 checksums.
"#,
        binary = binary_path.display(),
        bundle_dir = bundle_dir.display(),
        target_home = target_home,
        source_home = home.root().display(),
        docs_list = docs_list,
        missing = missing
    )
}

fn beta_bundle_feedback(binary_path: &Path) -> String {
    let bundle_dir = binary_path.parent().unwrap_or_else(|| Path::new("."));
    format!(
        r#"# repo-context Beta Feedback

Please fill this after testing the bundle on your own repository.

## Environment

```text
OS and version:
Shell:
CPU/RAM:
Repo language(s):
Repo size (files/LOC if known):
Binary version:
Context home used:
Qdrant running?:
Embedding provider:
Coder layer/model:
Agent tested: Claude Code / Codex / Cursor / other:
```

## Commands Run

```bash
{binary} bundle verify {bundle_dir}
{binary} --home <your-context-home> bundle self-test {bundle_dir}
{binary} --home <your-context-home> bundle self-test {bundle_dir} --strict
{binary} version
{binary} --home <your-context-home> doctor
{binary} --home <your-context-home> setup
{binary} --home <your-context-home> validate beta --markdown
{binary} --home <your-context-home> validate beta --markdown --strict
```

Language smoke used:

```bash
{binary} --home <your-context-home> validate tsjs <repo-id-or-path> --symbol <symbol> --markdown
{binary} --home <your-context-home> validate go <repo-id-or-path> --symbol <symbol> --markdown
```

Use only the language smoke that applies.

## Results

```text
Bundle verify: PASS / WARN / FAIL
Doctor: PASS / WARN / FAIL
Validate beta: PASS / WARN / FAIL
Validate beta strict: PASS / WARN / FAIL
Language smoke: PASS / WARN / FAIL
MCP attach worked? yes/no
Qdrant reachable? yes/no
```

## Agent Comparison

Task tested:

```text

```

Repo-context MCP pass:

```text
Tools used:
Approx calls:
Approx elapsed:
Approx tokens if available:
Critical files found:
Critical misses:
Noisy files:
Warnings useful?:
Confidence 1-5:
```

Direct local-file pass:

```text
Files opened/searched:
Approx calls:
Approx elapsed:
Approx tokens if available:
Critical files found:
Critical misses:
Noisy files:
Confidence 1-5:
```

## What Felt Better

```text

```

## What Felt Worse

```text

```

## Release Blockers

```text
Any missing command:
Any misleading warning:
Any tool that returned too much/noisy context:
Any tool that missed a critical file:
Any install/setup confusion:
Any security concern:
```

## Attach

Please paste:

- `validate beta --markdown`
- language smoke output
- agent comparison summary
- relevant MCP output snippets if a tool missed or overpacked context
"#,
        binary = binary_path.display(),
        bundle_dir = bundle_dir.display()
    )
}

fn beta_bundle_language_smoke(binary_path: &Path) -> String {
    format!(
        r#"# repo-context Language Smoke Guide

This generated guide is the shortest release validation path for TypeScript/JavaScript and Go repositories.

## First Commands

```bash
{binary} bundle verify <bundle-dir>
{binary} --home <your-context-home> doctor
{binary} --home <your-context-home> validate beta --markdown
{binary} --home <your-context-home> validate beta --markdown --strict
```

## TypeScript / JavaScript

Expected strengths:

- tree-sitter backed symbols, imports, exports, and in-body references
- strong `dependency_map`, `who_uses`, and `reference_context` behavior
- `hybrid_context_pack` should pack route/model/schema/hook surfaces with explicit warnings and follow-ups

CLI smoke:

```bash
{binary} --home <your-context-home> validate tsjs <repo-id-or-path> --symbol <repo-specific-symbol> --markdown
```

MCP smoke:

```json
{{"tool":"repo_health_report","repo_id":"<repo-id>"}}
{{"tool":"dependency_map","repo_id":"<repo-id>","path":"<important-ts-or-js-file>","include_dependents":true}}
{{"tool":"who_uses","repo_id":"<repo-id>","query":"<repo-specific-symbol>","edge_kinds":["import","export","reference"],"cross_file_only":true}}
{{"tool":"reference_context","repo_id":"<repo-id>","query":"<repo-specific-symbol>","edge_kinds":["reference"],"cross_file_only":true,"token_budget":4000}}
{{"tool":"hybrid_context_pack","repo_id":"<repo-id>","query":"evaluate <domain> architecture","discovery_limit":12,"limit":8,"token_budget":8000}}
```

Pass criteria:

- health report names index freshness, language coverage, vector state, and dirty/security caveats
- dependency graph resolves imports/exports without self-edge noise
- reference tools surface useful cross-file reference spans for real TS/JS symbols
- hybrid pack includes critical files before optional related files and explains truncation/follow-ups

## Go

Expected strengths:

- Go symbols, receiver methods, structs, functions, package-aware imports, AST chunks, same-file references, and common inferred receiver-method references
- `wiring_search`, `grep_ast`, and `search_code` act as the release-safe fallback for wiring questions
- `who_uses` warns when `cross_file_only=true` hides same-file matches

Known caveat:

- Go package imports and common receiver-method wiring are indexed, but graph `who_uses` is conservative; use `go_analyze` for typed exact method queries. Do not treat an empty cross-file `who_uses` result as proof that Go code is unused.

CLI smoke:

```bash
{binary} --home <your-context-home> validate go <repo-id-or-path> --symbol <repo-specific-symbol> --markdown
```

MCP smoke:

```json
{{"tool":"repo_health_report","repo_id":"<repo-id>"}}
{{"tool":"symbol_search","repo_id":"<repo-id>","query":"<repo-specific-symbol>","limit":10}}
{{"tool":"who_uses","repo_id":"<repo-id>","query":"<repo-specific-symbol>","edge_kinds":["reference"],"cross_file_only":true}}
{{"tool":"who_uses","repo_id":"<repo-id>","query":"<repo-specific-symbol>","edge_kinds":["reference"],"cross_file_only":false}}
{{"tool":"wiring_search","repo_id":"<repo-id>","query":"<repo-specific-symbol>","language":"go","token_budget":5000}}
{{"tool":"grep_ast","repo_id":"<repo-id>","language":"go","pattern":"$RECV.$METHOD($$$ARGS)","limit":20}}
{{"tool":"search_code","repo_id":"<repo-id>","query":"<repo-specific-symbol>","limit":10,"mode":"compact"}}
```

Pass criteria:

- symbol search finds the expected Go definition(s)
- same-file reference lookup is visible with `cross_file_only=false`
- default cross-file lookup returns warnings and recommended next calls instead of silent empties
- wiring fallback finds plausible route/server/service wiring without opening the whole repo
- validation report states the Go package-aware/import/type-checker caveat plainly

## Agent Comparison

Ask the agent to run the repo-context workflow first, then solve the same task with local-file browsing. Capture:

- call count
- elapsed time if available
- approximate tokens if available
- critical files found
- critical misses
- noisy files
- whether warnings were actionable
- confidence score from 1 to 5

Fill `FEEDBACK.md` with the result.
"#,
        binary = binary_path.display()
    )
}

fn beta_bundle_limitations(binary_path: &Path) -> String {
    format!(
        r#"# repo-context Beta Limitations

This file names known beta limitations so agents and developers do not mistake expected caveats for broken behavior.

## Embeddings

- Deterministic hashing embeddings are intentionally local and dependency-light.
- They are good enough for wiring, labels, ranking support, and smoke validation.
- Semantic similarity is limited until a real embedding provider is configured.
- `doctor`, `vector_status`, and `validate beta --markdown` should say this plainly.

Recommended validation:

```bash
{binary} --home <your-context-home> doctor
{binary} --home <your-context-home> validate beta --markdown
```

## Qdrant

- Qdrant is the preferred local vector database for beta.
- Strict release validation expects Qdrant to be reachable.
- If Qdrant is down, lexical SQLite search and AST tools can still work, but vector-backed confidence is reduced.

Recommended recovery:

```bash
{binary} --home <your-context-home> validate beta --markdown --strict
{binary} --home <your-context-home> vector-index <repo-id-or-path> --limit 5000
```

## Go References

- Go symbols, package-aware imports, structs, functions, receiver methods, chunks, same-file references, and common inferred receiver-method edges are supported.
- `go_analyze` uses Go export data for typed exact method queries; unresolved graph wiring should still use structural or lexical fallback.
- An empty cross-file `who_uses` result must not be treated as proof that Go code is unused.

Preferred Go workflow:

```json
{{"tool":"symbol_search","repo_id":"<repo-id>","query":"<symbol>","limit":10}}
{{"tool":"who_uses","repo_id":"<repo-id>","query":"<symbol>","edge_kinds":["reference"],"cross_file_only":false}}
{{"tool":"wiring_search","repo_id":"<repo-id>","query":"<symbol>","language":"go","token_budget":5000}}
{{"tool":"grep_ast","repo_id":"<repo-id>","language":"go","pattern":"$RECV.$METHOD($$$ARGS)","limit":20}}
{{"tool":"search_code","repo_id":"<repo-id>","query":"<symbol>","limit":10,"mode":"compact"}}
```

## TypeScript / JavaScript

- TS/JS graph support is stronger than Go in beta: imports, exports, and in-body references are indexed.
- Direct local-file browsing can still be useful when a task needs exact full-file context beyond the token budget.
- `hybrid_context_pack` should surface warnings and follow-up calls instead of silently dropping important files.

Preferred TS/JS workflow:

```json
{{"tool":"repo_health_report","repo_id":"<repo-id>"}}
{{"tool":"dependency_map","repo_id":"<repo-id>","path":"<important-file>","include_dependents":true}}
{{"tool":"reference_context","repo_id":"<repo-id>","query":"<symbol>","edge_kinds":["reference"],"cross_file_only":true,"token_budget":4000}}
{{"tool":"hybrid_context_pack","repo_id":"<repo-id>","query":"evaluate <domain> architecture","discovery_limit":12,"limit":8,"token_budget":8000}}
```

## Security

- Indexed `.env`, key, certificate, or secret-like files are release-blocking in strict mode.
- `git rm --cached` untracks files from Git; it does not delete local copies.
- Strict security failures include remediation commands in `Security Remediation Commands`.
- Review those commands before running them.

Recommended validation:

```bash
{binary} --home <your-context-home> validate beta --markdown --strict
```

## Dirty Worktrees

- Dirty worktrees are allowed in beta reports because real development is messy.
- Dirty indexed source files should be treated as freshness risk.
- Dirty config or registry files are often acceptable but should be named explicitly.
- Strict mode currently blocks high-risk indexed security issues, not ordinary dirty source work.

## Beta Interpretation

- `PASS` means the check is ready for routine agent use.
- `WARN` means usable with explicit caveats.
- `FAIL` blocks trusted beta handoff.
- Normal beta validation can be useful with WARNs.
- External beta handoff should use strict validation.

```bash
{binary} --home <your-context-home> validate beta --markdown
{binary} --home <your-context-home> validate beta --markdown --strict
```
"#,
        binary = binary_path.display()
    )
}

fn beta_bundle_prompt_pack(binary_path: &Path) -> String {
    format!(
        r#"# repo-context MCP Prompt Pack

Use these prompts after attaching the `repo-context` MCP server to Claude Code, Codex, Cursor, or another coding agent.

## Before You Start

Run this locally and paste the output into the agent when useful:

```bash
{binary} version
{binary} --home <your-context-home> verify <repo-id-or-path>
{binary} --home <your-context-home> validate beta --markdown
```

## General Repo Health Prompt

```text
Use repo-context MCP for this repository.

1. Run repo_health_report for <repo-id>.
2. Summarize index freshness, language coverage, Qdrant/vector state, dirty files, security warnings, and known limitations.
3. Tell me whether this repo is ready for agent use, usable with caveats, or blocked.
4. If blocked or caveated, give exact next calls or CLI commands.
```

## TypeScript / JavaScript Architecture Prompt

```text
Use repo-context MCP for this TS/JS repository.

Task: evaluate the architecture of <domain-or-feature>.

Required workflow:
1. Run repo_health_report.
2. Run hybrid_context_pack with discovery_limit=12, limit=8, token_budget=8000.
3. Use dependency_map on the most important route/service/model/schema/hook file.
4. Use reference_context or who_uses for one important symbol.
5. Report critical files found, critical misses, noisy files, truncations, follow-up calls, and whether repo-context was enough.

Do not silently browse the whole filesystem first. Use local-file browsing only after reporting what repo-context gave you.
```

## Go Wiring Prompt

```text
Use repo-context MCP for this Go repository.

Task: trace how <symbol-or-concept> is wired through handlers, services, middleware, routes, or clients.

Required workflow:
1. Run repo_health_report.
2. Run symbol_search for <symbol>.
3. Run who_uses with cross_file_only=true and then cross_file_only=false.
4. If cross-file references are empty or warned, use wiring_search, grep_ast, and search_code.
5. Explain same-file references separately from cross-file wiring.
6. State the Go limitation: package-aware imports and common inferred receiver-method edges exist, but graph `who_uses` is conservative; use `go_analyze` for typed exact method queries.

Do not treat an empty Go cross-file who_uses result as proof that the symbol is unused.
```

## Bug Trace Prompt

```text
Use repo-context MCP for this bug trace.

Bug: <describe bug>.

Required workflow:
1. Run debug_trace_pack if available for the bug terms.
2. If debug_trace_pack is not enough, run hybrid_context_pack with focused terms.
3. Use reference_context/who_uses for state setters, mutation functions, handlers, or affected model/schema symbols.
4. Separate critical truncated follow-ups from optional follow-ups.
5. Report whether the packed context is sufficient to propose a fix.
```

## Repo-Context vs Local File Comparison Prompt

```text
Compare repo-context MCP against direct local-file browsing for the same task.

Task: <architecture review, bug trace, or feature modification>.

Run A: repo-context first.
- Record tools used.
- Record approximate call count.
- Record elapsed time if available.
- Record estimated tokens if available.
- List critical files found.
- List critical misses.
- List noisy files.
- Score confidence 1-5.

Run B: direct local-file browsing.
- Record files opened/searched.
- Record approximate call count.
- Record elapsed time if available.
- Record estimated tokens if available.
- List critical files found.
- List critical misses.
- List noisy files.
- Score confidence 1-5.

Verdict:
- Which approach was faster?
- Which used fewer tokens?
- Which found critical context earlier?
- Which produced fewer noisy files?
- What should repo-context improve next?
```

## Release Validation Prompt

```text
Validate repo-context beta release readiness using the attached MCP server and local CLI output.

Check:
1. repo_health_report is understandable and names caveats.
2. validate beta --markdown output has PASS/WARN/FAIL semantics.
3. validate beta --markdown --strict blocks true release blockers.
4. LANGUAGE-SMOKE.md and LIMITATIONS.md are clear enough for a new tester.
5. MCP-PROMPTS.md prompts are reusable without project-specific assumptions.

Report release-blocking ambiguity, misleading warnings, missing commands, or over-broad context.
```
"#,
        binary = binary_path.display()
    )
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bundle_manifest_reads_binary_and_readme_entry() {
        let out_dir = PathBuf::from("/tmp/repo-context-test-bundle");
        let manifest = "\
repo-context beta bundle
context_home_hint=/tmp/repo-context-home
build=name=repo-context version=0.1.0
binary=/tmp/repo-context-test-bundle/repo-context
binary_sha256=abc123
binary_bytes=42

docs
07-claude-validation-prompts.md\tsha256=def456\tbytes=10
README-beta.md\tsha256=789abc\tbytes=20
";

        let (binary, binary_sha, binary_bytes, entries) =
            parse_bundle_manifest(&out_dir, manifest).expect("manifest parses");

        assert_eq!(
            binary,
            PathBuf::from("/tmp/repo-context-test-bundle/repo-context")
        );
        assert_eq!(binary_sha, "abc123");
        assert_eq!(binary_bytes, 42);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].path, "README-beta.md");
        assert_eq!(entries[1].sha256.as_deref(), Some("789abc"));
        assert_eq!(entries[1].bytes, Some(20));
        assert!(!entries[1].missing);
    }

    #[test]
    fn build_metadata_names_version_target_and_binary() {
        let metadata = build_metadata_inline();

        assert!(metadata.contains("name=repo-context"));
        assert!(metadata.contains("version="));
        assert!(metadata.contains("target="));
        assert!(metadata.contains("binary="));
    }

    #[test]
    fn verify_readiness_label_prioritizes_actionable_states() {
        assert_eq!(verify_readiness_label(0, false, true, false), "needs_index");
        assert_eq!(
            verify_readiness_label(10, true, true, false),
            "needs_reindex"
        );
        assert_eq!(
            verify_readiness_label(10, false, false, false),
            "needs_qdrant"
        );
        assert_eq!(
            verify_readiness_label(10, false, true, true),
            "usable_with_dirty_worktree"
        );
        assert_eq!(verify_readiness_label(10, false, true, false), "ready");
    }

    #[test]
    fn verify_actions_separate_required_and_optional_refreshes() {
        let home = ContextHome::resolve(Some(PathBuf::from("/tmp/repo-context-home")));
        let repo = RepositoryRecord {
            repo_id: "demo-repo".to_string(),
            canonical_path: PathBuf::from("/tmp/demo-repo"),
            git_remote: None,
            head_commit: None,
            created_at_epoch: 0,
        };
        let mut status = test_index_status("demo-repo");

        let actions = verify_actions(&home, &repo, &status, true);
        assert_eq!(
            actions.required,
            vec!["no required action; repo context is ready"]
        );
        assert_eq!(actions.optional.len(), 1);
        assert!(actions.optional[0].contains("vector-index demo-repo --limit 5000"));

        status.dirty = true;
        status.dirty_files = 1;
        status.dirty_paths = vec!["src/main.go".to_string()];
        let actions = verify_actions(&home, &repo, &status, true);
        assert!(actions
            .required
            .iter()
            .any(|action| action.contains("validate demo-repo --markdown")));
        assert!(actions
            .optional
            .iter()
            .any(|action| action.contains("vector-index demo-repo --limit 5000")));

        status.files_indexed = 0;
        let actions = verify_actions(&home, &repo, &status, false);
        assert!(actions
            .required
            .iter()
            .any(|action| action.contains("index demo-repo")));
        assert!(actions
            .required
            .iter()
            .any(|action| action.contains("start Qdrant")));
    }

    #[test]
    fn release_markdown_includes_binary_version_check() {
        let release_checks = vec![ValidationCheck {
            level: ValidationLevel::Pass,
            name: "binary version".to_string(),
            detail: "name=repo-context version=0.1.0 profile=debug target=aarch64-macos"
                .to_string(),
        }];
        let markdown = render_validation_markdown(
            "repo-context beta validation report",
            Some(&release_checks),
            &[],
            "PASS",
            true,
            Some("repo-context --home /tmp/home"),
        );

        assert!(markdown.contains("| PASS | binary version | name=repo-context version=0.1.0"));
    }

    #[test]
    fn bundle_verify_detects_corrupted_readme() {
        let dir = unique_test_dir("bundle-verify-corrupt-readme");
        fs::create_dir_all(&dir).expect("create temp bundle dir");

        let binary = dir.join("repo-context");
        fs::write(&binary, b"fake binary").expect("write fake binary");
        make_executable(&binary);

        let readme = dir.join("README-beta.md");
        fs::write(&readme, b"original readme").expect("write readme");

        let binary_sha = sha256_file(&binary).expect("hash binary");
        let readme_sha = sha256_file(&readme).expect("hash readme");
        let manifest = format!(
            "\
repo-context beta bundle
context_home_hint=/tmp/repo-context-home
binary={}
binary_sha256={}
binary_bytes={}

docs
README-beta.md\tsha256={}\tbytes={}
",
            binary.display(),
            binary_sha,
            fs::metadata(&binary).expect("binary metadata").len(),
            readme_sha,
            fs::metadata(&readme).expect("readme metadata").len()
        );
        fs::write(dir.join("BUNDLE-MANIFEST.txt"), manifest).expect("write manifest");

        bundle_verify(&dir).expect("clean bundle verifies");

        fs::write(&readme, b"corrupted readme").expect("corrupt readme");
        let err = bundle_verify(&dir).expect_err("corrupt readme should fail");
        assert!(
            err.to_string().contains("bundle verification failed"),
            "unexpected error: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn release_baseline_checks_require_language_matching_baselines() {
        let go_languages = vec![("go".to_string(), 10)];
        let checks = release_baseline_checks_for_languages(
            &[BaselineSummary {
                name: "go-beta-golden".to_string(),
                suite: "go".to_string(),
                suite_status: Some("beta".to_string()),
                token_budget: Some(8000),
                passed: Some(6),
                total: Some(6),
            }],
            &go_languages,
        );
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].level, ValidationLevel::Pass);
        assert!(checks[0].detail.contains("go-beta-golden"));

        let ts_languages = vec![("typescript".to_string(), 10)];
        let checks = release_baseline_checks_for_languages(&[], &ts_languages);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].level, ValidationLevel::Warn);
        assert!(checks[0].detail.contains("missing"));

        let mixed_go_dominant = vec![
            ("go".to_string(), 208),
            ("typescript".to_string(), 39),
            ("javascript".to_string(), 5),
        ];
        let checks = release_baseline_checks_for_languages(
            &[BaselineSummary {
                name: "go-beta-golden".to_string(),
                suite: "go".to_string(),
                suite_status: Some("beta".to_string()),
                token_budget: Some(8000),
                passed: Some(6),
                total: Some(6),
            }],
            &mixed_go_dominant,
        );
        assert_eq!(checks.len(), 2);
        assert!(checks
            .iter()
            .any(|check| check.name == "go retrieval baseline"
                && check.level == ValidationLevel::Pass));
        assert!(checks
            .iter()
            .any(|check| check.name == "ts/js secondary baseline"
                && check.level == ValidationLevel::Pass));
    }

    #[test]
    fn release_markdown_includes_language_next_commands() {
        let reports = vec![
            ValidationRepoReport {
                repo_id: "go-repo".to_string(),
                path: "/tmp/go-repo".to_string(),
                checks: vec![
                    ValidationCheck {
                        level: ValidationLevel::Pass,
                        name: "go release smoke guidance".to_string(),
                        detail: "validate go --symbol <repo-specific-symbol>".to_string(),
                    },
                    ValidationCheck {
                        level: ValidationLevel::Pass,
                        name: "ts/js release smoke guidance".to_string(),
                        detail: "validate tsjs --symbol <repo-specific-symbol>".to_string(),
                    },
                    ValidationCheck {
                        level: ValidationLevel::Pass,
                        name: "ts/js secondary baseline".to_string(),
                        detail: "optional because another language is dominant".to_string(),
                    },
                ],
                verdict: "PASS",
                smoke_symbols: SmokeSymbolSuggestions {
                    go: Some("RateLimiter".to_string()),
                    tsjs: Some("Widget".to_string()),
                },
            },
            ValidationRepoReport {
                repo_id: "ts-repo".to_string(),
                path: "/tmp/ts-repo".to_string(),
                checks: vec![ValidationCheck {
                    level: ValidationLevel::Pass,
                    name: "ts/js release smoke guidance".to_string(),
                    detail: "validate tsjs --symbol <repo-specific-symbol>".to_string(),
                }],
                verdict: "PASS",
                smoke_symbols: SmokeSymbolSuggestions {
                    go: None,
                    tsjs: Some("Invoice".to_string()),
                },
            },
        ];

        let markdown = render_validation_markdown(
            "repo-context beta validation report",
            Some(&[]),
            &reports,
            "PASS",
            true,
            Some("/tmp/repo-context --home /tmp/repo-context-home"),
        );

        assert!(markdown.contains("## Next Commands"));
        assert!(markdown.contains(
            "/tmp/repo-context --home /tmp/repo-context-home validate go go-repo --symbol RateLimiter"
        ));
        assert!(!markdown.contains("validate tsjs go-repo --symbol Widget"));
        assert!(markdown.contains("wiring_search"));
        assert!(markdown.contains("validate tsjs ts-repo --symbol Invoice"));
        assert!(markdown.contains("hybrid_context_pack"));
    }

    #[test]
    fn release_markdown_lifts_security_remediation_into_fenced_section() {
        let reports = vec![ValidationRepoReport {
            repo_id: "go-repo".to_string(),
            path: "/tmp/go-repo".to_string(),
            checks: vec![
                ValidationCheck {
                    level: ValidationLevel::Warn,
                    name: "security".to_string(),
                    detail: "risk=high remediation=\"repo-context repo init-gitignore /tmp/go-repo; git rm --cached -- .env; repo-context validate beta --markdown --strict\"".to_string(),
                },
                ValidationCheck {
                    level: ValidationLevel::Fail,
                    name: "strict security".to_string(),
                    detail: "release-blocking indexed security risk remediation=\"repo-context repo init-gitignore /tmp/go-repo; git rm --cached -- .env; repo-context validate beta --markdown --strict\"".to_string(),
                },
            ],
            verdict: "FAIL",
            smoke_symbols: SmokeSymbolSuggestions::default(),
        }];

        let markdown = render_validation_markdown(
            "repo-context beta strict validation report",
            Some(&[]),
            &reports,
            "FAIL",
            false,
            Some("repo-context --home /tmp/home"),
        );

        assert!(markdown.contains("## Security Remediation Commands"));
        assert!(markdown.contains("Repository `go-repo`:"));
        assert!(markdown.contains("```bash\nrepo-context repo init-gitignore /tmp/go-repo; git rm --cached -- .env; repo-context validate beta --markdown --strict\n```"));
        assert_eq!(markdown.matches("git rm --cached -- .env").count(), 3);
        assert_eq!(
            markdown
                .matches("```bash\nrepo-context repo init-gitignore")
                .count(),
            1
        );
        assert_eq!(extract_remediation_command("no remediation here"), None);
    }

    #[test]
    fn smoke_symbol_picker_prefers_public_structural_symbols() {
        let symbols = vec![
            test_symbol("go", "function", "main", "cmd/server/main.go", 1),
            test_symbol(
                "go",
                "function",
                "helper",
                "internal/service/service_test.go",
                10,
            ),
            test_symbol(
                "go",
                "struct",
                "RateLimiter",
                "internal/mcpserver/oauth/ratelimit.go",
                14,
            ),
        ];

        assert_eq!(
            best_smoke_symbol(&symbols, &["go"]).as_deref(),
            Some("RateLimiter")
        );
    }

    #[test]
    fn release_security_detail_names_samples() {
        let report = repo_context_core::security::SecurityReport {
            files_seen: 10,
            secret_paths: Vec::new(),
            env_paths: vec![".env".to_string(), ".env.development".to_string()],
            generated_or_heavy_paths: Vec::new(),
            reference_or_vendor_paths: Vec::new(),
            gitignore_missing_patterns: vec![
                "target/".to_string(),
                "node_modules/".to_string(),
                ".env".to_string(),
                ".env.*".to_string(),
                "*.pem".to_string(),
                "secrets/".to_string(),
            ],
            risky_indexed_paths: vec![".env".to_string(), ".env.development".to_string()],
        };

        let detail = release_security_detail(&report);

        assert!(detail.contains("risk=high env=2 secrets=0 risky_indexed=2 missing_ignores=6"));
        assert!(detail.contains("env_sample=[.env,.env.development]"));
        assert!(detail.contains("risky_sample=[.env,.env.development]"));
        assert!(detail
            .contains("missing_ignore_sample=[target/,node_modules/,.env,.env.*,*.pem,+1 more]"));
    }

    #[test]
    fn release_security_detail_for_repo_includes_remediation_commands() {
        let home = ContextHome::resolve(Some(PathBuf::from("/tmp/repo-context-home")));
        let repo = RepositoryRecord {
            repo_id: "go-repo".to_string(),
            canonical_path: PathBuf::from("/tmp/go repo"),
            git_remote: None,
            head_commit: None,
            created_at_epoch: 0,
        };
        let report = repo_context_core::security::SecurityReport {
            files_seen: 2,
            secret_paths: Vec::new(),
            env_paths: vec![".env".to_string()],
            generated_or_heavy_paths: Vec::new(),
            reference_or_vendor_paths: Vec::new(),
            gitignore_missing_patterns: vec![".env".to_string(), ".env.*".to_string()],
            risky_indexed_paths: vec![".env".to_string(), ".env.development".to_string()],
        };

        let detail = release_security_detail_for_repo(&home, &repo, &report);

        assert!(detail.contains("risk=high"));
        assert!(detail.contains("repo init-gitignore"));
        assert!(detail.contains("git rm --cached -- .env .env.development"));
        assert!(detail.contains("index go-repo"));
        assert!(detail.contains("vector-index go-repo --limit 5000"));
        assert!(detail.contains("validate beta --markdown --strict"));
        assert!(!detail.contains("--strict\"\""));
        assert!(detail.contains("'/tmp/go repo'"));
    }

    #[test]
    fn beta_bundle_limitations_names_beta_caveats() {
        let markdown = beta_bundle_limitations(Path::new("/tmp/repo-context"));

        assert!(markdown.contains("# repo-context Beta Limitations"));
        assert!(markdown.contains("Deterministic hashing embeddings"));
        assert!(markdown.contains("go_analyze"));
        assert!(markdown.contains("Security Remediation Commands"));
        assert!(markdown.contains("validate beta --markdown --strict"));
    }

    #[test]
    fn beta_bundle_prompt_pack_names_core_agent_workflows() {
        let markdown = beta_bundle_prompt_pack(Path::new("/tmp/repo-context"));

        assert!(markdown.contains("# repo-context MCP Prompt Pack"));
        assert!(markdown.contains("TypeScript / JavaScript Architecture Prompt"));
        assert!(markdown.contains("Go Wiring Prompt"));
        assert!(markdown.contains("Repo-Context vs Local File Comparison Prompt"));
        assert!(markdown.contains(
            "graph `who_uses` is conservative; use `go_analyze` for typed exact method queries"
        ));
        assert!(markdown.contains("hybrid_context_pack"));
    }

    #[test]
    fn beta_bundle_readme_mentions_self_test_and_version() {
        let home = ContextHome::resolve(Some(PathBuf::from("/tmp/repo-context-home")));
        let readme = beta_bundle_readme(
            &home,
            Path::new("/tmp/repo-context-beta/repo-context"),
            &[],
            &[],
        );

        assert!(readme.contains("repo-context version"));
        assert!(readme.contains("bundle self-test /tmp/repo-context-beta"));
        assert!(readme.contains("bundle self-test /tmp/repo-context-beta --strict"));
    }

    #[test]
    fn bundle_self_test_summary_prefers_fail_rows_and_security_hint() {
        let stdout = "\
# repo-context beta strict validation report

- overall: `FAIL`

| Status | Check | Detail |
| --- | --- | --- |
| FAIL | strict security | release-blocking indexed security risk |

## Security Remediation Commands
";

        assert_eq!(
            bundle_self_test_summary(stdout, ""),
            "| FAIL | strict security | release-blocking indexed security risk |"
        );
        assert_eq!(
            bundle_self_test_failure_hint(stdout),
            Some("strict validation includes Security Remediation Commands; rerun the validate command or open VALIDATION.md for the copy-paste fix")
        );
    }

    #[test]
    fn strict_repository_gates_block_security_and_missing_baselines() {
        let checks = vec![
            ValidationCheck {
                level: ValidationLevel::Warn,
                name: "security".to_string(),
                detail: "risk=high env=2 secrets=0 risky_indexed=2 missing_ignores=28".to_string(),
            },
            ValidationCheck {
                level: ValidationLevel::Warn,
                name: "go retrieval baseline".to_string(),
                detail: "missing; run retrieval_baseline_save suite=go".to_string(),
            },
            ValidationCheck {
                level: ValidationLevel::Pass,
                name: "go release smoke guidance".to_string(),
                detail: "validate go --symbol <repo-specific-symbol>".to_string(),
            },
        ];

        let strict = strict_repository_gates(&checks);

        assert!(strict
            .iter()
            .any(|check| check.name == "strict security" && check.level == ValidationLevel::Fail));
        assert!(strict
            .iter()
            .any(|check| check.name == "strict baselines" && check.level == ValidationLevel::Fail));
        assert!(strict.iter().any(|check| {
            check.name == "strict language smoke" && check.level == ValidationLevel::Pass
        }));
    }

    #[test]
    fn strict_release_gates_require_docs_qdrant_and_mcp_tools() {
        let checks = vec![
            ValidationCheck {
                level: ValidationLevel::Pass,
                name: "doctor qdrant".to_string(),
                detail: "reachable".to_string(),
            },
            ValidationCheck {
                level: ValidationLevel::Warn,
                name: "doc README.md".to_string(),
                detail: "missing".to_string(),
            },
            ValidationCheck {
                level: ValidationLevel::Pass,
                name: "mcp critical tools".to_string(),
                detail: "present".to_string(),
            },
        ];

        let strict = strict_release_gates(&checks);

        assert!(strict
            .iter()
            .any(|check| check.name == "strict docs" && check.level == ValidationLevel::Fail));
        assert!(strict
            .iter()
            .any(|check| check.name == "strict qdrant" && check.level == ValidationLevel::Pass));
        assert!(strict
            .iter()
            .any(|check| check.name == "strict mcp tools" && check.level == ValidationLevel::Pass));
    }

    fn unique_test_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        std::env::temp_dir().join(format!("{label}-{}-{nanos}", std::process::id()))
    }

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).expect("set executable bit");
    }

    #[cfg(not(unix))]
    fn make_executable(_path: &Path) {}

    fn test_symbol(
        language: &str,
        kind: &str,
        name: &str,
        path: &str,
        line_start: usize,
    ) -> SymbolEntry {
        SymbolEntry {
            path: path.to_string(),
            language: Some(language.to_string()),
            symbol_kind: kind.to_string(),
            name: name.to_string(),
            signature: None,
            line_start,
            line_end: line_start,
        }
    }

    fn test_index_status(repo_id: &str) -> repo_context_core::repo_map::IndexStatus {
        repo_context_core::repo_map::IndexStatus {
            repo_id: repo_id.to_string(),
            indexed_head: Some("indexed".to_string()),
            current_head: Some("indexed".to_string()),
            stale: false,
            dirty: false,
            dirty_files: 0,
            dirty_paths: Vec::new(),
            last_full_index_at: Some(1),
            files_indexed: 10,
            chunks_indexed: 20,
            symbols_indexed: 30,
            edges_indexed: 40,
        }
    }
}
