use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    let Some(command) = args.first().cloned() else {
        print_help();
        return Ok(());
    };
    args.remove(0);
    match command.as_str() {
        "eval" => run_eval(args),
        "eval-config" => run_eval_config(args),
        "-h" | "--help" => {
            print_help();
            Ok(())
        }
        other => Err(format!("unknown xtask command: {other}")),
    }
}

fn run_eval(args: Vec<String>) -> Result<(), String> {
    let options = EvalOptions::parse(args)?;
    let config = read_json(&options.config)?;
    let binary = options
        .binary
        .clone()
        .or_else(|| json_string(&config, "binary"))
        .unwrap_or_else(|| "target/release/repo-context".to_string());
    let home = options
        .home
        .clone()
        .or_else(|| json_string(&config, "home"))
        .unwrap_or_else(|| "~/.repo-context".to_string());
    let output_dir = options
        .output_dir
        .clone()
        .or_else(|| json_string(&config, "output_dir"))
        .unwrap_or_else(|| "benchmark-runs".to_string());
    let binary = absolutize(&binary)?;
    let home = expand_home(&home);
    let output_root = absolutize(&output_dir)?;
    let run_id = utc_run_id();
    let run_dir = output_root.join(&run_id);
    fs::create_dir_all(&run_dir).map_err(|err| format!("create {}: {err}", run_dir.display()))?;

    let repos = config
        .get("repos")
        .and_then(Value::as_array)
        .ok_or_else(|| "config must contain repos array".to_string())?;
    let mut repo_results = Vec::new();
    for repo in repos {
        repo_results.push(run_repo(&binary, &home, &run_dir, repo, &options)?);
    }

    let manifest = json!({
        "run_id": run_id,
        "binary": binary,
        "home": home,
        "claude_enabled": options.claude,
        "repos": repo_results
    });
    write_json(&run_dir.join("manifest.json"), &manifest)?;
    write_summary(&run_dir, &manifest)?;
    println!("wrote {}", run_dir.display());
    Ok(())
}

fn run_eval_config(args: Vec<String>) -> Result<(), String> {
    let options = EvalConfigOptions::parse(args)?;
    let binary = absolutize(&options.binary)?;
    let home = expand_home(&options.home);
    let output = absolutize(&options.output)?;
    println!("repo-context eval config generator");
    println!("binary {}", binary.display());
    println!("home {}", home.display());
    println!();

    let mut repos = list_repos(&binary, &home)?;
    if repos.is_empty() {
        println!("no registered repositories found");
    } else {
        println!("registered repositories");
        for (index, repo) in repos.iter().enumerate() {
            println!(
                "{}. {}  {}",
                index + 1,
                repo.repo_id,
                repo.path.as_deref().unwrap_or("")
            );
        }
    }

    let selection =
        prompt("Include which existing repos? numbers/comma, 'all', or blank for none: ")?;
    let mut selected = select_repos(&repos, &selection);

    loop {
        let path = prompt("Add a new repo path? blank to continue: ")?;
        if path.trim().is_empty() {
            break;
        }
        let path = expand_home(path.trim());
        let added = add_repo(&binary, &home, &path)?;
        println!("registered {}", added.repo_id);
        if let Some(path) = &added.path {
            println!("path {path}");
        }
        if !options.skip_index_new {
            println!("indexing {} for language detection", added.repo_id);
            let index_output = env::temp_dir().join(format!(
                "repo-context-eval-config-{}-index.txt",
                added.repo_id
            ));
            let index = run_cli_with_timeout(
                &binary,
                &home,
                &["index", &added.repo_id],
                &index_output,
                Some(Duration::from_secs(120)),
            )?;
            if index.get("returncode").and_then(Value::as_i64).unwrap_or(1) == 0 {
                println!("  index ok");
            } else if index
                .get("timed_out")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                println!(
                    "  index timed out after 120s; check .gitignore/vendor/generated paths before benchmarking"
                );
            } else {
                println!(
                    "  index warning: {}",
                    index.get("summary").and_then(Value::as_str).unwrap_or("")
                );
            }
        } else {
            println!("skipped indexing new repo; suite inference may fall back to default");
        }
        println!("preflight security check");
        let security = call_mcp(
            &binary,
            &home,
            "security_report",
            &json!({"repo_id": added.repo_id}),
        )?;
        print_security_flags(&security);
        selected.push(added.clone());
        repos.push(added);
    }

    if selected.is_empty() {
        return Err("no repositories selected".to_string());
    }

    let mut config_repos = Vec::new();
    for repo in selected {
        let language = language_payload_for_repo(&binary, &home, &repo)?;
        let security = call_mcp(
            &binary,
            &home,
            "security_report",
            &json!({"repo_id": repo.repo_id}),
        )
        .unwrap_or_else(|err| json!({"error": err}));
        let suite = infer_suite(&language);
        let query = default_query_for_suite(&suite);
        println!(
            "selected {} suite={} query=\"{}\"",
            repo.repo_id, suite, query
        );
        print_security_flags(&security);
        config_repos.push(json!({
            "repo_id": repo.repo_id,
            "suite": suite,
            "query": query
        }));
    }

    let config = json!({
        "home": home,
        "binary": binary,
        "output_dir": options.output_dir,
        "repos": config_repos
    });
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|err| format!("create {}: {err}", parent.display()))?;
    }
    write_json(&output, &config)?;
    println!("wrote {}", output.display());
    Ok(())
}

#[derive(Debug, Clone)]
struct EvalOptions {
    config: PathBuf,
    binary: Option<String>,
    home: Option<String>,
    output_dir: Option<String>,
    claude: bool,
    claude_command: String,
    skip_index: bool,
    skip_vector_index: bool,
    token_budget: usize,
    context_token_budget: usize,
}

#[derive(Debug, Clone)]
struct EvalConfigOptions {
    binary: String,
    home: String,
    output: String,
    output_dir: String,
    skip_index_new: bool,
}

impl EvalConfigOptions {
    fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut options = Self {
            binary: "target/release/repo-context".to_string(),
            home: "~/.repo-context".to_string(),
            output: "scripts/repo_eval_config.local.json".to_string(),
            output_dir: "benchmark-runs".to_string(),
            skip_index_new: false,
        };
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--binary" => options.binary = next_value(&mut iter, "--binary")?,
                "--home" => options.home = next_value(&mut iter, "--home")?,
                "--output" => options.output = next_value(&mut iter, "--output")?,
                "--output-dir" => options.output_dir = next_value(&mut iter, "--output-dir")?,
                "--skip-index-new" => options.skip_index_new = true,
                "-h" | "--help" => {
                    print_help();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(options)
    }
}

#[derive(Debug, Clone)]
struct RepoChoice {
    repo_id: String,
    path: Option<String>,
}

impl EvalOptions {
    fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut options = Self {
            config: PathBuf::from("scripts/repo_eval_config.example.json"),
            binary: None,
            home: None,
            output_dir: None,
            claude: false,
            claude_command: "claude".to_string(),
            skip_index: false,
            skip_vector_index: false,
            token_budget: 8000,
            context_token_budget: 8000,
        };
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--config" => options.config = PathBuf::from(next_value(&mut iter, "--config")?),
                "--binary" => options.binary = Some(next_value(&mut iter, "--binary")?),
                "--home" => options.home = Some(next_value(&mut iter, "--home")?),
                "--output-dir" => options.output_dir = Some(next_value(&mut iter, "--output-dir")?),
                "--claude" => options.claude = true,
                "--claude-command" => {
                    options.claude_command = next_value(&mut iter, "--claude-command")?
                }
                "--skip-index" => options.skip_index = true,
                "--skip-vector-index" => options.skip_vector_index = true,
                "--token-budget" => {
                    options.token_budget = parse_usize(&next_value(&mut iter, "--token-budget")?)?
                }
                "--context-token-budget" => {
                    options.context_token_budget =
                        parse_usize(&next_value(&mut iter, "--context-token-budget")?)?
                }
                "-h" | "--help" => {
                    print_help();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(options)
    }
}

fn run_repo(
    binary: &Path,
    home: &Path,
    run_dir: &Path,
    repo: &Value,
    options: &EvalOptions,
) -> Result<Value, String> {
    let repo_id = json_string(repo, "repo_id").ok_or_else(|| "repo missing repo_id".to_string())?;
    let suite = json_string(repo, "suite").unwrap_or_else(|| "auto".to_string());
    let query = json_string(repo, "query")
        .unwrap_or_else(|| "evaluate repository architecture and retrieval quality".to_string());
    let repo_dir = run_dir.join(safe_name(&repo_id));
    fs::create_dir_all(&repo_dir).map_err(|err| format!("create {}: {err}", repo_dir.display()))?;

    let mut commands = serde_json::Map::new();
    if !options.skip_index {
        commands.insert(
            "index".to_string(),
            run_cli(
                binary,
                home,
                &["index", &repo_id],
                &repo_dir.join("index.txt"),
            )?,
        );
    }
    if !options.skip_vector_index {
        commands.insert(
            "vector_index".to_string(),
            run_cli(
                binary,
                home,
                &["vector-index", &repo_id],
                &repo_dir.join("vector-index.txt"),
            )?,
        );
    }

    let calls = vec![
        ("repo_health_report", json!({"repo_id": repo_id})),
        ("language_coverage", json!({"repo_id": repo_id})),
        ("benchmark_suites", json!({"repo_id": repo_id})),
        (
            "retrieval_benchmark",
            json!({"repo_id": repo_id, "suite": suite, "token_budget": options.token_budget}),
        ),
        (
            "hybrid_context_pack",
            json!({"repo_id": repo_id, "query": query, "profile": "deep", "token_budget": options.context_token_budget}),
        ),
        (
            "validation_report",
            json!({"repo_id": repo_id, "query": query, "token_budget": options.context_token_budget}),
        ),
    ];
    let mut mcp = serde_json::Map::new();
    for (tool, arguments) in calls {
        let payload = call_mcp(binary, home, tool, &arguments)?;
        write_json(&repo_dir.join(format!("{tool}.json")), &payload)?;
        mcp.insert(tool.to_string(), summarize_payload(&payload));
    }

    let mut result = json!({
        "repo_id": repo_id,
        "suite": suite,
        "query": query,
        "dir": repo_dir,
        "commands": commands,
        "mcp": mcp,
        "claude": null
    });
    let prompt = build_claude_prompt(&result, &repo_dir)?;
    let prompt_path = repo_dir.join("claude-prompt.md");
    fs::write(&prompt_path, prompt.as_bytes())
        .map_err(|err| format!("write {}: {err}", prompt_path.display()))?;
    result["claude_prompt"] = json!(prompt_path);

    if options.claude {
        let response = run_claude(&options.claude_command, &prompt)?;
        let response_path = repo_dir.join("claude-response.md");
        let stderr_path = repo_dir.join("claude-stderr.txt");
        fs::write(
            &response_path,
            response["stdout"].as_str().unwrap_or_default(),
        )
        .map_err(|err| format!("write {}: {err}", response_path.display()))?;
        fs::write(
            &stderr_path,
            response["stderr"].as_str().unwrap_or_default(),
        )
        .map_err(|err| format!("write {}: {err}", stderr_path.display()))?;
        result["claude"] = json!({
            "returncode": response["returncode"],
            "response_path": response_path,
            "verdict": extract_verdict(response["stdout"].as_str().unwrap_or_default())
        });
    }

    write_json(&repo_dir.join("repo-result.json"), &result)?;
    Ok(result)
}

fn run_cli(binary: &Path, home: &Path, args: &[&str], output_path: &Path) -> Result<Value, String> {
    run_cli_with_timeout(binary, home, args, output_path, None)
}

fn run_cli_with_timeout(
    binary: &Path,
    home: &Path,
    args: &[&str],
    output_path: &Path,
    timeout: Option<Duration>,
) -> Result<Value, String> {
    let mut command = Command::new(binary);
    command.arg("--home").arg(home);
    command.args(args);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|err| format!("run {}: {err}", binary.display()))?;
    let mut timed_out = false;
    if let Some(timeout) = timeout {
        let started = SystemTime::now();
        loop {
            if child
                .try_wait()
                .map_err(|err| format!("poll {}: {err}", binary.display()))?
                .is_some()
            {
                break;
            }
            if started.elapsed().unwrap_or_default() >= timeout {
                timed_out = true;
                let _ = child.kill();
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|err| format!("wait {}: {err}", binary.display()))?;
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    fs::write(output_path, &combined)
        .map_err(|err| format!("write {}: {err}", output_path.display()))?;
    Ok(json!({
        "command": std::iter::once(binary.display().to_string())
            .chain(std::iter::once("--home".to_string()))
            .chain(std::iter::once(home.display().to_string()))
            .chain(args.iter().map(|value| value.to_string()))
            .collect::<Vec<_>>(),
        "returncode": output.status.code(),
        "timed_out": timed_out,
        "output_path": output_path,
        "summary": first_lines(&combined, 20)
    }))
}

fn call_mcp(binary: &Path, home: &Path, tool: &str, arguments: &Value) -> Result<Value, String> {
    let request = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments}
    });
    let input = format!("{request}\nshutdown\n");
    let mut child = Command::new(binary)
        .arg("--home")
        .arg(home)
        .arg("serve")
        .arg("stdio")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("spawn MCP server: {err}"))?;
    {
        use std::io::Write;
        let stdin = child
            .stdin
            .as_mut()
            .ok_or_else(|| "missing stdin".to_string())?;
        stdin
            .write_all(input.as_bytes())
            .map_err(|err| format!("write MCP stdin: {err}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|err| format!("wait MCP server: {err}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let response = stdout
        .lines()
        .find(|line| line.trim_start().starts_with('{'))
        .ok_or_else(|| format!("no JSON response for {tool}"))?;
    let response: Value =
        serde_json::from_str(response).map_err(|err| format!("parse MCP response: {err}"))?;
    Ok(json!({
        "tool": tool,
        "arguments": arguments,
        "returncode": output.status.code(),
        "stderr": String::from_utf8_lossy(&output.stderr).trim(),
        "response": response,
        "structured": response.pointer("/result/structuredContent").cloned().unwrap_or(Value::Null)
    }))
}

fn list_repos(binary: &Path, home: &Path) -> Result<Vec<RepoChoice>, String> {
    let payload = call_mcp(binary, home, "list_repos", &json!({}))?;
    let repos = payload
        .pointer("/structured/repositories")
        .and_then(Value::as_array)
        .ok_or_else(|| "list_repos did not return repositories".to_string())?;
    Ok(repos
        .iter()
        .filter_map(|repo| {
            let repo_id = repo.get("repo_id").and_then(Value::as_str)?.to_string();
            let path = repo.get("path").and_then(Value::as_str).map(str::to_string);
            Some(RepoChoice { repo_id, path })
        })
        .collect())
}

fn select_repos(repos: &[RepoChoice], selection: &str) -> Vec<RepoChoice> {
    let selection = selection.trim();
    if selection.eq_ignore_ascii_case("all") {
        return repos.to_vec();
    }
    selection
        .split(',')
        .filter_map(|item| item.trim().parse::<usize>().ok())
        .filter_map(|index| repos.get(index.saturating_sub(1)).cloned())
        .collect()
}

fn add_repo(binary: &Path, home: &Path, path: &Path) -> Result<RepoChoice, String> {
    let output = Command::new(binary)
        .arg("--home")
        .arg(home)
        .arg("repo")
        .arg("add")
        .arg(path)
        .output()
        .map_err(|err| format!("repo add {}: {err}", path.display()))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!("repo add failed:\n{stdout}{stderr}"));
    }
    let repo_id = stdout
        .lines()
        .find_map(|line| line.strip_prefix("registered "))
        .map(str::trim)
        .map(str::to_string)
        .ok_or_else(|| format!("could not parse repo add output:\n{stdout}{stderr}"))?;
    let path = stdout
        .lines()
        .find_map(|line| line.strip_prefix("path "))
        .map(str::trim)
        .map(str::to_string);
    Ok(RepoChoice { repo_id, path })
}

fn language_payload_for_repo(
    binary: &Path,
    home: &Path,
    repo: &RepoChoice,
) -> Result<Value, String> {
    let first = call_mcp(
        binary,
        home,
        "language_coverage",
        &json!({"repo_id": repo.repo_id}),
    )
    .unwrap_or_else(|err| json!({"error": err}));
    if language_payload_needs_index(&first) {
        println!("language coverage missing for {}; indexing", repo.repo_id);
        let index_output = env::temp_dir().join(format!(
            "repo-context-eval-config-{}-index.txt",
            repo.repo_id
        ));
        let index = run_cli_with_timeout(
            binary,
            home,
            &["index", &repo.repo_id],
            &index_output,
            Some(Duration::from_secs(120)),
        )?;
        if index.get("returncode").and_then(Value::as_i64).unwrap_or(1) != 0 {
            if index
                .get("timed_out")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                println!("  index timed out after 120s; suite inference may fall back to default");
            } else {
                println!(
                    "  index warning: {}",
                    index.get("summary").and_then(Value::as_str).unwrap_or("")
                );
            }
        }
        return call_mcp(
            binary,
            home,
            "language_coverage",
            &json!({"repo_id": repo.repo_id}),
        )
        .or_else(|err| Ok(json!({"error": err})));
    }
    Ok(first)
}

fn language_payload_needs_index(payload: &Value) -> bool {
    if payload.get("error").is_some() || payload.pointer("/response/error").is_some() {
        return true;
    }
    let by_language = payload
        .pointer("/structured/by_language")
        .and_then(Value::as_object);
    by_language.map(|map| map.is_empty()).unwrap_or(true)
}

fn infer_suite(language_payload: &Value) -> String {
    let by_language = language_payload
        .pointer("/structured/by_language")
        .and_then(Value::as_object);
    let count = |language: &str| -> usize {
        by_language
            .and_then(|map| map.get(language))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize
    };
    let go_score = count("go");
    let ts_score = count("typescript") + count("tsx") + count("javascript") + count("jsx");
    let py_score = count("python");
    let rust_score = count("rust");
    if go_score > ts_score && go_score > py_score && go_score > rust_score {
        "go".to_string()
    } else if ts_score > 0 && ts_score >= go_score && ts_score >= py_score {
        "ts_js".to_string()
    } else if py_score > 0 && py_score >= go_score {
        "python".to_string()
    } else if rust_score > 0 {
        "rust".to_string()
    } else {
        "default".to_string()
    }
}

fn default_query_for_suite(suite: &str) -> &'static str {
    match suite {
        "go" => "evaluate Go architecture, route wiring, tests, and exact method usage",
        "ts_js" => "evaluate TS/JS architecture, route contracts, schemas, and UI/API wiring",
        "python" => "evaluate Python architecture, package boundaries, tests, and data flow",
        "rust" => "evaluate Rust architecture, crate boundaries, tests, and call wiring",
        _ => "evaluate repository architecture and retrieval quality",
    }
}

fn print_security_flags(payload: &Value) {
    if let Some(error) = payload.get("error") {
        println!("  security check unavailable: {error}");
        return;
    }
    let text = payload.to_string();
    let lower = text.to_ascii_lowercase();
    let mut flags = Vec::new();
    for needle in [".env", "secret", "risky", "missing", "gitignore", "high"] {
        if lower.contains(needle) {
            flags.push(needle);
        }
    }
    if flags.is_empty() {
        println!("  security: no obvious .env/gitignore risk surfaced");
    } else {
        flags.sort_unstable();
        flags.dedup();
        println!("  security flags: {}", flags.join(", "));
    }
}

fn prompt(message: &str) -> Result<String, String> {
    print!("{message}");
    io::stdout()
        .flush()
        .map_err(|err| format!("flush stdout: {err}"))?;
    let mut line = String::new();
    io::stdin()
        .read_line(&mut line)
        .map_err(|err| format!("read stdin: {err}"))?;
    Ok(line.trim().to_string())
}

fn build_claude_prompt(result: &Value, repo_dir: &Path) -> Result<String, String> {
    let mut artifacts = fs::read_dir(repo_dir)
        .map_err(|err| format!("read {}: {err}", repo_dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.ends_with(".json"))
        .collect::<Vec<_>>();
    artifacts.sort();
    let local_summary =
        serde_json::to_string_pretty(result).map_err(|err| format!("render summary: {err}"))?;
    Ok(format!(
        "Use repo-context MCP results below as the subject of validation.\n\n\
         Repo: {}\nSuite: {}\nTask/query: {}\n\n\
         Please evaluate:\n\
         1. Whether indexing/vector-indexing completed cleanly.\n\
         2. Whether retrieval_benchmark is good enough for this repo and language.\n\
         3. Whether hybrid_context_pack and validation_report miss any critical files.\n\
         4. Whether token use and elapsed time look acceptable.\n\
         5. Whether warnings are actionable or misleading.\n\
         6. Whether repo-context is better than direct local-file browsing for this task.\n\
         7. Release verdict: PASS, WARN, or FAIL with concrete blocking issues.\n\n\
         Artifacts saved in this folder:\n{}\n\n\
         Local summary:\n```json\n{}\n```\n",
        result["repo_id"].as_str().unwrap_or_default(),
        result["suite"].as_str().unwrap_or_default(),
        result["query"].as_str().unwrap_or_default(),
        artifacts
            .iter()
            .map(|name| format!("- {name}"))
            .collect::<Vec<_>>()
            .join("\n"),
        local_summary
    ))
}

fn run_claude(command: &str, prompt: &str) -> Result<Value, String> {
    let output = Command::new(command)
        .arg("-p")
        .arg(prompt)
        .output()
        .map_err(|err| format!("run Claude command: {err}"))?;
    Ok(json!({
        "returncode": output.status.code(),
        "stdout": String::from_utf8_lossy(&output.stdout),
        "stderr": String::from_utf8_lossy(&output.stderr)
    }))
}

fn summarize_payload(payload: &Value) -> Value {
    let structured = payload.get("structured").unwrap_or(&Value::Null);
    let mut output = serde_json::Map::new();
    output.insert(
        "ok".to_string(),
        structured.get("ok").cloned().unwrap_or(Value::Null),
    );
    output.insert(
        "metrics".to_string(),
        structured.get("metrics").cloned().unwrap_or(Value::Null),
    );
    for key in [
        "suite",
        "passed",
        "total",
        "budget_status",
        "readiness",
        "overall",
        "warnings",
    ] {
        if let Some(value) = structured.get(key) {
            output.insert(key.to_string(), value.clone());
        }
    }
    if let Some(results) = structured.get("results").and_then(Value::as_array) {
        output.insert("results_count".to_string(), json!(results.len()));
    }
    if let Some(spans) = structured.get("spans").and_then(Value::as_array) {
        output.insert("spans_count".to_string(), json!(spans.len()));
    }
    if let Some(error) = payload.pointer("/response/error") {
        output.insert("error".to_string(), error.clone());
    }
    Value::Object(output)
}

fn write_summary(run_dir: &Path, manifest: &Value) -> Result<(), String> {
    let mut lines = vec![
        "# repo-context Evaluation Run".to_string(),
        String::new(),
        format!(
            "- Run ID: `{}`",
            manifest["run_id"].as_str().unwrap_or_default()
        ),
        format!(
            "- Binary: `{}`",
            manifest["binary"].as_str().unwrap_or_default()
        ),
        format!(
            "- Home: `{}`",
            manifest["home"].as_str().unwrap_or_default()
        ),
        format!("- Claude enabled: `{}`", manifest["claude_enabled"]),
        String::new(),
        "## Repos".to_string(),
        String::new(),
    ];
    if let Some(repos) = manifest.get("repos").and_then(Value::as_array) {
        for repo in repos {
            let bench = &repo["mcp"]["retrieval_benchmark"];
            lines.push(format!(
                "### {}",
                repo["repo_id"].as_str().unwrap_or_default()
            ));
            lines.push(String::new());
            lines.push(format!(
                "- Suite: `{}`",
                repo["suite"].as_str().unwrap_or_default()
            ));
            lines.push(format!(
                "- Query: {}",
                repo["query"].as_str().unwrap_or_default()
            ));
            lines.push(format!(
                "- Benchmark: {}/{} ok={}",
                bench.get("passed").unwrap_or(&Value::Null),
                bench.get("total").unwrap_or(&Value::Null),
                bench.get("ok").unwrap_or(&Value::Null)
            ));
            lines.push(format!(
                "- Artifacts: `{}`",
                repo["dir"].as_str().unwrap_or_default()
            ));
            if let Some(claude) = repo.get("claude").filter(|value| !value.is_null()) {
                lines.push(format!(
                    "- Claude verdict: {}",
                    claude["verdict"].as_str().unwrap_or("UNKNOWN")
                ));
            }
            lines.push(String::new());
        }
    }
    fs::write(run_dir.join("summary.md"), lines.join("\n"))
        .map_err(|err| format!("write summary: {err}"))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .map_err(|err| format!("current dir: {err}"))?
            .join(path)
    };
    let content =
        fs::read_to_string(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    serde_json::from_str(&content).map_err(|err| format!("parse {}: {err}", path.display()))
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let content =
        serde_json::to_string_pretty(value).map_err(|err| format!("render JSON: {err}"))?;
    fs::write(path, content).map_err(|err| format!("write {}: {err}", path.display()))
}

fn json_string(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_string)
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_usize(value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|err| format!("invalid integer {value}: {err}"))
}

fn absolutize(value: &str) -> Result<PathBuf, String> {
    let expanded = expand_home(value);
    if expanded.is_absolute() {
        Ok(expanded)
    } else {
        Ok(env::current_dir()
            .map_err(|err| format!("current dir: {err}"))?
            .join(expanded))
    }
}

fn expand_home(value: &str) -> PathBuf {
    if let Some(rest) = value.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(value)
}

fn safe_name(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn utc_run_id() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    format!("run-{secs}")
}

fn first_lines(value: &str, count: usize) -> String {
    value.lines().take(count).collect::<Vec<_>>().join("\n")
}

fn extract_verdict(value: &str) -> String {
    for word in value.split(|ch: char| !ch.is_ascii_alphabetic()) {
        match word.to_ascii_uppercase().as_str() {
            "PASS" | "WARN" | "FAIL" => return word.to_ascii_uppercase(),
            _ => {}
        }
    }
    "UNKNOWN".to_string()
}

fn print_help() {
    println!(
        "usage:\n\
           cargo run -p xtask -- eval [options]\n\
           cargo run -p xtask -- eval-config [options]\n\n\
         eval options:\n\
           --config PATH\n\
           --binary PATH\n\
           --home PATH\n\
           --output-dir PATH\n\
           --claude\n\
           --claude-command CMD\n\
           --skip-index\n\
           --skip-vector-index\n\
           --token-budget N\n\
           --context-token-budget N\n\n\
         eval-config options:\n\
           --binary PATH\n\
           --home PATH\n\
           --output PATH\n\
           --output-dir PATH\n\
           --skip-index-new"
    );
}
