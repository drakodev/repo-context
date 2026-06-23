use std::path::Path;

use tree_sitter::{Node, Parser};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParserLanguage {
    TypeScript,
    Tsx,
    JavaScript,
    Jsx,
    Python,
    Go,
    Rust,
    C,
    Cpp,
    Java,
    Other(String),
}

impl ParserLanguage {
    pub fn from_path(path: &str) -> Option<Self> {
        let extension = Path::new(path).extension()?.to_str()?;
        let language = match extension {
            "ts" => Self::TypeScript,
            "tsx" => Self::Tsx,
            "js" => Self::JavaScript,
            "jsx" => Self::Jsx,
            "py" => Self::Python,
            "go" => Self::Go,
            "rs" => Self::Rust,
            "c" | "h" => Self::C,
            "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" => Self::Cpp,
            "java" => Self::Java,
            "kt" => Self::Other("kotlin".to_string()),
            "cs" => Self::Other("csharp".to_string()),
            "rb" => Self::Other("ruby".to_string()),
            "php" => Self::Other("php".to_string()),
            "swift" => Self::Other("swift".to_string()),
            "md" | "mdx" => Self::Other("markdown".to_string()),
            "json" => Self::Other("json".to_string()),
            "toml" => Self::Other("toml".to_string()),
            "yaml" | "yml" => Self::Other("yaml".to_string()),
            "sql" => Self::Other("sql".to_string()),
            "html" => Self::Other("html".to_string()),
            "css" => Self::Other("css".to_string()),
            "scss" => Self::Other("scss".to_string()),
            _ => return None,
        };
        Some(language)
    }

    pub fn as_index_language(&self) -> String {
        match self {
            Self::TypeScript | Self::Tsx => "typescript".to_string(),
            Self::JavaScript | Self::Jsx => "javascript".to_string(),
            Self::Python => "python".to_string(),
            Self::Go => "go".to_string(),
            Self::Rust => "rust".to_string(),
            Self::C => "c".to_string(),
            Self::Cpp => "cpp".to_string(),
            Self::Java => "java".to_string(),
            Self::Other(language) => language.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParsedSymbol {
    pub symbol_kind: String,
    pub name: String,
    pub signature: Option<String>,
    pub line_start: usize,
    pub line_end: usize,
}

#[derive(Debug, Clone)]
pub struct ParsedEdge {
    pub edge_kind: String,
    pub source_name: Option<String>,
    pub target_module: String,
    pub line_start: usize,
    pub line_end: usize,
}

pub trait LanguageAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol>;
    fn extract_edges(&self, _content: &str) -> Vec<ParsedEdge> {
        Vec::new()
    }
}

pub fn language_for_path(path: &str) -> Option<String> {
    ParserLanguage::from_path(path).map(|language| language.as_index_language())
}

pub fn extract_symbols_for_file(path: &str, content: &str) -> Vec<ParsedSymbol> {
    let Some(language) = ParserLanguage::from_path(path) else {
        return Vec::new();
    };

    match language {
        ParserLanguage::TypeScript
        | ParserLanguage::Tsx
        | ParserLanguage::JavaScript
        | ParserLanguage::Jsx => TsJsAdapter { language }.extract_symbols(content),
        ParserLanguage::Python => PrefixAdapter::python().extract_symbols(content),
        ParserLanguage::Go => GoAdapter.extract_symbols(content),
        ParserLanguage::Rust => PrefixAdapter::rust().extract_symbols(content),
        ParserLanguage::C | ParserLanguage::Cpp => CLikeAdapter.extract_symbols(content),
        ParserLanguage::Java => JavaAdapter.extract_symbols(content),
        ParserLanguage::Other(_) => heuristic_ts_js_symbols(content),
    }
}

pub fn extract_edges_for_file(path: &str, content: &str) -> Vec<ParsedEdge> {
    let Some(language) = ParserLanguage::from_path(path) else {
        return Vec::new();
    };

    match language {
        ParserLanguage::TypeScript
        | ParserLanguage::Tsx
        | ParserLanguage::JavaScript
        | ParserLanguage::Jsx => TsJsAdapter { language }.extract_edges(content),
        ParserLanguage::Go => GoAdapter.extract_edges(content),
        _ => Vec::new(),
    }
}

struct TsJsAdapter {
    language: ParserLanguage,
}

impl LanguageAdapter for TsJsAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol> {
        let mut symbols = tree_sitter_ts_js_symbols(&self.language, content)
            .unwrap_or_else(|| heuristic_ts_js_symbols(content));
        append_ts_js_routes(&mut symbols, content);
        symbols.sort_by(|left, right| {
            left.line_start
                .cmp(&right.line_start)
                .then(left.symbol_kind.cmp(&right.symbol_kind))
                .then(left.name.cmp(&right.name))
        });
        symbols.dedup_by(|left, right| {
            left.symbol_kind == right.symbol_kind
                && left.name == right.name
                && left.line_start == right.line_start
        });
        symbols
    }

    fn extract_edges(&self, content: &str) -> Vec<ParsedEdge> {
        tree_sitter_ts_js_edges(&self.language, content)
            .unwrap_or_else(|| heuristic_ts_js_edges(content))
    }
}

fn tree_sitter_ts_js_symbols(
    language: &ParserLanguage,
    content: &str,
) -> Option<Vec<ParsedSymbol>> {
    let parser_language = tree_sitter_language(language)?;
    let mut parser = Parser::new();
    parser.set_language(&parser_language).ok()?;
    let tree = parser.parse(content, None)?;
    let lines = content.lines().collect::<Vec<_>>();
    let mut symbols = Vec::new();
    collect_ts_js_symbols(tree.root_node(), content.as_bytes(), &lines, &mut symbols);
    Some(symbols)
}

fn tree_sitter_ts_js_edges(language: &ParserLanguage, content: &str) -> Option<Vec<ParsedEdge>> {
    let parser_language = tree_sitter_language(language)?;
    let mut parser = Parser::new();
    parser.set_language(&parser_language).ok()?;
    let tree = parser.parse(content, None)?;
    let source = content.as_bytes();
    let mut edges = Vec::new();
    collect_ts_js_edges(tree.root_node(), source, &mut edges);
    Some(edges)
}

fn tree_sitter_language(language: &ParserLanguage) -> Option<tree_sitter::Language> {
    match language {
        ParserLanguage::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        ParserLanguage::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        ParserLanguage::JavaScript | ParserLanguage::Jsx => {
            Some(tree_sitter_javascript::LANGUAGE.into())
        }
        _ => None,
    }
}

fn collect_ts_js_symbols(
    node: Node<'_>,
    source: &[u8],
    lines: &[&str],
    symbols: &mut Vec<ParsedSymbol>,
) {
    if let Some(symbol) = ts_js_symbol_from_node(node, source, lines) {
        symbols.push(symbol);
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_ts_js_symbols(child, source, lines, symbols);
    }
}

fn collect_ts_js_edges(node: Node<'_>, source: &[u8], edges: &mut Vec<ParsedEdge>) {
    if matches!(node.kind(), "import_statement" | "export_statement") {
        edges.extend(ts_js_edges_from_statement(node, source));
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_ts_js_edges(child, source, edges);
    }
}

fn ts_js_edges_from_statement(node: Node<'_>, source: &[u8]) -> Vec<ParsedEdge> {
    let statement = node_text(node, source).unwrap_or_default();
    if node.kind() == "export_statement" && node.child_by_field_name("source").is_none() {
        return local_export_edges(
            &statement,
            node.start_position().row + 1,
            node.end_position().row + 1,
        );
    }

    let Some(target_node) = node.child_by_field_name("source") else {
        return Vec::new();
    };
    let Some(target_module) = string_literal_text(target_node, source) else {
        return Vec::new();
    };
    let edge_kind = if node.kind() == "export_statement" {
        "export"
    } else {
        "import"
    };
    let mut names = imported_or_exported_names(&statement);
    if names.is_empty() {
        names.push(None);
    }

    names
        .into_iter()
        .map(|source_name| ParsedEdge {
            edge_kind: edge_kind.to_string(),
            source_name,
            target_module: target_module.clone(),
            line_start: node.start_position().row + 1,
            line_end: node.end_position().row + 1,
        })
        .collect()
}

fn local_export_edges(statement: &str, line_start: usize, line_end: usize) -> Vec<ParsedEdge> {
    let mut names = local_export_names(statement);
    if names.is_empty() {
        names.push("default".to_string());
    }

    names
        .into_iter()
        .map(|name| ParsedEdge {
            edge_kind: "export".to_string(),
            source_name: Some(name),
            target_module: ".".to_string(),
            line_start,
            line_end,
        })
        .collect()
}

fn ts_js_symbol_from_node(node: Node<'_>, source: &[u8], lines: &[&str]) -> Option<ParsedSymbol> {
    let kind = match node.kind() {
        "function_declaration" | "generator_function_declaration" => "function",
        "class_declaration" => "class",
        "interface_declaration" => "interface",
        "type_alias_declaration" => "type",
        "enum_declaration" => "enum",
        "method_definition" | "method_signature" | "public_field_definition" => "method",
        "lexical_declaration" | "variable_declaration" => {
            return ts_js_variable_symbol(node, source, lines)
        }
        _ => return None,
    };

    let name_node = node
        .child_by_field_name("name")
        .or_else(|| first_named_identifier_child(node));
    let name = node_text(name_node?, source)?;
    Some(parsed_symbol_with_range(
        kind,
        name,
        signature_for_node(node, lines),
        node.start_position().row + 1,
        node.end_position().row + 1,
    ))
}

fn ts_js_variable_symbol(node: Node<'_>, source: &[u8], lines: &[&str]) -> Option<ParsedSymbol> {
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() != "variable_declarator" && child.kind() != "variable_declaration" {
            continue;
        }

        let Some(name_node) = child
            .child_by_field_name("name")
            .or_else(|| first_named_identifier_child(child))
        else {
            continue;
        };
        let Some(name) = node_text(name_node, source) else {
            continue;
        };
        let kind = if declaration_starts_with_const(node, lines) {
            "constant"
        } else {
            "variable"
        };
        return Some(parsed_symbol_with_range(
            kind,
            name,
            signature_for_node(node, lines),
            node.start_position().row + 1,
            node.end_position().row + 1,
        ));
    }
    None
}

fn first_named_identifier_child(node: Node<'_>) -> Option<Node<'_>> {
    let mut cursor = node.walk();
    let child = node.named_children(&mut cursor).find(|child| {
        matches!(
            child.kind(),
            "identifier" | "property_identifier" | "type_identifier"
        )
    });
    child
}

fn node_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    node.utf8_text(source)
        .ok()
        .map(str::trim)
        .map(str::to_string)
        .filter(|value| !value.is_empty())
}

fn string_literal_text(node: Node<'_>, source: &[u8]) -> Option<String> {
    node_text(node, source).map(|value| {
        value
            .trim_matches('"')
            .trim_matches('\'')
            .trim_matches('`')
            .to_string()
    })
}

fn imported_or_exported_names(statement: &str) -> Vec<Option<String>> {
    let mut names = Vec::new();
    if let Some(named) = text_between(statement, "{", "}") {
        for item in named.split(',') {
            let mut tokens = item
                .trim()
                .split_whitespace()
                .filter(|token| *token != "type");
            let name = tokens.next().unwrap_or_default().trim();
            if !name.is_empty() {
                names.push(Some(name.to_string()));
            }
        }
    }

    if let Some(default_name) = default_import_name(statement) {
        names.push(Some(default_name));
    }

    if statement.contains("* as ") {
        if let Some(alias) = statement
            .split("* as ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
        {
            names.push(Some(alias.trim_matches(',').to_string()));
        }
    }

    names.sort();
    names.dedup();
    names
}

fn local_export_names(statement: &str) -> Vec<String> {
    if statement.starts_with("export default") {
        return vec!["default".to_string()];
    }

    let mut names = if statement.starts_with("export {") || statement.starts_with("export type {") {
        imported_or_exported_names(statement)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    for prefix in [
        "export const ",
        "export let ",
        "export var ",
        "export function ",
        "export async function ",
        "export class ",
        "export interface ",
        "export type ",
        "export enum ",
    ] {
        if let Some(rest) = statement.strip_prefix(prefix) {
            if let Some(name) = symbol_name_from_rest(rest) {
                names.push(name);
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

fn text_between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let after_start = text.split_once(start)?.1;
    Some(after_start.split_once(end)?.0)
}

fn default_import_name(statement: &str) -> Option<String> {
    let rest = statement.strip_prefix("import ")?;
    if rest.starts_with("type ")
        || rest.starts_with('{')
        || rest.starts_with('*')
        || rest.starts_with('"')
        || rest.starts_with('\'')
    {
        return None;
    }
    let name = rest.split(',').next()?.split_whitespace().next()?.trim();
    symbol_name_from_rest(name)
}

fn heuristic_ts_js_edges(content: &str) -> Vec<ParsedEdge> {
    let mut edges = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim();
        if !(trimmed.starts_with("import ") || trimmed.starts_with("export ")) {
            continue;
        }
        let Some(target_module) = module_specifier_from_line(trimmed) else {
            if trimmed.starts_with("export ") {
                for name in local_export_names(trimmed) {
                    edges.push(ParsedEdge {
                        edge_kind: "export".to_string(),
                        source_name: Some(name),
                        target_module: ".".to_string(),
                        line_start: line_number,
                        line_end: line_number,
                    });
                }
            }
            continue;
        };
        let edge_kind = if trimmed.starts_with("export ") {
            "export"
        } else {
            "import"
        };
        let mut names = imported_or_exported_names(trimmed);
        if names.is_empty() {
            names.push(None);
        }
        for source_name in names {
            edges.push(ParsedEdge {
                edge_kind: edge_kind.to_string(),
                source_name,
                target_module: target_module.clone(),
                line_start: line_number,
                line_end: line_number,
            });
        }
    }
    edges
}

fn module_specifier_from_line(line: &str) -> Option<String> {
    let marker = if line.contains(" from ") {
        " from "
    } else {
        "import "
    };
    let rest = line.split(marker).last()?.trim().trim_end_matches(';');
    Some(
        rest.trim_matches('"')
            .trim_matches('\'')
            .trim_matches('`')
            .to_string(),
    )
    .filter(|value| !value.is_empty())
}

fn signature_for_node(node: Node<'_>, lines: &[&str]) -> String {
    let start = node.start_position().row;
    let end = node.end_position().row.min(start + 2);
    lines
        .get(start..=end)
        .unwrap_or_default()
        .iter()
        .map(|line| line.trim())
        .collect::<Vec<_>>()
        .join(" ")
}

fn declaration_starts_with_const(node: Node<'_>, lines: &[&str]) -> bool {
    lines
        .get(node.start_position().row)
        .map(|line| line.trim_start().starts_with("const "))
        .unwrap_or(false)
}

fn heuristic_ts_js_symbols(content: &str) -> Vec<ParsedSymbol> {
    let mut symbols = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim();
        if should_skip_line(trimmed) {
            continue;
        }

        if let Some((kind, name)) = extract_prefixed_symbol(
            trimmed,
            &[
                ("export default function ", "function"),
                ("export async function ", "function"),
                ("export function ", "function"),
                ("async function ", "function"),
                ("function ", "function"),
                ("export class ", "class"),
                ("class ", "class"),
                ("export interface ", "interface"),
                ("interface ", "interface"),
                ("export type ", "type"),
                ("type ", "type"),
                ("export enum ", "enum"),
                ("enum ", "enum"),
                ("export const ", "constant"),
                ("const ", "constant"),
                ("export let ", "variable"),
                ("let ", "variable"),
                ("export var ", "variable"),
                ("var ", "variable"),
            ],
        ) {
            symbols.push(parsed_symbol(&kind, name, trimmed, line_number));
            continue;
        }
    }
    symbols
}

fn append_ts_js_routes(symbols: &mut Vec<ParsedSymbol>, content: &str) {
    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim();
        if should_skip_line(trimmed) || !is_route_line(trimmed) {
            continue;
        }

        if let Some(name) = route_name_from_line(trimmed) {
            symbols.push(parsed_symbol("route", name, trimmed, line_number));
        }
    }
}

struct PrefixAdapter {
    prefixes: &'static [(&'static str, &'static str)],
}

impl PrefixAdapter {
    fn python() -> Self {
        Self {
            prefixes: &[
                ("async def ", "function"),
                ("def ", "function"),
                ("class ", "class"),
            ],
        }
    }

    fn rust() -> Self {
        Self {
            prefixes: &[
                ("pub struct ", "struct"),
                ("struct ", "struct"),
                ("pub enum ", "enum"),
                ("enum ", "enum"),
                ("pub trait ", "trait"),
                ("trait ", "trait"),
                ("pub fn ", "function"),
                ("fn ", "function"),
                ("pub const ", "constant"),
                ("const ", "constant"),
                ("pub static ", "variable"),
                ("static ", "variable"),
            ],
        }
    }
}

impl LanguageAdapter for PrefixAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol> {
        let mut symbols = Vec::new();
        for (index, line) in content.lines().enumerate() {
            let line_number = index + 1;
            let trimmed = line.trim();
            if should_skip_line(trimmed) {
                continue;
            }

            if let Some((kind, name)) = extract_prefixed_symbol(trimmed, self.prefixes) {
                symbols.push(parsed_symbol(&kind, name, trimmed, line_number));
            }
        }
        symbols
    }
}

struct GoAdapter;

impl LanguageAdapter for GoAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol> {
        let mut symbols = Vec::new();
        let mut block_kind = None::<&'static str>;
        let mut last_type = None::<(String, &'static str)>;

        for (index, line) in content.lines().enumerate() {
            let line_number = index + 1;
            let trimmed = line.trim();
            if should_skip_line(trimmed) {
                continue;
            }
            if trimmed == "const (" {
                block_kind = Some("constant");
                continue;
            }
            if trimmed == "var (" {
                block_kind = Some("variable");
                continue;
            }
            if trimmed == ")" {
                block_kind = None;
                continue;
            }

            if let Some((kind, name)) = go_symbol_from_line(trimmed, block_kind) {
                if matches!(kind, "struct" | "interface") {
                    last_type = Some((name.clone(), kind));
                }
                symbols.push(parsed_symbol(kind, name, trimmed, line_number));
            }
            if let Some(name) = go_route_symbol_from_line(trimmed) {
                symbols.push(parsed_symbol("route", name, trimmed, line_number));
            }
            if let Some(name) = go_test_symbol_from_line(trimmed) {
                symbols.push(parsed_symbol("test", name, trimmed, line_number));
            }
            if let Some(name) = go_test_fixture_symbol_from_line(trimmed) {
                symbols.push(parsed_symbol("test_fixture", name, trimmed, line_number));
            }
            if let Some(name) = go_implementation_assertion_from_line(trimmed) {
                symbols.push(parsed_symbol("implementation", name, trimmed, line_number));
            }
            if let Some((type_name, kind)) = last_type.as_ref() {
                if *kind == "interface" {
                    if let Some(method) = go_interface_method_from_line(trimmed) {
                        symbols.push(parsed_symbol(
                            "interface_method",
                            format!("{type_name}.{method}"),
                            trimmed,
                            line_number,
                        ));
                    }
                }
            }
        }
        symbols
    }

    fn extract_edges(&self, content: &str) -> Vec<ParsedEdge> {
        go_import_edges(content)
    }
}

struct CLikeAdapter;

impl LanguageAdapter for CLikeAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol> {
        let mut symbols = Vec::new();
        for (index, line) in content.lines().enumerate() {
            let line_number = index + 1;
            let trimmed = line.trim();
            if should_skip_line(trimmed) {
                continue;
            }

            if let Some((kind, name)) = extract_prefixed_symbol(
                trimmed,
                &[
                    ("struct ", "struct"),
                    ("enum ", "enum"),
                    ("typedef struct ", "struct"),
                    ("typedef enum ", "enum"),
                    ("class ", "class"),
                    ("namespace ", "module"),
                    ("constexpr ", "constant"),
                    ("const ", "constant"),
                ],
            ) {
                symbols.push(parsed_symbol(&kind, name, trimmed, line_number));
                continue;
            }

            if looks_like_c_function(trimmed) {
                if let Some(name) = c_function_name(trimmed) {
                    symbols.push(parsed_symbol("function", name, trimmed, line_number));
                }
            }
        }
        symbols
    }
}

struct JavaAdapter;

impl LanguageAdapter for JavaAdapter {
    fn extract_symbols(&self, content: &str) -> Vec<ParsedSymbol> {
        let mut symbols = Vec::new();
        for (index, line) in content.lines().enumerate() {
            let line_number = index + 1;
            let trimmed = line.trim();
            if should_skip_line(trimmed) {
                continue;
            }

            if let Some((kind, name)) = extract_java_type(trimmed) {
                symbols.push(parsed_symbol(kind, name, trimmed, line_number));
                continue;
            }

            if looks_like_java_method(trimmed) {
                if let Some(name) = method_name_before_paren(trimmed) {
                    symbols.push(parsed_symbol("method", name, trimmed, line_number));
                }
            }
        }
        symbols
    }
}

fn parsed_symbol(kind: &str, name: String, signature: &str, line_number: usize) -> ParsedSymbol {
    parsed_symbol_with_range(kind, name, signature.to_string(), line_number, line_number)
}

fn parsed_symbol_with_range(
    kind: &str,
    name: String,
    signature: String,
    line_start: usize,
    line_end: usize,
) -> ParsedSymbol {
    ParsedSymbol {
        symbol_kind: kind.to_string(),
        name,
        signature: Some(signature),
        line_start,
        line_end,
    }
}

fn should_skip_line(line: &str) -> bool {
    line.is_empty()
        || line.starts_with("//")
        || line.starts_with('#')
        || line.starts_with('*')
        || line.starts_with("/*")
}

fn extract_prefixed_symbol(line: &str, prefixes: &[(&str, &str)]) -> Option<(String, String)> {
    for (prefix, kind) in prefixes {
        if let Some(rest) = line.strip_prefix(prefix) {
            let name = symbol_name_from_rest(rest)?;
            return Some((kind.to_string(), name));
        }
    }
    None
}

fn symbol_name_from_rest(rest: &str) -> Option<String> {
    let name = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '$' || *ch == '-')
        .collect::<String>();
    Some(name).filter(|value| !value.is_empty())
}

fn go_symbol_from_line(
    line: &str,
    block_kind: Option<&'static str>,
) -> Option<(&'static str, String)> {
    if let Some(rest) = line.strip_prefix("func ") {
        if let Some(name) = go_function_name(rest) {
            return Some(("function", name));
        }
    }
    if let Some(rest) = line.strip_prefix("type ") {
        let name = symbol_name_from_rest(rest)?;
        let kind =
            if rest.contains(" struct") || rest.contains(" struct{") || rest.ends_with(" struct") {
                "struct"
            } else if rest.contains(" interface")
                || rest.contains(" interface{")
                || rest.ends_with(" interface")
            {
                "interface"
            } else {
                "type"
            };
        return Some((kind, name));
    }
    if let Some(rest) = line.strip_prefix("const ") {
        return symbol_name_from_rest(rest).map(|name| ("constant", name));
    }
    if let Some(rest) = line.strip_prefix("var ") {
        return symbol_name_from_rest(rest).map(|name| ("variable", name));
    }
    if let Some(kind) = block_kind {
        if let Some(name) = symbol_name_from_rest(line) {
            return Some((kind, name));
        }
    }
    None
}

fn go_function_name(rest: &str) -> Option<String> {
    let rest = rest.trim_start();
    if rest.starts_with('(') {
        let after_receiver = rest.split_once(')')?.1.trim_start();
        let method = symbol_name_from_rest(after_receiver)?;
        let receiver = rest
            .trim_start_matches('(')
            .split(')')
            .next()
            .and_then(|value| value.split_whitespace().last())
            .map(|value| value.trim_start_matches('*').to_string())
            .filter(|value| !value.is_empty());
        return Some(match receiver {
            Some(receiver) => format!("{receiver}.{method}"),
            None => method,
        });
    }
    symbol_name_from_rest(rest)
}

fn go_import_edges(content: &str) -> Vec<ParsedEdge> {
    let mut edges = Vec::new();
    let mut in_import_block = false;

    for (index, line) in content.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = line.trim();
        if should_skip_line(trimmed) {
            continue;
        }

        if in_import_block {
            if trimmed == ")" {
                in_import_block = false;
                continue;
            }
            if let Some(edge) = go_import_edge_from_spec(trimmed, line_number) {
                edges.push(edge);
            }
            continue;
        }

        if trimmed == "import (" {
            in_import_block = true;
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("import ") {
            if let Some(edge) = go_import_edge_from_spec(rest, line_number) {
                edges.push(edge);
            }
        }
    }

    edges
}

fn go_import_edge_from_spec(spec: &str, line_number: usize) -> Option<ParsedEdge> {
    let spec = spec.split("//").next()?.trim();
    if spec.is_empty() {
        return None;
    }
    let quote_start = spec.find('"')?;
    let quote_end = spec[quote_start + 1..].find('"')? + quote_start + 1;
    let target_module = spec[quote_start + 1..quote_end].to_string();
    if target_module.is_empty() {
        return None;
    }
    let alias = spec[..quote_start].trim();
    let source_name = if alias.is_empty() || alias == "_" || alias == "." {
        go_import_default_name(&target_module)
    } else {
        Some(alias.to_string())
    };
    Some(ParsedEdge {
        edge_kind: "import".to_string(),
        source_name,
        target_module,
        line_start: line_number,
        line_end: line_number,
    })
}

fn go_import_default_name(target_module: &str) -> Option<String> {
    let mut parts = target_module.rsplit('/');
    let last = parts.next()?;
    let raw_name = if is_go_major_version_suffix(last) {
        parts.next().unwrap_or(last)
    } else {
        last
    };
    let package_name = raw_name
        .strip_prefix("go-")
        .unwrap_or(raw_name)
        .replace('-', "_");
    Some(package_name).filter(|value| !value.is_empty())
}

fn go_route_symbol_from_line(line: &str) -> Option<String> {
    if let Some(method) = go_quoted_arg_after(line, ".Method(", 0) {
        if let Some(path) =
            go_quoted_arg_after(line, ".Method(", 1).filter(|path| path.starts_with('/'))
        {
            return Some(format!("{} {}", method.to_ascii_uppercase(), path));
        }
    }
    if let Some(method) = go_quoted_arg_after(line, ".MethodFunc(", 0) {
        if let Some(path) =
            go_quoted_arg_after(line, ".MethodFunc(", 1).filter(|path| path.starts_with('/'))
        {
            return Some(format!("{} {}", method.to_ascii_uppercase(), path));
        }
    }
    let route_methods = [
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "CONNECT",
        "OPTIONS",
        "HEAD",
        "Get",
        "Post",
        "Put",
        "Patch",
        "Delete",
        "Connect",
        "Options",
        "Head",
        "Any",
        "Match",
        "Mount",
        "Route",
        "HandleFunc",
        "Handle",
    ];
    for method in route_methods {
        let needle = format!(".{method}(");
        if let Some(path) = go_quoted_first_arg_after(line, &needle) {
            let normalized_method = match method {
                "Handle" | "HandleFunc" => "HANDLE",
                value => value,
            };
            return Some(format!("{} {path}", normalized_method.to_ascii_uppercase()));
        }
    }
    go_quoted_first_arg_after(line, "http.HandleFunc(")
        .or_else(|| go_quoted_first_arg_after(line, "http.Handle("))
        .map(|path| format!("HANDLE {path}"))
}

fn go_quoted_first_arg_after(line: &str, needle: &str) -> Option<String> {
    go_quoted_arg_after(line, needle, 0).filter(|path| path.starts_with('/'))
}

fn go_quoted_arg_after(line: &str, needle: &str, arg_index: usize) -> Option<String> {
    let start = line.find(needle)? + needle.len();
    let mut rest = &line[start..];
    for index in 0..=arg_index {
        let quote = rest.chars().find(|ch| *ch == '"' || *ch == '`')?;
        let quote_start = rest.find(quote)? + quote.len_utf8();
        let after_quote = &rest[quote_start..];
        let quote_end = after_quote.find(quote)?;
        let value = &after_quote[..quote_end];
        if index == arg_index {
            return Some(value.to_string());
        }
        rest = &after_quote[quote_end + quote.len_utf8()..];
    }
    None
}

fn go_test_symbol_from_line(line: &str) -> Option<String> {
    let rest = line.strip_prefix("func ")?;
    let name = symbol_name_from_rest(rest)?;
    if name.starts_with("Test") || name.starts_with("Benchmark") || name.starts_with("Example") {
        Some(name)
    } else {
        None
    }
}

fn go_test_fixture_symbol_from_line(line: &str) -> Option<String> {
    if line.contains("suite.Run(") {
        return Some("testify suite".to_string());
    }
    if line.contains("mock.Mock") {
        return Some("testify mock".to_string());
    }
    if let Some(rest) = line.strip_prefix("type ") {
        let name = symbol_name_from_rest(rest)?;
        if name.starts_with("Mock") || name.ends_with("Mock") {
            return Some(format!("mock {name}"));
        }
    }
    let Some((left, right)) = line.split_once(":=") else {
        return None;
    };
    let name = left.trim();
    if name == "tests" && right.contains("[]struct") {
        Some("table tests".to_string())
    } else {
        None
    }
}

fn go_implementation_assertion_from_line(line: &str) -> Option<String> {
    if !line.starts_with("var _ ") || !line.contains(" = ") {
        return None;
    }
    let rest = line.strip_prefix("var _ ")?.trim();
    let (interface_name, assigned) = rest.split_once(" = ")?;
    let concrete = assigned
        .trim()
        .trim_start_matches("(*")
        .trim_start_matches('&')
        .trim_start_matches('*')
        .split(|ch: char| matches!(ch, ')' | '{' | '('))
        .next()?
        .trim();
    if interface_name.is_empty() || concrete.is_empty() {
        None
    } else {
        Some(format!("{concrete} implements {}", interface_name.trim()))
    }
}

fn go_interface_method_from_line(line: &str) -> Option<String> {
    if line.starts_with("type ") || line.starts_with("func ") || line.contains(" struct") {
        return None;
    }
    let before_paren = line.split('(').next()?.trim();
    if is_go_identifier(before_paren) {
        Some(before_paren.to_string())
    } else {
        None
    }
}

fn is_go_identifier(value: &str) -> bool {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn is_go_major_version_suffix(value: &str) -> bool {
    value
        .strip_prefix('v')
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit()))
}

fn is_route_line(line: &str) -> bool {
    line.contains(".get(")
        || line.contains(".post(")
        || line.contains(".put(")
        || line.contains(".delete(")
        || line.contains(".patch(")
        || line.contains(".options(")
        || line.contains(".head(")
        || line.contains(".all(")
        || line.contains(".use(")
        || line.starts_with("@Controller(")
        || line.starts_with("@Get(")
        || line.starts_with("@Post(")
        || line.starts_with("@Put(")
        || line.starts_with("@Patch(")
        || line.starts_with("@Delete(")
        || line.starts_with("export async function GET")
        || line.starts_with("export async function POST")
        || line.starts_with("export async function PUT")
        || line.starts_with("export async function PATCH")
        || line.starts_with("export async function DELETE")
        || line.starts_with("export function GET")
        || line.starts_with("export function POST")
}

fn route_name_from_line(line: &str) -> Option<String> {
    if let Some(rest) = line
        .strip_prefix("export async function ")
        .or_else(|| line.strip_prefix("export function "))
    {
        let method = symbol_name_from_rest(rest)?.to_ascii_uppercase();
        if is_http_method(&method) {
            return Some(method);
        }
    }
    let raw = route_first_string_arg(line).or_else(|| {
        line.split('(')
            .nth(1)
            .and_then(|rest| rest.split(',').next())
            .map(|value| {
                value
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\'')
                    .to_string()
            })
    })?;
    if raw.starts_with('/') || raw == "*" {
        return Some(raw);
    }
    if line.starts_with('@') && !raw.is_empty() {
        return Some(format!("/{raw}"));
    }
    None
}

fn route_first_string_arg(line: &str) -> Option<String> {
    let start = line.find('(')? + 1;
    let rest = &line[start..];
    let quote = rest
        .chars()
        .find(|ch| *ch == '"' || *ch == '\'' || *ch == '`')?;
    let quote_start = rest.find(quote)? + quote.len_utf8();
    let after_quote = &rest[quote_start..];
    let quote_end = after_quote.find(quote)?;
    Some(after_quote[..quote_end].to_string())
}

fn is_http_method(value: &str) -> bool {
    matches!(
        value,
        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "OPTIONS" | "HEAD"
    )
}

fn looks_like_c_function(line: &str) -> bool {
    line.contains('(')
        && line.contains(')')
        && (line.ends_with('{') || line.ends_with(';'))
        && !line.starts_with("if ")
        && !line.starts_with("for ")
        && !line.starts_with("while ")
        && !line.starts_with("switch ")
        && !line.starts_with("return ")
}

fn c_function_name(line: &str) -> Option<String> {
    method_name_before_paren(line)
}

fn looks_like_java_method(line: &str) -> bool {
    line.contains('(')
        && line.contains(')')
        && (line.ends_with('{') || line.ends_with(';'))
        && !line.starts_with("if ")
        && !line.starts_with("for ")
        && !line.starts_with("while ")
        && !line.starts_with("switch ")
        && !line.starts_with("return ")
        && !line.starts_with("new ")
}

fn method_name_before_paren(line: &str) -> Option<String> {
    let before_paren = line.split('(').next()?.trim_end();
    before_paren
        .split_whitespace()
        .last()
        .map(|name| name.trim_matches('*').trim_matches('&').to_string())
        .filter(|name| !name.is_empty() && name.chars().any(|ch| ch.is_ascii_alphabetic()))
}

fn extract_java_type(line: &str) -> Option<(&'static str, String)> {
    let tokens = line
        .split(|ch: char| ch.is_whitespace() || matches!(ch, '{' | '<'))
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    for window in tokens.windows(2) {
        let kind = match window[0] {
            "class" => "class",
            "interface" => "interface",
            "enum" => "enum",
            "record" => "class",
            _ => continue,
        };
        return Some((kind, window[1].to_string()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_name_requires_http_path_literal() {
        assert_eq!(
            route_name_from_line("invoices.get('/stats', async (c) => c.json({}))"),
            Some("/stats".to_string())
        );
        assert_eq!(
            route_name_from_line("invoices.post(\"/\", async (c) => c.json({}))"),
            Some("/".to_string())
        );
        assert_eq!(
            route_name_from_line("app.use('*', auth)"),
            Some("*".to_string())
        );
        assert_eq!(
            route_name_from_line("const user = await User.get('user');"),
            None
        );
        assert_eq!(
            route_name_from_line("const value = cache.get(\"invoice\");"),
            None
        );
    }

    #[test]
    fn go_adapter_extracts_core_symbols() {
        let source = r#"
package billing

import "context"

import (
    "net/http"
    redis "github.com/redis/go-redis/v9"
    "github.com/acme/go-widget/v2"
    _ "github.com/lib/pq"
)

const AppName = "billing"

const (
    StatusPending = "pending"
    StatusPaid = "paid"
)

var DefaultLimit = 100

type Invoice struct {
    ID string
}

type Store interface {
    Save(invoice Invoice) error
}

type InvoiceID string

type MockStore struct {
    mock.Mock
}

func NewInvoice(id string) Invoice {
    return Invoice{ID: id}
}

func (s *Service) LinkInvoice(id InvoiceID) error {
    return nil
}

func wireRoutes(router *gin.Engine, mux *http.ServeMux) {
    router.GET("/health", healthHandler)
    router.POST("/invoices", createInvoice)
    echo.GET("/echo/accounts", echoHandler)
    fiber.Get("/fiber/accounts", fiberHandler)
    chi.Get("/chi/accounts", chiHandler)
    router.Any("/catch-all", catchAll)
    chi.Method("PATCH", "/chi/invoices", patchInvoice)
    mux.HandleFunc("/oauth/token", tokenHandler)
    mux.Handle("/assets/", assetHandler)
    http.HandleFunc("/debug", debugHandler)
    http.Handle("/metrics", metricsHandler)
}

var _ Store = (*Service)(nil)

func TestInvoiceRoutes(t *testing.T) {
    tests := []struct { name string }{{name: "happy"}}
    suite.Run(t, new(RouteSuite))
}
"#;
        let symbols = extract_symbols_for_file("billing/invoice.go", source);
        let pairs = symbols
            .iter()
            .map(|symbol| (symbol.symbol_kind.as_str(), symbol.name.as_str()))
            .collect::<Vec<_>>();
        assert!(pairs.contains(&("constant", "AppName")));
        assert!(pairs.contains(&("constant", "StatusPending")));
        assert!(pairs.contains(&("variable", "DefaultLimit")));
        assert!(pairs.contains(&("struct", "Invoice")));
        assert!(pairs.contains(&("interface", "Store")));
        assert!(pairs.contains(&("type", "InvoiceID")));
        assert!(pairs.contains(&("function", "NewInvoice")));
        assert!(pairs.contains(&("function", "Service.LinkInvoice")));
        assert!(pairs.contains(&("function", "wireRoutes")));
        assert!(pairs.contains(&("interface_method", "Store.Save")));
        assert!(pairs.contains(&("route", "GET /health")));
        assert!(pairs.contains(&("route", "POST /invoices")));
        assert!(pairs.contains(&("route", "GET /echo/accounts")));
        assert!(pairs.contains(&("route", "GET /fiber/accounts")));
        assert!(pairs.contains(&("route", "GET /chi/accounts")));
        assert!(pairs.contains(&("route", "ANY /catch-all")));
        assert!(pairs.contains(&("route", "PATCH /chi/invoices")));
        assert!(pairs.contains(&("route", "HANDLE /oauth/token")));
        assert!(pairs.contains(&("route", "HANDLE /assets/")));
        assert!(pairs.contains(&("route", "HANDLE /debug")));
        assert!(pairs.contains(&("route", "HANDLE /metrics")));
        assert!(pairs.contains(&("implementation", "Service implements Store")));
        assert!(pairs.contains(&("test", "TestInvoiceRoutes")));
        assert!(pairs.contains(&("test_fixture", "table tests")));
        assert!(pairs.contains(&("test_fixture", "testify suite")));
        assert!(pairs.contains(&("test_fixture", "mock MockStore")));
        assert!(pairs.contains(&("test_fixture", "testify mock")));

        let edges = extract_edges_for_file("billing/invoice.go", source);
        let imports = edges
            .iter()
            .map(|edge| {
                (
                    edge.edge_kind.as_str(),
                    edge.source_name.as_deref(),
                    edge.target_module.as_str(),
                )
            })
            .collect::<Vec<_>>();
        assert!(imports.contains(&("import", Some("context"), "context")));
        assert!(imports.contains(&("import", Some("http"), "net/http")));
        assert!(imports.contains(&("import", Some("redis"), "github.com/redis/go-redis/v9")));
        assert!(imports.contains(&("import", Some("widget"), "github.com/acme/go-widget/v2")));
        assert!(imports.contains(&("import", Some("pq"), "github.com/lib/pq")));
    }

    #[test]
    fn ts_js_adapter_extracts_express_next_and_nest_routes() {
        let source = r#"
import express from "express";
import { Controller, Get, Post } from "@nestjs/common";

const app = express();
app.get("/health", handler);
app.post("/users", handler);

export async function GET(request: NextRequest) {
  return NextResponse.json({});
}

@Controller("accounts")
export class AccountController {
  @Get(":id")
  findOne() {}

  @Post("/")
  create() {}
}
"#;
        let symbols = extract_symbols_for_file("apps/api/src/accounts.controller.ts", source);
        let pairs = symbols
            .iter()
            .map(|symbol| (symbol.symbol_kind.as_str(), symbol.name.as_str()))
            .collect::<Vec<_>>();
        assert!(pairs.contains(&("route", "/health")));
        assert!(pairs.contains(&("route", "/users")));
        assert!(pairs.contains(&("route", "GET")));
        assert!(pairs.contains(&("route", "/accounts")));
        assert!(pairs.contains(&("route", "/:id")));
        assert!(pairs.contains(&("route", "/")));
    }
}
