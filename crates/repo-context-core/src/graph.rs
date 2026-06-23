use crate::fs_layout::ContextHome;
use crate::index::migrate_index;
use crate::registry::RepositoryRecord;
use crate::Result;
use rusqlite::{params, Connection};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub path: String,
    pub language: Option<String>,
    pub edge_kind: String,
    pub source_name: Option<String>,
    pub target_module: String,
    pub target_path: Option<String>,
    pub line_start: usize,
    pub line_end: usize,
}

#[derive(Debug, Clone)]
pub struct DependencyMap {
    pub repo_id: String,
    pub path: String,
    pub imports: Vec<GraphEdge>,
    pub exports: Vec<GraphEdge>,
    pub dependents: Vec<GraphEdge>,
}

#[derive(Debug, Clone)]
pub struct WhoUses {
    pub repo_id: String,
    pub query: String,
    pub cross_file_only: bool,
    pub edge_kinds: Vec<String>,
    pub matches: Vec<GraphEdge>,
}

pub fn dependency_map(
    home: &ContextHome,
    repo: &RepositoryRecord,
    path: &str,
    include_dependents: bool,
) -> Result<DependencyMap> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    let edges = edges_for_path(&connection, path)?;
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    for edge in edges {
        if edge.edge_kind == "export" {
            exports.push(edge);
        } else {
            imports.push(edge);
        }
    }
    let dependents = if include_dependents {
        dependents_for_path(&connection, path)?
    } else {
        Vec::new()
    };

    Ok(DependencyMap {
        repo_id: repo.repo_id.clone(),
        path: path.to_string(),
        imports,
        exports,
        dependents,
    })
}

pub fn who_uses(
    home: &ContextHome,
    repo: &RepositoryRecord,
    query: &str,
    limit: usize,
    include_self_edges: bool,
    cross_file_only: bool,
    edge_kinds: &[String],
) -> Result<WhoUses> {
    let connection = Connection::open(home.repo_index_file(&repo.repo_id))?;
    migrate_index(&connection)?;
    let like_query = format!("%{}%", query);
    let edge_kind_filter = edge_kinds
        .iter()
        .map(|kind| kind.as_str())
        .collect::<BTreeSet<_>>();
    let fetch_limit = limit.saturating_mul(5).max(limit);
    let mut statement = connection.prepare(
        "
        SELECT path, language, edge_kind, source_name, target_module, target_path, line_start, line_end
        FROM file_edges
        WHERE source_name LIKE ?1
           OR target_module LIKE ?1
           OR target_path LIKE ?1
        ORDER BY path, line_start
        LIMIT ?2
        ",
    )?;
    let rows = statement.query_map(params![like_query, fetch_limit], graph_edge_from_row)?;
    let mut matches = Vec::new();
    for row in rows {
        let edge = row?;
        if !include_self_edges && is_self_export_edge(&edge) {
            continue;
        }
        if cross_file_only && is_same_file_edge(&edge) {
            continue;
        }
        if !edge_kind_filter.is_empty() && !edge_kind_filter.contains(edge.edge_kind.as_str()) {
            continue;
        }
        matches.push(edge);
        if matches.len() >= limit {
            break;
        }
    }

    Ok(WhoUses {
        repo_id: repo.repo_id.clone(),
        query: query.to_string(),
        cross_file_only,
        edge_kinds: edge_kinds.to_vec(),
        matches,
    })
}

fn is_self_export_edge(edge: &GraphEdge) -> bool {
    edge.edge_kind == "export"
        && edge.target_module == "."
        && edge.target_path.as_deref() == Some(edge.path.as_str())
}

fn is_same_file_edge(edge: &GraphEdge) -> bool {
    edge.target_path.as_deref() == Some(edge.path.as_str())
}

fn edges_for_path(connection: &Connection, path: &str) -> Result<Vec<GraphEdge>> {
    let mut statement = connection.prepare(
        "
        SELECT path, language, edge_kind, source_name, target_module, target_path, line_start, line_end
        FROM file_edges
        WHERE path = ?1
          AND edge_kind IN ('import', 'export')
        ORDER BY edge_kind, line_start, source_name
        ",
    )?;
    let rows = statement.query_map(params![path], graph_edge_from_row)?;
    let mut edges = Vec::new();
    for row in rows {
        edges.push(row?);
    }
    Ok(edges)
}

fn dependents_for_path(connection: &Connection, path: &str) -> Result<Vec<GraphEdge>> {
    let mut statement = connection.prepare(
        "
        SELECT path, language, edge_kind, source_name, target_module, target_path, line_start, line_end
        FROM file_edges
        WHERE target_path = ?1
          AND edge_kind IN ('import', 'export')
          AND NOT (path = ?1 AND edge_kind = 'export' AND target_module = '.')
        ORDER BY path, line_start
        ",
    )?;
    let rows = statement.query_map(params![path], graph_edge_from_row)?;
    let mut edges = Vec::new();
    for row in rows {
        edges.push(row?);
    }
    Ok(edges)
}

fn graph_edge_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GraphEdge> {
    Ok(GraphEdge {
        path: row.get(0)?,
        language: row.get(1)?,
        edge_kind: row.get(2)?,
        source_name: row.get(3)?,
        target_module: row.get(4)?,
        target_path: row.get(5)?,
        line_start: row.get(6)?,
        line_end: row.get(7)?,
    })
}
