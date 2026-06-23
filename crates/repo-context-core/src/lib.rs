pub mod ast_search;
pub mod config;
pub mod doctor;
pub mod error;
pub mod fs_layout;
pub mod graph;
pub mod index;
pub mod merkle;
pub mod parser;
pub mod registry;
pub mod repo;
pub mod repo_map;
pub mod search;
pub mod security;
pub mod snapshot;
pub mod span;
pub mod vector;

pub use error::{ContextError, Result};
