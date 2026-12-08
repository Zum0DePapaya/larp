//! `larp precompile`: translates shaders and builds listed pipelines offline
//! into the cache directories that `larp run` reads.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use larp_hle::modules::d3d12x::{precompile, shader_replace};

use crate::shader::{MAX_FILE, sources};

pub fn run(paths: Vec<PathBuf>, used_only: bool, if_needed: bool, jobs: Option<usize>) -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let pipelines = match std::env::var_os("LARP_PIPELINE_CACHE_DIR") {
        Some(dir) => larp_core::config::cache_dir_at(Path::new(&dir))?,
        None => cfg.cache_subdir("pipelines")?,
    };
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipelines);
    shader_replace::open().map_err(anyhow::Error::msg)?;
    let jobs = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let done = precompile::pipelines(used_only, if_needed, jobs, || {
        if paths.is_empty() {
            return;
        }
        let containers = containers(&paths);
        eprintln!("precompile: {} shader containers in {} paths", containers.len(), paths.len());
        let ok = precompile::translate(&containers, jobs);
        eprintln!("precompile: {ok} of them translate");
    })
    .map_err(anyhow::Error::msg)?;
    if done.up_to_date {
        println!("precompile: up to date (nothing changed since the last precompile)");
    } else {
        println!(
            "precompile: {} pipelines in {:.0} s ({:.0}/s): {} compiled, {} already cached",
            done.pipelines,
            done.seconds,
            done.pipelines as f64 / done.seconds.max(0.001),
            done.compiled,
            done.cached
        );
    }
    Ok(())
}

/// Every shader container in the files under `paths`, deduplicated by hash.
fn containers(paths: &[PathBuf]) -> Vec<Vec<u8>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else { continue };
            for source in sources(&data) {
                if let Some(bytes) = source.bytes()
                    && seen.insert(*blake3::hash(&bytes).as_bytes())
                {
                    out.push(bytes.into_owned());
                }
            }
        }
    }
    out
}
