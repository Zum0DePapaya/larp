//! `larp precompile`: translates shaders and builds pipeline blobs offline
//! into the cache directories that runtime runs load from.

use std::collections::HashSet;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::make::Pending;

/// Stamp written beside `created-pipelines.bin` after a completed precompile.
const STAMP: &str = "precompiled.txt";

/// Outcome of a `precompile` run.
pub struct Done {
    pub pipelines: usize,
    pub compiled: u64,
    pub cached: u64,
    pub seconds: f64,
    pub up_to_date: bool,
}

/// Returns `(translation_key_hex, blob_folder_name)` for the active host GPU
/// and cache folder.
pub fn key() -> Option<(String, String)> {
    crate::host::host()?;
    let folder = super::blobs::entries_dir()?;
    Some((
        crate::shader_cache::key_hex(),
        folder.file_name()?.to_string_lossy().into_owned(),
    ))
}

/// Translates `containers` into the shader cache using `jobs` worker threads.
pub fn translate(containers: &[Vec<u8>], jobs: usize) -> usize {
    let next = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let finished = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            bar(
                "shaders",
                containers.len(),
                || next.load(Relaxed).min(containers.len()),
                &finished,
                String::new,
            );
        });
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    while let Some(c) = containers.get(next.fetch_add(1, Relaxed)) {
                        if crate::shader_cache::translate_into_cache(c) {
                            ok.fetch_add(1, Relaxed);
                        }
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| drop(w.join()));
        finished.store(true, Relaxed);
    });
    ok.into_inner()
}

fn read_used_keys(dir: &std::path::Path) -> HashSet<String> {
    let mut keys = HashSet::new();
    for name in ["drawn-pipelines.txt", "used-pipelines.txt"] {
        if let Ok(text) = std::fs::read_to_string(dir.join(name)) {
            for k in text
                .lines()
                .map(str::trim)
                .filter(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                keys.insert(k.to_owned());
            }
        }
    }
    keys
}

/// Offline pipeline precompilation for the cached catalog on `jobs` threads.
pub fn pipelines(
    used_only: bool,
    if_needed: bool,
    jobs: usize,
    first: impl FnOnce(),
) -> Result<Done, String> {
    let began = Instant::now();
    let (key, folder) = key().ok_or("no host device or no cache folder")?;
    let dir = super::blobs::dir().ok_or("no cache folder")?;
    super::manifest::load();
    let mut list: Vec<Arc<Pending>> = Vec::new();
    match super::created::read_listed(dir, |pending| {
        let p = Arc::new(pending);
        list.push(p.clone());
        p
    }) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("could not read listed pipelines: {e}")),
    }
    let used = read_used_keys(dir);
    let stamp = format!(
        "translation {key}\nblobs {folder}\nlisted {}\nused {}\nmode {}\n",
        list.len(),
        used.len(),
        if used_only { "used" } else { "all" }
    );
    eprintln!(
        "precompile: translation key {key}\nprecompile: blobs into {}",
        dir.join(&folder).display()
    );
    if if_needed
        && std::fs::read_to_string(dir.join(STAMP))
            .is_ok_and(|s| s == stamp || s.replace("mode all", "mode used") == stamp)
    {
        return Ok(Done {
            pipelines: 0,
            compiled: 0,
            cached: 0,
            seconds: 0.0,
            up_to_date: true,
        });
    }
    first();
    if list.is_empty() {
        eprintln!(
            "precompile: no pipeline list yet (written by the first run of the game); only translations were made"
        );
    }
    let order = ordered(&list, &used, used_only);
    let with_variant = super::created::quads();
    let mut todo: Vec<Arc<Pending>> = Vec::new();
    for i in order {
        let p = &list[i];
        if p.wants_quad(&with_variant) {
            todo.push(Arc::new(Pending::quad_of(p)));
        }
        todo.push(p.clone());
    }
    drop(list);
    let [made0, loaded0, passed0] = counts();
    let next = AtomicUsize::new(0);
    let total = todo.len();
    let finished = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            bar(
                "pipelines",
                total,
                || next.load(Relaxed).min(total),
                &finished,
                || {
                    let [m, l, p] = counts();
                    format!(
                        "  compiled {}, from cache {}",
                        m - made0,
                        l - loaded0 + p - passed0
                    )
                },
            );
        });
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    while let Some(p) = todo.get(next.fetch_add(1, Relaxed)) {
                        p.make_for_precompile();
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| drop(w.join()));
        finished.store(true, Relaxed);
    });
    drop(todo);
    super::blobs::flush();
    if let Err(e) = super::manifest::flush().transpose() {
        eprintln!("precompile: warm manifest not written: {e}");
    }
    let [made, loaded, passed] = counts();
    if let Err(e) = std::fs::write(dir.join(STAMP), stamp) {
        eprintln!("precompile: {STAMP} not written: {e}");
    }
    Ok(Done {
        pipelines: total,
        compiled: made - made0,
        cached: loaded - loaded0 + passed - passed0,
        seconds: began.elapsed().as_secs_f64(),
        up_to_date: false,
    })
}

fn counts() -> [u64; 3] {
    use super::blobs::{LOADED, MADE, PASSED_OVER};
    [
        MADE.load(Relaxed),
        LOADED.load(Relaxed),
        PASSED_OVER.load(Relaxed),
    ]
}

fn ordered(list: &[Arc<Pending>], used: &HashSet<String>, used_only: bool) -> Vec<usize> {
    let rank = |i: usize| {
        let p = &list[i];
        match (used.contains(p.key()), p.computes()) {
            (true, true) => 0u8,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    };
    let mut order: Vec<(u8, usize)> = (0..list.len())
        .map(|i| (rank(i), i))
        .filter(|&(r, _)| !used_only || r < 3)
        .collect();
    order.sort_by_key(|&(r, i)| (r, i));
    order.into_iter().map(|(_, i)| i).collect()
}

fn bar(
    label: &str,
    total: usize,
    done: impl Fn() -> usize,
    finished: &AtomicBool,
    extra: impl Fn() -> String,
) {
    let mut shown = Instant::now() - Duration::from_secs(1);
    let began = Instant::now();
    loop {
        let last = finished.load(Relaxed);
        if last || shown.elapsed() >= Duration::from_millis(250) {
            let n = if last { total } else { done() };
            let secs = began.elapsed().as_secs_f64();
            let rate = if secs > 0.1 { n as f64 / secs } else { 0.0 };
            let rem = if n > 0 && rate > 0.0 {
                (total.saturating_sub(n) as f64 / rate) as u64
            } else {
                0
            };
            let fill = if total == 0 { 30 } else { (n * 30 / total).min(30) };
            let bar: String = "#".repeat(fill) + &".".repeat(30 - fill);
            line(&format!(
                "{label} [{bar}] {n}/{total}  {rate:.0}/s  ETA {}:{:02}:{:02}{}",
                rem / 3600,
                (rem % 3600) / 60,
                rem % 60,
                extra()
            ));
            if last {
                eprintln!();
                return;
            }
            shown = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn line(s: &str) {
    let mut err = std::io::stderr().lock();
    let _ = write!(err, "\r{s}   ");
    let _ = err.flush();
}
