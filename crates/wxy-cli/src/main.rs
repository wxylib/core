//! `wxy`: wxylib from the shell.
//!
//! ```sh
//! wxy warp in.tif out.zarr --crs EPSG:3031 --extent -4e6 -4e6 4e6 4e6 --size 145 145
//! wxy points in.tif --crs EPSG:4326 < lonlat.csv > values.csv
//! wxy zonal in.tif zones.geojson > stats.csv
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use wxy_source::ChunkSource;
use wxy_warp::{GridSpec, Overview, ResampleAlg, WarpOptions, WarpPlan};

#[derive(Parser)]
#[command(name = "wxy", version, about = "wxylib from the shell")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// parsed once per run, so the size of one variant does not matter
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Warp a GeoTIFF or Zarr array onto a target grid, written as GeoZarr.
    Warp(Warp),
    /// Read a GeoTIFF or Zarr array at points (x,y lines on stdin), each
    /// chunk fetched once; values go to stdout as CSV.
    Points(Points),
    /// Summarise a GeoTIFF or Zarr array over GeoJSON polygons (the cells
    /// GDAL's rasterizer would burn); statistics go to stdout as CSV.
    Zonal(Zonal),
}

#[derive(Parser)]
struct Zonal {
    /// Source: a GeoTIFF file or https:// URL, or a Zarr store directory.
    source: PathBuf,
    /// GeoJSON: a FeatureCollection, a Feature, or a bare geometry, of
    /// Polygon or MultiPolygon.
    polygons: PathBuf,
    /// CRS of the polygons (GeoJSON's is lon/lat).
    #[arg(long, default_value = "EPSG:4326")]
    crs: String,
    /// Every cell a polygon touches, not only those whose centre it covers.
    #[arg(long, conflicts_with = "coverage")]
    all_touched: bool,
    /// Weight each cell by the fraction of it a polygon covers (exact
    /// coverage, as exactextract): count is the covered cells' sum of
    /// fractions, sum the fraction-weighted sum.
    #[arg(long)]
    coverage: bool,
    /// Array to read in a Zarr source.
    #[arg(long, default_value = "/data")]
    source_array: String,
    /// Place a curvilinear Zarr source by its CF cell bounds.
    #[arg(long)]
    bounds: bool,
    /// Print the plan as JSON (the chunks it fetches, the bytes that
    /// costs, how it is chunked) and stop, reading no data.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Parser)]
struct Points {
    /// Source: a GeoTIFF file or https:// URL, or a Zarr store directory.
    source: PathBuf,
    /// CRS of the points (EPSG:NNNN or a PROJ string; built with the
    /// terrio-crs feature, also WKT, PROJJSON, ESRI:NNNN or OGC:CRS84).
    #[arg(long, default_value = "EPSG:4326")]
    crs: String,
    /// Array to read in a Zarr source.
    #[arg(long, default_value = "/data")]
    source_array: String,
    /// Place a curvilinear Zarr source by its CF cell bounds.
    #[arg(long)]
    bounds: bool,
    /// Leave points beyond a 360 degree lon/lat source's edge off it, as
    /// GDAL does, instead of wrapping their longitude.
    #[arg(long)]
    no_wrap: bool,
    /// near reads the cell a point falls in (gdallocationinfo); the others
    /// interpolate as GDAL's InterpolateAtPoint, empty where it has no value.
    #[arg(long, short, value_enum, default_value_t = PointResampling::Near)]
    resampling: PointResampling,
    /// Print the plan as JSON (the chunks it fetches, the bytes that
    /// costs, how it is chunked) and stop, reading no data.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum PointResampling {
    Near,
    Bilinear,
    Cubic,
    Cubicspline,
}

#[derive(Parser)]
struct Warp {
    /// Source: a GeoTIFF file or https:// URL, or a Zarr store directory.
    source: PathBuf,
    /// Output Zarr store directory, created if missing.
    output: PathBuf,
    /// Target CRS as an EPSG:NNNN code, such as EPSG:3031. (The CRS backend
    /// also reads PROJ strings, but GeoZarr's proj: has no place to record
    /// one. Built with the terrio-crs feature, WKT2, PROJJSON and other
    /// AUTH:CODE forms work too.)
    #[arg(long)]
    crs: String,
    /// Target extent: xmin ymin xmax ymax, in target CRS units.
    #[arg(long, required = true, num_args = 4, value_names = ["XMIN", "YMIN", "XMAX", "YMAX"], allow_negative_numbers = true)]
    extent: Vec<f64>,
    /// Target size in cells: ncol nrow.
    #[arg(long, required = true, num_args = 2, value_names = ["NCOL", "NROW"])]
    size: Vec<usize>,
    /// Resampling method.
    #[arg(long, short, value_enum, default_value_t = Resampling::Near)]
    resampling: Resampling,
    /// With -r mode, the value kept when several cover the same area, as
    /// gdalwarp's -wo MODE_TIES.
    #[arg(long, value_enum, default_value_t = Ties::First)]
    mode_ties: Ties,
    /// With -r average or mode, intersect each target cell's outline
    /// (each edge cut into N segments) exactly with the source cells
    /// instead of GDAL's corner box: conservative remapping, in source
    /// cell area. About 25 times slower.
    #[arg(long, value_name = "N")]
    exact_footprint: Option<usize>,
    /// Kernel scale, target cells per source cell, for every chunk:
    /// x y (gdalwarp's -wo XSCALE= -wo YSCALE=). Without it the scale is
    /// estimated per chunk; give one to keep separately warped tiles
    /// seamless.
    #[arg(long, num_args = 2, value_names = ["X", "Y"])]
    kernel_scale: Option<Vec<f64>>,
    /// Maximum error of the approximate transformer, in pixels; 0 is exact.
    #[arg(long, default_value_t = 0.125)]
    error_threshold: f64,
    /// Nodata, overriding the source's.
    #[arg(long, allow_negative_numbers = true)]
    nodata: Option<f64>,
    /// Array to read when the source is Zarr.
    #[arg(long, default_value = "/data")]
    source_array: String,
    /// Array to write in the output store.
    #[arg(long, default_value = "/data")]
    array: String,
    /// Leave target cells beyond a 360 degree lon/lat source's edge empty,
    /// as GDAL's warper does, instead of wrapping longitude and reading pole rows.
    #[arg(long)]
    no_wrap: bool,
    /// Warp in one pass with a 1:1 kernel instead of chunk by chunk as
    /// GDAL's warper does. Faster on large targets, but bilinear, cubic and
    /// lanczos then sample rather than smooth a target coarser than the
    /// source.
    #[arg(long)]
    plain: bool,
    /// Overview to read from a GeoTIFF with overviews, as gdalwarp's -ovr:
    /// auto (the coarsest still finer than the target), auto-N (N levels
    /// finer than that), N (overview N, 0 being the first) or none.
    #[arg(long, default_value = "auto", value_parser = parse_overview)]
    overview: Overview,
    /// Place a curvilinear Zarr source by its CF cell bounds (the cell
    /// corners) instead of by its cell centres as GDAL does.
    #[arg(long)]
    bounds: bool,
    /// Keep the source's bytes, as fetched, in this cache directory
    /// (append-only Parquet fragments) and read from it what it already
    /// holds. GeoTIFF sources (files or URLs; URL rows are validated by the
    /// server's etag) and byte-reference tables.
    #[arg(long, value_name = "DIR")]
    cache: Option<PathBuf>,
    /// For a byte-reference table source, the `remap` target its source
    /// paths are rewritten by (such as a mirror, or local copies).
    #[arg(long, value_name = "TARGET")]
    remap: Option<String>,
    /// Working memory one warp chunk may take, in MB, before it is split
    /// into smaller chunks (gdalwarp's -wm).
    #[arg(long, default_value_t = 64.0)]
    wm: f64,
    /// Replace the output array if it exists.
    #[arg(long)]
    overwrite: bool,
    /// Print the plan as JSON (the chunks it fetches, the bytes that
    /// costs, how it is chunked) and stop, reading no data.
    #[arg(long)]
    dry_run: bool,
    /// Warp a vector field: the source array is its first component (u)
    /// and this names the second (v) in the same Zarr source. Both are
    /// warped, then turned at each target cell to the target grid's axes
    /// (east/north on a lon/lat target), as `--frame` says the source's
    /// are. Needs --frame.
    #[arg(
        long,
        value_name = "ARRAY",
        requires = "frame",
        conflicts_with = "v_source"
    )]
    v_array: Option<String>,
    /// As --v-array, with the second component in another source (such
    /// as a second GeoTIFF on the same grid).
    #[arg(long, value_name = "SOURCE", requires = "frame")]
    v_source: Option<PathBuf>,
    /// Array to write the second component to (default: the --v-array
    /// name, else /v).
    #[arg(long, value_name = "ARRAY")]
    v_output: Option<String>,
    /// What the source's two components mean: east-north (u eastward, v
    /// northward, as CF eastward_sea_water_velocity) or grid (along the
    /// source grid's x and y axes, as CF sea_water_x_velocity, on a
    /// conformal grid).
    #[arg(long, value_enum)]
    frame: Option<VecFrame>,
    /// The source's CRS, replacing what the source records (or fails to:
    /// a GeoTIFF with a user-defined projection, a Zarr store whose
    /// grid_mapping is missing).
    #[arg(long, value_name = "CRS")]
    source_crs: Option<String>,
}

#[derive(Clone, Copy, ValueEnum)]
enum VecFrame {
    EastNorth,
    Grid,
}

impl From<VecFrame> for wxy_warp::VectorFrame {
    fn from(f: VecFrame) -> Self {
        match f {
            VecFrame::EastNorth => wxy_warp::VectorFrame::EastNorth,
            VecFrame::Grid => wxy_warp::VectorFrame::Grid,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Resampling {
    Near,
    Bilinear,
    Cubic,
    Lanczos,
    Average,
    Mode,
}

impl From<Resampling> for ResampleAlg {
    fn from(r: Resampling) -> Self {
        match r {
            Resampling::Near => ResampleAlg::NearestNeighbour,
            Resampling::Bilinear => ResampleAlg::Bilinear,
            Resampling::Cubic => ResampleAlg::Cubic,
            Resampling::Lanczos => ResampleAlg::Lanczos,
            Resampling::Average => ResampleAlg::Average,
            Resampling::Mode => ResampleAlg::Mode,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Ties {
    First,
    Min,
    Max,
}

impl From<Ties> for wxy_warp::ModeTies {
    fn from(t: Ties) -> Self {
        match t {
            Ties::First => wxy_warp::ModeTies::First,
            Ties::Min => wxy_warp::ModeTies::Min,
            Ties::Max => wxy_warp::ModeTies::Max,
        }
    }
}

fn parse_overview(s: &str) -> Result<Overview, String> {
    let l = s.to_ascii_lowercase();
    let bad = || format!("{s:?}: use auto, auto-N, N or none");
    match l.as_str() {
        "auto" => Ok(Overview::Auto),
        "none" => Ok(Overview::None),
        _ => match l.strip_prefix("auto-") {
            Some(n) => n.parse().map(Overview::AutoFiner).map_err(|_| bad()),
            None => l.parse().map(Overview::Level).map_err(|_| bad()),
        },
    }
}

type Failure = Box<dyn std::error::Error>;

/// An opened source: its resolution levels (full resolution first, then
/// overviews finest to coarsest), their index-space domains, and nodata.
struct Opened {
    levels: Vec<Box<dyn ChunkSource>>,
    domains: Vec<wxy_domain::Domain>,
    nodata: Option<f64>,
    /// The source and version the cache keeps this source's bytes under.
    cache_key: Option<(String, wxy_cache::Validator)>,
    /// A byte-reference table source: the store its chunks are read
    /// through, and the array's path in it.
    refs: Option<(std::sync::Arc<wxy_refs::RefsStore>, String)>,
}

async fn open(path: &Path, array: &str) -> Result<Opened, Failure> {
    open_cached(path, array, None, None).await
}

/// A byte-reference table (a directory holding the mdim-refs export,
/// `arrays.json` beside `refs_<array>.parquet`; a kerchunk Parquet store,
/// `.zmetadata` with no `.zgroup`; or an `s3://` prefix holding either):
/// read straight from the table, chunks fetched from their sources
/// (through `cache` when given).
fn is_refs_table(path: &Path) -> bool {
    path.to_str().is_some_and(|s| s.starts_with("s3://"))
        || path.join("arrays.json").is_file()
        || path.join(".zmetadata").is_file() && !path.join(".zgroup").is_file()
}

/// Open a source, its bytes read through `cache` when given (GeoTIFF
/// only: m05 pilot C1). Rows are kept under the file's URL and an etag of
/// its size and modification time.
async fn open_cached(
    path: &Path,
    array: &str,
    cache: Option<&std::sync::Arc<wxy_cache::Cache>>,
    remap: Option<&str>,
) -> Result<Opened, Failure> {
    if is_refs_table(path) {
        let arrays = wxy_refs::open_refs_at(&path.to_string_lossy(), remap).await?;
        let store = std::sync::Arc::new(wxy_refs::RefsStore::from_arrays(arrays, cache.cloned())?);
        let name = array.trim_start_matches('/');
        let ds = wxy_zarr::open(store.clone(), name).await?;
        let mut c = ds.collection;
        // chunks know their stored ranges from the table, so a plain
        // --dry-run reports the bytes a run reads
        let level = wxy_refs::RefsSource::new(ds.source, store.clone(), name);
        return Ok(Opened {
            levels: vec![Box::new(level)],
            nodata: c.fields[0].values.nodata,
            domains: vec![c.domains.swap_remove(0)],
            cache_key: None,
            refs: Some((store, name.to_string())),
        });
    }
    // a Zarr hierarchy by URL (such as a Copernicus Marine ARCO store),
    // read by GETs of its keys
    if let Some(url) = path.to_str().filter(|s| wxy_zarr::is_zarr_url(s)) {
        if cache.is_some() {
            return Err("--cache reads GeoTIFF sources only, for now".into());
        }
        let ds = wxy_zarr::open_url(url, array).await?;
        let mut c = ds.collection;
        return Ok(Opened {
            levels: vec![Box::new(ds.source)],
            nodata: c.fields[0].values.nodata,
            domains: vec![c.domains.swap_remove(0)],
            cache_key: None,
            refs: None,
        });
    }
    let url = path.to_str().filter(|s| wxy_tiff::is_url(s));
    if let Some(url) = url {
        // read by range requests; the cache validates rows by the etag
        let reader = wxy_tiff::url_reader(url)?;
        let (reader, cache_key) = match cache {
            Some(cache) => {
                let validator = match wxy_tiff::url_etag(url).await? {
                    Some(e) => wxy_cache::Validator::Etag(e),
                    None => wxy_cache::Validator::None,
                };
                let r = cache.reader(reader, url, url, validator.clone());
                (r, Some((url.to_string(), validator)))
            }
            None => (reader, None),
        };
        let ds = wxy_tiff::open(reader).await?;
        let c = ds.collection;
        return Ok(Opened {
            levels: ds
                .levels
                .into_iter()
                .map(|l| Box::new(l) as Box<dyn ChunkSource>)
                .collect(),
            nodata: c.fields[0].values.nodata,
            domains: c.domains,
            cache_key,
            refs: None,
        });
    }
    if let Some(cache) = cache {
        if path.is_dir() {
            return Err("--cache reads GeoTIFF sources only, for now".into());
        }
        let full = std::fs::canonicalize(path)?;
        let meta = std::fs::metadata(&full)?;
        let mtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        // a bare file is its own source, keyed by its URL
        let url = format!("file://{}", full.display());
        let validator = wxy_cache::Validator::SizeMtime(format!("{}-{mtime}", meta.len()));
        let reader = cache.reader(
            wxy_tiff::path_reader(&full)?,
            url.clone(),
            url.clone(),
            validator.clone(),
        );
        let ds = wxy_tiff::open(reader).await?;
        let c = ds.collection;
        return Ok(Opened {
            levels: ds
                .levels
                .into_iter()
                .map(|l| Box::new(l) as Box<dyn ChunkSource>)
                .collect(),
            nodata: c.fields[0].values.nodata,
            domains: c.domains,
            cache_key: Some((url, validator)),
            refs: None,
        });
    }
    if path.is_dir() {
        let ds = wxy_zarr::open_path(path, array).await?;
        let mut c = ds.collection;
        Ok(Opened {
            levels: vec![Box::new(ds.source)],
            nodata: c.fields[0].values.nodata,
            domains: vec![c.domains.swap_remove(0)],
            cache_key: None,
            refs: None,
        })
    } else {
        let ds = wxy_tiff::open_path(path).await?;
        let c = ds.collection;
        Ok(Opened {
            levels: ds
                .levels
                .into_iter()
                .map(|l| Box::new(l) as Box<dyn ChunkSource>)
                .collect(),
            nodata: c.fields[0].values.nodata,
            domains: c.domains,
            cache_key: None,
            refs: None,
        })
    }
}

/// Choose the CF cell bounds of a curvilinear source as its placement.
/// Give every spatial mapping of `domains` the CRS `def`.
fn set_crs(domains: &mut [wxy_domain::Domain], def: &str) {
    for d in domains {
        let n = d.dims.len();
        for m in &mut d.mappings {
            if n >= 2 && m.dims.iter().all(|&i| i + 2 >= n) {
                m.frame = wxy_domain::Frame::Crs(def.to_string());
            }
        }
    }
}

fn use_bounds(d: &mut wxy_domain::Domain) -> Result<(), Failure> {
    let k = d
        .mappings
        .iter()
        .position(|m| {
            m.cell == wxy_domain::CellConvention::Edge
                && matches!(m.positions, wxy_domain::Positions::Curvilinear(_))
        })
        .ok_or("--bounds: the source has no CF cell bounds")?;
    d.set_primary(k);
    Ok(())
}

async fn points(p: Points) -> Result<(), Failure> {
    use std::io::{BufRead, Write};
    wxy_warp::check_crs(&p.crs)?;
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        let mut f = line.split(',').map(str::trim);
        match (
            f.next().map(str::parse::<f64>),
            f.next().map(str::parse::<f64>),
        ) {
            (Some(Ok(a)), Some(Ok(b))) => {
                x.push(a);
                y.push(b);
            }
            // a header line, or blank
            _ if i == 0 || line.trim().is_empty() => {}
            _ => return Err(format!("line {}: expected x,y: {line:?}", i + 1).into()),
        }
    }
    let mut src = open(&p.source, &p.source_array).await?;
    if p.bounds {
        use_bounds(&mut src.domains[0])?;
    }
    let (level, domain) = (&*src.levels[0], &src.domains[0]);
    let options = wxy_warp::PointOptions {
        method: match p.resampling {
            PointResampling::Near => wxy_warp::PointMethod::Nearest,
            PointResampling::Bilinear => wxy_warp::PointMethod::Bilinear,
            PointResampling::Cubic => wxy_warp::PointMethod::Cubic,
            PointResampling::Cubicspline => wxy_warp::PointMethod::CubicSpline,
        },
        wrap_globe: !p.no_wrap,
    };
    let plan = wxy_warp::plan_points(domain, &level.grid().chunk, &p.crs, &x, &y, &options)?;
    if p.dry_run {
        return print_plan(plan.explain(level, &options), &p.source, 0);
    }
    let got = wxy_warp::extract_points(level, &plan, src.nodata).await?;
    let values = got.values.to_f64();
    let lead = got.leading.len();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut header = vec!["x".to_string(), "y".to_string()];
    header.extend(domain.dims[..lead].iter().map(|d| d.name.clone()));
    header.push("value".into());
    writeln!(out, "{}", header.join(","))?;
    let n = x.len();
    let n_lead: u64 = got.leading.iter().product();
    for i in 0..n {
        for l in 0..n_lead as usize {
            let mut idx = vec![0u64; lead];
            let mut rem = l as u64;
            for d in (0..lead).rev() {
                idx[d] = rem % got.leading[d];
                rem /= got.leading[d];
            }
            let mut row = vec![x[i].to_string(), y[i].to_string()];
            row.extend(idx.iter().map(u64::to_string));
            let v = values[l * n + i];
            row.push(if got.found[i] && !v.is_nan() {
                v.to_string()
            } else {
                String::new()
            });
            writeln!(out, "{}", row.join(","))?;
        }
    }
    Ok(())
}

/// Rings of `[x, y]`, exterior first.
type Polygon = Vec<Vec<[f64; 2]>>;

/// A feature's id and polygons.
type Feature = (String, Vec<Polygon>);

/// Polygons (rings of `[x, y]`) of each GeoJSON feature, and its id.
fn geojson_polygons(v: &serde_json::Value) -> Result<Vec<Feature>, Failure> {
    let ring = |r: &serde_json::Value| -> Result<Vec<[f64; 2]>, Failure> {
        r.as_array()
            .ok_or("GeoJSON ring is not an array")?
            .iter()
            .map(|p| {
                match (
                    p.get(0).and_then(|v| v.as_f64()),
                    p.get(1).and_then(|v| v.as_f64()),
                ) {
                    (Some(x), Some(y)) => Ok([x, y]),
                    _ => Err("GeoJSON position is not [x, y]".into()),
                }
            })
            .collect()
    };
    let polygon = |c: &serde_json::Value| -> Result<Polygon, Failure> {
        c.as_array()
            .ok_or("GeoJSON polygon is not an array of rings")?
            .iter()
            .map(ring)
            .collect()
    };
    let geometry = |g: &serde_json::Value| -> Result<Vec<Polygon>, Failure> {
        let c = &g["coordinates"];
        match g["type"].as_str() {
            Some("Polygon") => Ok(vec![polygon(c)?]),
            Some("MultiPolygon") => c
                .as_array()
                .ok_or("GeoJSON MultiPolygon is not an array")?
                .iter()
                .map(polygon)
                .collect(),
            other => {
                Err(format!("GeoJSON geometry {other:?}: Polygon or MultiPolygon only").into())
            }
        }
    };
    let feature = |i: usize, f: &serde_json::Value| -> Result<Feature, Failure> {
        let id = match &f["id"] {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => i.to_string(),
        };
        Ok((id, geometry(&f["geometry"])?))
    };
    match v["type"].as_str() {
        Some("FeatureCollection") => v["features"]
            .as_array()
            .ok_or("GeoJSON features is not an array")?
            .iter()
            .enumerate()
            .map(|(i, f)| feature(i, f))
            .collect(),
        Some("Feature") => Ok(vec![feature(0, v)?]),
        _ => Ok(vec![("0".into(), geometry(v)?)]),
    }
}

async fn zonal(z: Zonal) -> Result<(), Failure> {
    use std::io::Write;
    wxy_warp::check_crs(&z.crs)?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&z.polygons)?)?;
    let features = geojson_polygons(&json)?;
    let mut src = open(&z.source, &z.source_array).await?;
    if z.bounds {
        use_bounds(&mut src.domains[0])?;
    }
    let (level, domain) = (&*src.levels[0], &src.domains[0]);

    // each feature's cells as row spans, grouped by chunk; every chunk
    // fetched once and summarised for each feature over it
    let polys: Vec<Vec<wxy_warp::Rings>> = features.iter().map(|f| f.1.clone()).collect();
    let cells = if z.coverage {
        wxy_warp::ZoneCells::Coverage
    } else if z.all_touched {
        wxy_warp::ZoneCells::AllTouched
    } else {
        wxy_warp::ZoneCells::Centre
    };
    let plan = wxy_warp::plan_zones(domain, &level.grid().chunk, &z.crs, &polys, cells)?;
    if z.dry_run {
        return print_plan(plan.explain(level), &z.source, 0);
    }
    let stats = wxy_warp::zonal_stats(level, &plan, src.nodata).await?;

    let leading = plan.leading().to_vec();
    let lead = leading.len();
    let n_lead = leading.iter().product::<u64>() as usize;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut header = vec!["feature".to_string()];
    header.extend(domain.dims[..lead].iter().map(|d| d.name.clone()));
    header.extend(["cells", "count", "sum", "mean", "min", "max"].map(String::from));
    writeln!(out, "{}", header.join(","))?;
    for (k, (id, _)) in features.iter().enumerate() {
        for l in 0..n_lead {
            let st = &stats[k * n_lead + l];
            let mut idx = vec![0u64; lead];
            let mut rem = l as u64;
            for d in (0..lead).rev() {
                idx[d] = rem % leading[d];
                rem /= leading[d];
            }
            let mut row = vec![id.clone()];
            row.extend(idx.iter().map(u64::to_string));
            row.push(st.cells.to_string());
            row.push(st.count.to_string());
            match st.mean() {
                Some(mean) => row.extend([st.sum, mean, st.min, st.max].map(|v| v.to_string())),
                None => row.extend(["", "", "", ""].map(String::from)),
            }
            writeln!(out, "{}", row.join(","))?;
        }
    }
    Ok(())
}

/// How many of a plan's fetches `cache` holds, by the byte ranges each
/// chunk is stored in.
fn cache_summary(
    cache: &wxy_cache::Cache,
    source: &str,
    validator: &wxy_cache::Validator,
    level: &dyn ChunkSource,
    e: &wxy_warp::Explain,
) -> wxy_warp::CacheSummary {
    let mut s = wxy_warp::CacheSummary {
        dir: cache.dir().display().to_string(),
        held: 0,
        held_bytes: 0,
        missing: 0,
        missing_bytes: 0,
    };
    for k in &e.fetch.keys {
        let ranges = level
            .stored_ranges(&wxy_source::ChunkKey(k.clone()))
            .unwrap_or_default();
        let bytes: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        if !ranges.is_empty()
            && ranges
                .iter()
                .all(|r| cache.contains(source, r.clone(), validator))
        {
            s.held += 1;
            s.held_bytes += bytes;
        } else {
            s.missing += 1;
            s.missing_bytes += bytes;
        }
    }
    s
}

/// [`cache_summary`] for a byte-reference table source, by the range the
/// table gives each chunk.
async fn refs_cache_summary(
    cache: &wxy_cache::Cache,
    store: &wxy_refs::RefsStore,
    name: &str,
    e: &wxy_warp::Explain,
) -> Result<wxy_warp::CacheSummary, Failure> {
    let mut s = wxy_warp::CacheSummary {
        dir: cache.dir().display().to_string(),
        held: 0,
        held_bytes: 0,
        missing: 0,
        missing_bytes: 0,
    };
    for k in &e.fetch.keys {
        // a chunk the table does not reference reads as fill: no fetch
        if let Some((held, bytes)) = store.cached(&wxy_refs::chunk_key(name, k)).await? {
            if held {
                s.held += 1;
                s.held_bytes += bytes;
            } else {
                s.missing += 1;
                s.missing_bytes += bytes;
            }
        }
    }
    Ok(s)
}

/// A plan as JSON on stdout, with where its source came from.
fn print_plan(mut e: wxy_warp::Explain, source: &Path, level: usize) -> Result<(), Failure> {
    e.source.path = Some(source.display().to_string());
    e.source.level = Some(level);
    println!("{}", serde_json::to_string_pretty(&e)?);
    Ok(())
}

async fn warp(w: Warp) -> Result<(), Failure> {
    let existing = w
        .output
        .join(w.array.trim_start_matches('/'))
        .join("zarr.json");
    if existing.exists() && !w.overwrite && !w.dry_run {
        return Err(format!("{} exists (use --overwrite)", existing.display()).into());
    }
    // Check the CRS before reading anything: the warp must understand it
    // and the GeoZarr writer must be able to record it.
    wxy_warp::check_crs(&w.crs)?;
    if wxy_zarr::write::Proj::from_definition(&w.crs).is_none() {
        return Err(format!(
            "--crs {:?} cannot be recorded as GeoZarr proj: (use EPSG:NNNN)",
            w.crs
        )
        .into());
    }
    let cache = w.cache.as_ref().map(wxy_cache::Cache::open).transpose()?;
    let mut src = open_cached(
        &w.source,
        &w.source_array,
        cache.as_ref(),
        w.remap.as_deref(),
    )
    .await?;
    if w.bounds {
        use_bounds(&mut src.domains[0])?;
    }
    if let Some(c) = &w.source_crs {
        wxy_warp::check_crs(c)?;
        set_crs(&mut src.domains, c);
    }
    let (e, s) = (&w.extent, &w.size);
    if e[0] >= e[2] || e[1] >= e[3] {
        return Err("--extent must be xmin ymin xmax ymax with min < max".into());
    }
    if s[0] == 0 || s[1] == 0 {
        return Err("--size must be positive".into());
    }
    let dst = GridSpec::from_extent(&w.crs, [e[0], e[2], e[1], e[3]], [s[0], s[1]]);
    if w.kernel_scale.as_ref().is_some_and(|k| {
        k.iter()
            .any(|v| v.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
    }) {
        return Err("--kernel-scale must be positive".into());
    }
    if w.exact_footprint == Some(0) {
        return Err("--exact-footprint must be at least 1".into());
    }
    let opts = WarpOptions {
        resampling: w.resampling.into(),
        footprint: match w.exact_footprint {
            Some(densify) => wxy_warp::Footprint::Exact { densify },
            None => wxy_warp::Footprint::Box,
        },
        mode_ties: w.mode_ties.into(),
        kernel_scale: w.kernel_scale.as_ref().map(|k| [k[0], k[1]]),
        error_threshold: w.error_threshold,
        nodata: w.nodata,
        wrap_globe: !w.no_wrap,
        chunked: !w.plain,
        overview: w.overview,
        memory_limit: w.wm * 1024.0 * 1024.0,
    };
    let widths: Vec<u64> = src.domains[1..]
        .iter()
        .map(|d| *d.shape().last().unwrap_or(&0))
        .collect();
    let k = wxy_warp::choose_overview(&src.domains[0], &widths, &dst, &opts)?.map_or(0, |k| k + 1);
    let (level, domain) = (&*src.levels[k], &src.domains[k]);

    // A vector field: the second component, on the same grid, and the
    // rotation from the source's frame to the target's axes.
    let vector = match (&w.v_array, &w.v_source) {
        (None, None) => None,
        (va, vs) => {
            let frame = w.frame.expect("clap requires --frame");
            let (path, array) = match (va, vs) {
                (Some(a), _) => (&w.source, a.as_str()),
                (None, Some(p)) => (p, w.source_array.as_str()),
                (None, None) => unreachable!(),
            };
            let mut v = open_cached(path, array, cache.as_ref(), w.remap.as_deref()).await?;
            if w.bounds {
                use_bounds(&mut v.domains[0])?;
            }
            if let Some(c) = &w.source_crs {
                set_crs(&mut v.domains, c);
            }
            if v.levels.len() <= k || v.domains[k].shape() != domain.shape() {
                return Err("the second component must be on the same grid as the first".into());
            }
            let same_nodata = match (v.nodata, src.nodata) {
                (Some(a), Some(b)) => a == b || (a.is_nan() && b.is_nan()),
                (a, b) => a.is_none() && b.is_none(),
            };
            if v.levels[k].dtype() != level.dtype() || !same_nodata {
                return Err("the two components must share a data type and nodata".into());
            }
            let x = domain.dims.len().saturating_sub(1);
            let curvilinear = domain
                .primary_for(x)
                .is_some_and(|m| matches!(m.positions, wxy_domain::Positions::Curvilinear(_)));
            if curvilinear && matches!(frame, VecFrame::Grid) {
                return Err(
                    "grid-relative components on a curvilinear grid need the grid's own \
                            angle (such as ROMS `angle`), which wxy does not read yet; \
                            east/north components work"
                        .into(),
                );
            }
            let grid = wxy_warp::SourceGrid::from_domain(domain)?;
            let rotation = wxy_warp::Rotation::new(&grid.crs, frame.into(), &dst, None)?;
            let name = w
                .v_output
                .clone()
                .or_else(|| w.v_array.clone())
                .unwrap_or_else(|| "/v".into());
            if name.trim_matches('/') == w.array.trim_matches('/') {
                return Err("--v-output must differ from --array".into());
            }
            Some((v, rotation, name))
        }
    };

    // One plan for every slice of the leading dims; the slices stream
    // through in batches of whole source chunks, each written as it is
    // warped.
    let plan = WarpPlan::new(domain, level.dtype(), &dst, &opts, src.nodata)?;
    if w.dry_run {
        let mut e = plan.explain(level, wxy_warp::BATCH_BYTES);
        if let (Some(cache), Some((source, validator))) = (&cache, &src.cache_key) {
            e.fetch.cache = Some(cache_summary(cache, source, validator, level, &e));
        }
        if let (Some(cache), Some((store, name))) = (&cache, &src.refs) {
            e.fetch.cache = Some(refs_cache_summary(cache, store, name, &e).await?);
        }
        return print_plan(e, &w.source, k);
    }
    let mut shape = plan.leading().to_vec();
    shape.extend([s[1] as u64, s[0] as u64]);
    let mut grid = wxy_zarr::GridArray::new(shape, dst.geotransform);
    let lead = plan.leading().len();
    grid.dims[..lead].clone_from_slice(
        &domain.dims[..lead]
            .iter()
            .map(|d| d.name.clone())
            .collect::<Vec<_>>(),
    );
    grid.crs = Some(w.crs);
    grid.nodata = w.nodata.or(src.nodata);
    let out = wxy_zarr::create_path(&w.output, &w.array, level.dtype(), &grid).await?;
    let v_out = match &vector {
        Some((_, _, name)) => {
            Some(wxy_zarr::create_path(&w.output, name, level.dtype(), &grid).await?)
        }
        None => None,
    };
    // the two components fetched in batches of half the size
    let batch_bytes = wxy_warp::BATCH_BYTES / if vector.is_some() { 2 } else { 1 };
    for batch in plan.batches(&level.grid().chunk, batch_bytes) {
        let mut buf = plan.warp_slices(level, &batch).await?;
        if let (Some((v, rotation, _)), Some(v_out)) = (&vector, &v_out) {
            let mut vbuf = plan.warp_slices(&*v.levels[k], &batch).await?;
            rotation.apply(&mut buf.values, &mut vbuf.values, grid.nodata)?;
            v_out.write_window(&vbuf.window, &vbuf.values).await?;
        }
        out.write_window(&buf.window, &buf.values).await?;
    }
    if let (Some(cache), Some((store, _))) = (&cache, &src.refs) {
        cache.flush()?;
        let s = store.stats();
        eprintln!(
            "cache: {} reads held ({} bytes), {} from the source ({} bytes)",
            s.hits, s.hit_bytes, s.misses, s.miss_bytes
        );
    } else if let Some(cache) = &cache {
        cache.flush()?;
        let s = cache.stats();
        eprintln!(
            "cache: {} reads held ({} bytes), {} from the source ({} bytes)",
            s.hits, s.hit_bytes, s.misses, s.miss_bytes
        );
    }
    if w.source.is_dir() {
        copy_leading_coordinates(&w.source, &w.source_array, &w.output, &w.array, domain)?;
    }
    if let Some((_, rotation, name)) = &vector {
        let [ncol, nrow] = rotation.size();
        let worst = (0..nrow)
            .flat_map(|r| (0..ncol).map(move |c| (c, r)))
            .map(|(c, r)| rotation.angle(c, r).abs())
            .filter(|a| a.is_finite())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "vectors: {} and {name} turned from the source's {} frame to the target grid's axes \
             (largest turn {worst:.1} degrees)",
            w.array,
            w.frame
                .map_or("", |f| wxy_warp::VectorFrame::from(f).name())
        );
    }
    Ok(())
}

/// Copy the 1D coordinate arrays of the leading dims (time, depth) from a
/// Zarr source to the output, beside the warped array, byte for byte (its
/// codecs and attributes, such as CF time units, kept). An array of that
/// name already in the output is left alone.
fn copy_leading_coordinates(
    source: &Path,
    source_array: &str,
    output: &Path,
    array: &str,
    domain: &wxy_domain::Domain,
) -> Result<(), Failure> {
    let parent = |root: &Path, a: &str| {
        let a = a.trim_matches('/');
        match a.rsplit_once('/') {
            Some((p, _)) => root.join(p),
            None => root.to_path_buf(),
        }
    };
    let (from, to) = (parent(source, source_array), parent(output, array));
    let lead = domain.dims.len().saturating_sub(2);
    for dim in &domain.dims[..lead] {
        let (src, dst) = (from.join(&dim.name), to.join(&dim.name));
        let Ok(meta) = std::fs::read(src.join("zarr.json")) else {
            continue;
        };
        let meta: serde_json::Value = serde_json::from_slice(&meta)?;
        if meta["shape"] != serde_json::json!([dim.size]) || dst.exists() {
            continue;
        }
        copy_dir(&src, &dst)?;
    }
    Ok(())
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let t = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_dir(&e.path(), &t)?;
        } else {
            std::fs::copy(e.path(), t)?;
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Warp(w) => warp(w).await,
        Command::Points(p) => points(p).await,
        Command::Zonal(z) => zonal(z).await,
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wxy: {e}");
            ExitCode::FAILURE
        }
    }
}
