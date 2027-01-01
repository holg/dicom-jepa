//! `dicom-jepa fetch`: series from the NCI Imaging Data Commons.
//!
//! The IDC index (one Parquet file, from the `idc-index-data` releases) names
//! every series and the folder of the public bucket that holds it. This picks
//! series from one collection, one per patient, and downloads their files
//! over anonymous HTTPS. The only network access in this crate is here.

use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use parquet::schema::types::Type;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const USAGE: &str = "usage:
  dicom-jepa fetch <collection> [--count N] [--modality M] [--min-slices S] [--index idc_index.parquet]
                   [--out folder] [--jobs J] [--list]
                   [--description text] [--doi text] [--referenced-by folder] [--not-in folder]
  collection is an IDC collection_id, such as nsclc_radiomics; --list only prints what would be fetched;
  --description and --doi keep the series whose description or source DOI holds the text;
  --referenced-by keeps the series that the segmentations under folder (patient/series/files) were drawn on;
  --not-in leaves out the patients that have a folder under folder
  dicom-jepa fetch --survey [--index idc_index.parquet]
  the collections with chest CT and segmentations or structure sets for the same patients, one line per source";

const INDEX_URL: &str =
    "https://github.com/ImagingDataCommons/idc-index-data/releases/download/26.0.0/idc_index.parquet";
const AGENT: &str = "dicom-jepa";

/// One series of the index.
#[derive(Clone, Debug)]
struct Entry {
    patient: String,
    series: String,
    description: String,
    instances: i64,
    size_mb: f64,
    licence: String,
    doi: String,
    /// `s3://bucket/folder/*`
    url: String,
}

struct Options {
    collection: String,
    count: usize,
    modality: String,
    min_slices: i64,
    index: PathBuf,
    out: PathBuf,
    jobs: usize,
    list: bool,
    /// Only series whose description holds this text (case ignored).
    description: Option<String>,
    /// Only series whose source DOI holds this text (case ignored).
    doi: Option<String>,
    /// Only the series that the segmentations under this folder refer to.
    referenced_by: Option<PathBuf>,
    /// Patients with a folder under this one are left out.
    not_in: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        collection: String::new(),
        count: 100,
        modality: "CT".into(),
        min_slices: 32,
        index: "tmp/idc/idc_index.parquet".into(),
        out: "samples/idc".into(),
        jobs: 16,
        list: false,
        description: None,
        doi: None,
        referenced_by: None,
        not_in: None,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--list" {
            o.list = true;
            i += 1;
            continue;
        }
        if !flag.starts_with('-') {
            if !o.collection.is_empty() {
                return Err(format!("unexpected argument {flag}"));
            }
            o.collection = flag.to_string();
            i += 1;
            continue;
        }
        let value = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?;
        let positive = || {
            value
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= 1)
                .ok_or_else(|| format!("{flag} needs a positive integer"))
        };
        match flag {
            "--count" => o.count = positive()?,
            "--min-slices" => o.min_slices = positive()? as i64,
            "--jobs" => o.jobs = positive()?.min(64),
            "--modality" => o.modality = value.clone(),
            "--index" => o.index = value.into(),
            "--out" => o.out = value.into(),
            "--description" => o.description = Some(value.to_lowercase()),
            "--doi" => o.doi = Some(value.to_lowercase()),
            "--referenced-by" => o.referenced_by = Some(value.into()),
            "--not-in" => o.not_in = Some(value.into()),
            _ => return Err(format!("unknown option {flag}")),
        }
        i += 2;
    }
    if o.collection.is_empty() {
        return Err(USAGE.into());
    }
    Ok(o)
}

fn text(field: &Field) -> String {
    match field {
        Field::Str(s) => s.clone(),
        Field::Null => String::new(),
        other => other.to_string(),
    }
}

fn integer(field: &Field) -> i64 {
    match field {
        Field::Long(v) => *v,
        Field::Int(v) => *v as i64,
        Field::ULong(v) => *v as i64,
        Field::UInt(v) => *v as i64,
        _ => 0,
    }
}

fn real(field: &Field) -> f64 {
    match field {
        Field::Double(v) => *v,
        Field::Float(v) => *v as f64,
        other => integer(other) as f64,
    }
}

/// Every series of `collection` with `modality`, from the index file.
fn read_index(path: &Path, collection: &str, modality: &str) -> Result<Vec<Entry>, String> {
    const COLUMNS: [&str; 10] = [
        "collection_id",
        "PatientID",
        "SeriesInstanceUID",
        "SeriesDescription",
        "Modality",
        "instanceCount",
        "license_short_name",
        "source_DOI",
        "series_aws_url",
        "series_size_MB",
    ];
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = SerializedFileReader::new(file).map_err(|e| format!("{}: {e}", path.display()))?;
    let schema = reader.metadata().file_metadata().schema();
    let fields: Vec<_> = schema
        .get_fields()
        .iter()
        .filter(|f| COLUMNS.contains(&f.name()))
        .cloned()
        .collect();
    if fields.len() != COLUMNS.len() {
        return Err(format!("{}: not an IDC index (columns missing)", path.display()));
    }
    let projection = Type::group_type_builder(schema.name())
        .with_fields(fields)
        .build()
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in reader.get_row_iter(Some(projection)).map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        let mut entry = Entry {
            patient: String::new(),
            series: String::new(),
            description: String::new(),
            instances: 0,
            size_mb: 0.0,
            licence: String::new(),
            doi: String::new(),
            url: String::new(),
        };
        let mut matches = true;
        for (name, field) in row.get_column_iter() {
            match name.as_str() {
                "collection_id" => matches &= text(field) == collection,
                "Modality" => matches &= text(field) == modality,
                "PatientID" => entry.patient = text(field),
                "SeriesInstanceUID" => entry.series = text(field),
                "SeriesDescription" => entry.description = text(field),
                "instanceCount" => entry.instances = integer(field),
                "license_short_name" => entry.licence = text(field),
                "source_DOI" => entry.doi = text(field),
                "series_aws_url" => entry.url = text(field),
                "series_size_MB" => entry.size_mb = real(field),
                _ => {}
            }
            if !matches {
                break;
            }
        }
        if matches {
            out.push(entry);
        }
    }
    Ok(out)
}

/// One series per patient (the one with most slices), patients in order,
/// the first `count` of them.
fn choose(entries: Vec<Entry>, min_slices: i64, count: usize) -> Vec<Entry> {
    let mut by_patient: BTreeMap<String, Entry> = BTreeMap::new();
    for entry in entries {
        if entry.instances < min_slices || !safe(&entry.patient) || !safe(&entry.series) {
            continue;
        }
        match by_patient.get(&entry.patient) {
            Some(held) if (held.instances, &entry.series) >= (entry.instances, &held.series) => {}
            _ => {
                by_patient.insert(entry.patient.clone(), entry);
            }
        }
    }
    by_patient.into_values().take(count).collect()
}

/// The series that the segmentations under `folder` (patient/series/files)
/// name as the images they were drawn on.
fn referenced_series(folder: &Path) -> Result<std::collections::BTreeSet<String>, String> {
    use dicom_dictionary_std::tags;
    let list = |dir: &Path| -> Vec<PathBuf> {
        fs::read_dir(dir).map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default()
    };
    let mut out = std::collections::BTreeSet::new();
    for patient in list(folder) {
        for series in list(&patient) {
            for file in list(&series) {
                let Ok(obj) = dicom_object::OpenFileOptions::new().read_until(tags::PIXEL_DATA).open_file(&file) else { continue };
                let is_seg = obj.element(tags::MODALITY).ok().and_then(|e| e.to_str().ok().map(|s| s.trim() == "SEG")).unwrap_or(false);
                if !is_seg {
                    break;
                }
                for item in obj.element(tags::REFERENCED_SERIES_SEQUENCE).ok().and_then(|e| e.items()).unwrap_or(&[]) {
                    if let Some(uid) = item.element(tags::SERIES_INSTANCE_UID).ok().and_then(|e| e.to_str().ok()) {
                        out.insert(uid.trim_matches(|c: char| c.is_whitespace() || c == char::from(0)).to_string());
                    }
                }
            }
        }
    }
    if out.is_empty() {
        return Err(format!("{}: no segmentation that names its series", folder.display()));
    }
    Ok(out)
}

/// A name that is safe as one path component.
fn safe(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

/// `s3://bucket/folder/*` as (bucket, folder).
fn bucket_folder(url: &str) -> Option<(&str, &str)> {
    let (bucket, rest) = url.strip_prefix("s3://")?.split_once('/')?;
    let folder = rest.trim_end_matches('*').trim_end_matches('/');
    (safe(bucket) && safe(folder)).then_some((bucket, folder))
}

fn between<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let start = xml.find(&format!("<{tag}>"))? + tag.len() + 2;
    let end = xml[start..].find(&format!("</{tag}>"))? + start;
    Some(&xml[start..end])
}

/// (key, size) of every object in one listing page, and the token of the
/// next page if there is one.
fn parse_listing(xml: &str) -> (Vec<(String, u64)>, Option<String>) {
    let mut objects = Vec::new();
    for part in xml.split("<Contents>").skip(1) {
        if let (Some(key), Some(size)) = (between(part, "Key"), between(part, "Size")) {
            if let Ok(size) = size.parse() {
                objects.push((key.to_string(), size));
            }
        }
    }
    let more = between(xml, "IsTruncated") == Some("true");
    let token = between(xml, "NextContinuationToken").filter(|_| more).map(str::to_string);
    (objects, token)
}

fn percent(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn list(agent: &ureq::Agent, bucket: &str, folder: &str) -> Result<Vec<(String, u64)>, String> {
    let mut objects = Vec::new();
    let mut token: Option<String> = None;
    loop {
        let mut url = format!("https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={folder}/");
        if let Some(token) = &token {
            url.push_str(&format!("&continuation-token={}", percent(token)));
        }
        let xml = agent
            .get(&url)
            .header("User-Agent", AGENT)
            .call()
            .map_err(|e| format!("listing {folder}: {e}"))?
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("listing {folder}: {e}"))?;
        let (page, next) = parse_listing(&xml);
        objects.extend(page);
        token = next;
        if token.is_none() {
            return Ok(objects);
        }
    }
}

/// Download one object to `target` unless a file of that size is there.
fn download(agent: &ureq::Agent, bucket: &str, key: &str, size: u64, target: &Path) -> Result<bool, String> {
    if fs::metadata(target).map(|m| m.len() == size).unwrap_or(false) {
        return Ok(false);
    }
    let part = target.with_extension("part");
    let url = format!("https://{bucket}.s3.amazonaws.com/{key}");
    let mut last = String::new();
    for attempt in 0..4 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(500 << attempt));
        }
        let result = (|| -> Result<u64, String> {
            let response = agent.get(&url).header("User-Agent", AGENT).call().map_err(|e| e.to_string())?;
            let mut file = File::create(&part).map_err(|e| e.to_string())?;
            let written = io::copy(&mut response.into_body().into_reader(), &mut file).map_err(|e| e.to_string())?;
            file.flush().map_err(|e| e.to_string())?;
            Ok(written)
        })();
        match result {
            Ok(written) if written == size => {
                fs::rename(&part, target).map_err(|e| e.to_string())?;
                return Ok(true);
            }
            Ok(written) => last = format!("{written} of {size} bytes"),
            Err(e) => last = e,
        }
    }
    let _ = fs::remove_file(&part);
    Err(format!("{key}: {last}"))
}

/// `fetch --survey`: which collections hold chest CT together with
/// segmentations or structure sets for the same patients. One line per
/// collection, kind of annotation, source DOI and licence. Prints only;
/// who drew the annotations is not in the index and has to be read at the
/// DOI.
fn survey(path: &Path) -> Result<(), String> {
    use std::collections::BTreeSet;
    const COLUMNS: [&str; 6] = ["collection_id", "PatientID", "Modality", "BodyPartExamined", "license_short_name", "source_DOI"];
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = SerializedFileReader::new(file).map_err(|e| format!("{}: {e}", path.display()))?;
    let schema = reader.metadata().file_metadata().schema();
    let fields: Vec<_> = schema.get_fields().iter().filter(|f| COLUMNS.contains(&f.name())).cloned().collect();
    if fields.len() != COLUMNS.len() {
        return Err(format!("{}: not an IDC index (columns missing)", path.display()));
    }
    let projection = Type::group_type_builder(schema.name()).with_fields(fields).build().map_err(|e| e.to_string())?;
    let mut chest: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut drawn: BTreeMap<(String, String, String, String), (usize, BTreeSet<String>)> = BTreeMap::new();
    for row in reader.get_row_iter(Some(projection)).map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        let mut v: BTreeMap<&str, String> = BTreeMap::new();
        for (name, field) in row.get_column_iter() {
            if let Some(key) = COLUMNS.iter().find(|c| *c == name) {
                v.insert(key, text(field));
            }
        }
        let get = |k: &str| v.get(k).cloned().unwrap_or_default();
        let part = get("BodyPartExamined").to_uppercase();
        match get("Modality").as_str() {
            "CT" if ["LUNG", "CHEST", "THORAX"].iter().any(|p| part.contains(p)) => {
                chest.entry(get("collection_id")).or_default().insert(get("PatientID"));
            }
            kind @ ("SEG" | "RTSTRUCT") => {
                let entry = drawn.entry((get("collection_id"), kind.to_string(), get("source_DOI"), get("license_short_name"))).or_default();
                entry.0 += 1;
                entry.1.insert(get("PatientID"));
            }
            _ => {}
        }
    }
    println!("collection\tkind\tseries\tpatients\tof them with chest CT\tchest CT patients\tlicence\tDOI");
    for ((collection, kind, doi, licence), (series, patients)) in &drawn {
        let Some(ct) = chest.get(collection) else { continue };
        let both = patients.intersection(ct).count();
        if both > 0 {
            println!("{collection}\t{kind}\t{series}\t{}\t{both}\t{}\t{licence}\t{doi}", patients.len(), ct.len());
        }
    }
    Ok(())
}

pub fn fetch_command(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--survey") {
        let at = args.iter().position(|a| a == "--index").and_then(|i| args.get(i + 1));
        return survey(Path::new(at.map_or("tmp/idc/idc_index.parquet", |s| s.as_str())));
    }
    let o = parse(args)?;
    if !o.index.exists() {
        return Err(format!(
            "{} is missing; download it first:\n  curl -fL --create-dirs -o {} {INDEX_URL}",
            o.index.display(),
            o.index.display()
        ));
    }
    if !safe(&o.collection) || !safe(&o.modality) {
        return Err(format!("{}: not a collection id", o.collection));
    }
    let mut all = read_index(&o.index, &o.collection, &o.modality)?;
    if let Some(text) = &o.description {
        all.retain(|e| e.description.to_lowercase().contains(text));
    }
    if let Some(text) = &o.doi {
        all.retain(|e| e.doi.to_lowercase().contains(text));
    }
    if let Some(folder) = &o.referenced_by {
        let wanted = referenced_series(folder)?;
        all.retain(|e| wanted.contains(&e.series));
    }
    if let Some(folder) = &o.not_in {
        let before = all.len();
        all.retain(|e| !folder.join(&e.patient).is_dir());
        println!("left out: {} series of patients with a folder under {}", before - all.len(), folder.display());
    }
    if o.list {
        let mut kinds: BTreeMap<(String, String, String), (usize, std::collections::BTreeSet<String>)> = BTreeMap::new();
        for e in &all {
            let kind = kinds.entry((e.description.clone(), e.licence.clone(), e.doi.clone())).or_default();
            kind.0 += 1;
            kind.1.insert(e.patient.clone());
        }
        for ((description, licence, doi), (series, patients)) in &kinds {
            println!("kind: {series} series of {} patients: \"{description}\", {licence}, DOI {doi}", patients.len());
        }
    }
    if all.is_empty() {
        return Err(format!("no {} series in collection {}", o.modality, o.collection));
    }
    let patients: std::collections::BTreeSet<&str> = all.iter().map(|e| e.patient.as_str()).collect();
    let (total_series, total_patients) = (all.len(), patients.len());
    let chosen = choose(all, o.min_slices, o.count);
    let instances: i64 = chosen.iter().map(|e| e.instances).sum();
    let megabytes: f64 = chosen.iter().map(|e| e.size_mb).sum();
    println!(
        "{}: {total_series} {} series of {total_patients} patients in the index",
        o.collection, o.modality
    );
    println!(
        "chosen: {} series, one per patient, {} to {}: {instances} files, {megabytes:.0} MB",
        chosen.len(),
        chosen.first().map(|e| e.patient.as_str()).unwrap_or("-"),
        chosen.last().map(|e| e.patient.as_str()).unwrap_or("-"),
    );
    let mut licences: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for e in &chosen {
        *licences.entry((&e.licence, &e.doi)).or_default() += 1;
    }
    for ((licence, doi), n) in &licences {
        println!("licence: {licence}, DOI {doi} ({n} series)");
    }
    if o.list {
        for e in &chosen {
            println!("{}\t{}\t{}\t{:.1} MB\t{}", e.patient, e.series, e.instances, e.size_mb, e.description);
        }
        return Ok(());
    }

    let root = o.out.join(&o.collection);
    fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    let mut manifest = String::from("patient\tseries\tinstances\tsize_mb\tlicence\tdoi\tdescription\n");
    for e in &chosen {
        manifest.push_str(&format!(
            "{}\t{}\t{}\t{:.2}\t{}\t{}\t{}\n",
            e.patient, e.series, e.instances, e.size_mb, e.licence, e.doi, e.description
        ));
    }
    fs::write(root.join(format!("series-{}.tsv", o.modality.to_ascii_lowercase())), manifest).map_err(|e| e.to_string())?;

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(300)))
        .build()
        .into();
    let started = Instant::now();

    // Listing first, so the work queue is one flat list of files.
    let queue: Arc<Mutex<Vec<(String, String, u64, PathBuf)>>> = Arc::new(Mutex::new(Vec::new()));
    let failures: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let series_queue = Arc::new(Mutex::new(chosen.clone()));
    std::thread::scope(|scope| {
        for _ in 0..o.jobs {
            let (agent, series_queue, queue, failures, root) =
                (agent.clone(), series_queue.clone(), queue.clone(), failures.clone(), root.clone());
            scope.spawn(move || loop {
                let Some(entry) = series_queue.lock().unwrap().pop() else { break };
                let Some((bucket, folder)) = bucket_folder(&entry.url) else {
                    failures.lock().unwrap().push(format!("{}: odd url {}", entry.series, entry.url));
                    continue;
                };
                match list(&agent, bucket, folder) {
                    Ok(objects) => {
                        let dir = root.join(&entry.patient).join(&entry.series);
                        if let Err(e) = fs::create_dir_all(&dir) {
                            failures.lock().unwrap().push(format!("{}: {e}", dir.display()));
                            continue;
                        }
                        let mut queue = queue.lock().unwrap();
                        for (key, size) in objects {
                            let name = key.rsplit('/').next().unwrap_or_default();
                            if safe(name) {
                                queue.push((bucket.to_string(), key.clone(), size, dir.join(name)));
                            }
                        }
                    }
                    Err(e) => failures.lock().unwrap().push(e),
                }
            });
        }
    });
    let files = std::mem::take(&mut *queue.lock().unwrap());
    let bytes_total: u64 = files.iter().map(|f| f.2).sum();
    println!("listed {} files, {:.0} MB", files.len(), bytes_total as f64 / 1e6);

    let total = files.len();
    let work = Arc::new(Mutex::new(files));
    let (done, fetched, bytes) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0));
    std::thread::scope(|scope| {
        for _ in 0..o.jobs {
            let (agent, work, failures) = (agent.clone(), work.clone(), failures.clone());
            let (done, fetched, bytes) = (&done, &fetched, &bytes);
            scope.spawn(move || loop {
                let Some((bucket, key, size, target)) = work.lock().unwrap().pop() else { break };
                match download(&agent, &bucket, &key, size, &target) {
                    Ok(new) => {
                        if new {
                            fetched.fetch_add(1, Ordering::Relaxed);
                            bytes.fetch_add(size, Ordering::Relaxed);
                        }
                    }
                    Err(e) => failures.lock().unwrap().push(e),
                }
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 1000 == 0 || n == total {
                    println!(
                        "  {n} / {total} files, {:.0} MB downloaded, {:.0} s",
                        bytes.load(Ordering::Relaxed) as f64 / 1e6,
                        started.elapsed().as_secs_f64()
                    );
                }
            });
        }
    });

    let failures = failures.lock().unwrap();
    println!(
        "{} downloaded, {} already present, {} failed, into {}",
        fetched.load(Ordering::Relaxed),
        total - fetched.load(Ordering::Relaxed) - failures.len().min(total),
        failures.len(),
        root.display()
    );
    for failure in failures.iter().take(10) {
        println!("  failed: {failure}");
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("{} file(s) or series failed; run again to retry", failures.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(patient: &str, series: &str, instances: i64) -> Entry {
        Entry {
            patient: patient.into(),
            series: series.into(),
            description: String::new(),
            instances,
            size_mb: 1.0,
            licence: String::new(),
            doi: String::new(),
            url: String::new(),
        }
    }

    #[test]
    fn one_series_per_patient_the_largest() {
        let chosen = choose(
            vec![entry("B", "1.2", 40), entry("A", "1.3", 50), entry("A", "1.4", 90), entry("C", "1.5", 5), entry("../x", "1.6", 90)],
            32,
            10,
        );
        let got: Vec<_> = chosen.iter().map(|e| (e.patient.as_str(), e.series.as_str())).collect();
        assert_eq!(got, [("A", "1.4"), ("B", "1.2")]);
    }

    #[test]
    fn listing_pages() {
        let xml = "<ListBucketResult><IsTruncated>true</IsTruncated><Contents><Key>f/a.dcm</Key><Size>12</Size></Contents>\
                   <Contents><Key>f/b.dcm</Key><Size>7</Size></Contents><NextContinuationToken>t+/=</NextContinuationToken></ListBucketResult>";
        let (objects, token) = parse_listing(xml);
        assert_eq!(objects, [("f/a.dcm".to_string(), 12), ("f/b.dcm".to_string(), 7)]);
        assert_eq!(token.as_deref(), Some("t+/="));
        assert_eq!(percent("t+/="), "t%2B%2F%3D");
        assert_eq!(bucket_folder("s3://idc-open-data/abc-1/*"), Some(("idc-open-data", "abc-1")));
        assert_eq!(bucket_folder("s3://idc-open-data/../*"), None);
    }
}
