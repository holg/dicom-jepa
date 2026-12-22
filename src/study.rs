//! A folder or zip of DICOM files as series, and each series as one or more
//! stacks that can become a volume.
//!
//! Headers are read once and everything the geometry checks need is kept per
//! slice, so describing a study costs no second pass. Pixel data is decoded
//! only when a stack is loaded.
//!
//! A series is not always one volume. A contrast study often stores several
//! passes over the same anatomy under one Series Instance UID; they share
//! slice positions and differ in Acquisition Number. [`Series::stacks`]
//! separates them, because stacking them by position would interleave two
//! different points in time.

use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::{DefaultDicomObject, OpenFileOptions};
use dicom_pixeldata::{ConvertOptions, ModalityLutOption, PixelDecoder, VoiLutOption};
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

/// Where a slice's bytes are.
#[derive(Debug, Clone)]
enum Source {
    File(PathBuf),
    Zip { archive: usize, index: usize },
}

/// One image instance, header only.
#[derive(Debug, Clone)]
pub struct Slice {
    /// Path, or `archive.zip/entry`.
    pub name: String,
    source: Source,
    pub instance_number: Option<i32>,
    pub acquisition_number: Option<i32>,
    /// Image Position (Patient) projected on the slice normal, in mm.
    pub position: Option<f64>,
    /// Image Orientation (Patient): row direction, then column direction.
    pub orientation: Option<[f64; 6]>,
    /// Pixel Spacing as (row, column) mm.
    pub spacing: Option<(f32, f32)>,
    pub thickness: Option<f32>,
    /// Rescale (slope, intercept).
    pub rescale: (f32, f32),
}

#[derive(Debug, Clone)]
pub struct Series {
    pub uid: String,
    pub number: Option<i32>,
    pub description: String,
    pub modality: String,
    pub rows: usize,
    pub cols: usize,
    pub slices: Vec<Slice>,
}

/// Slices of one series that belong in one volume, ordered by position.
#[derive(Debug, Clone)]
pub struct Stack<'a> {
    pub series: &'a Series,
    /// Set when the series was split by Acquisition Number.
    pub acquisition: Option<i32>,
    pub slices: Vec<&'a Slice>,
}

#[derive(Debug, Default)]
pub struct Study {
    archives: Vec<Vec<u8>>,
    pub series: Vec<Series>,
    /// Files that are not image instances, with the reason.
    pub skipped: Vec<(String, String)>,
}

fn text(obj: &DefaultDicomObject, tag: Tag) -> Option<String> {
    let value = obj.get(tag)?.to_str().ok()?;
    let value = value.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    (!value.is_empty()).then(|| value.to_string())
}

fn floats(obj: &DefaultDicomObject, tag: Tag) -> Option<Vec<f64>> {
    text(obj, tag)?
        .split('\\')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect()
}

fn int(obj: &DefaultDicomObject, tag: Tag) -> Option<i32> {
    let e = obj.get(tag)?;
    e.to_int::<i32>()
        .ok()
        .or_else(|| e.to_str().ok()?.trim().parse().ok())
}

/// Is this a macOS resource fork or a similar non-data entry?
fn is_metadata_name(name: &str) -> bool {
    name.split(['/', '\\'])
        .any(|part| part == "__MACOSX" || part.starts_with("._") || part == ".DS_Store")
}

impl Study {
    /// Read every header under a folder (recursively) or inside a zip.
    pub fn open(path: &str) -> Result<Study, String> {
        let mut study = Study::default();
        let mut groups: BTreeMap<String, Series> = BTreeMap::new();
        let root = Path::new(path);
        if root.is_dir() {
            let mut stack = vec![root.to_path_buf()];
            let mut files = Vec::new();
            while let Some(dir) = stack.pop() {
                for entry in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
                    let p = entry.map_err(|e| e.to_string())?.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else {
                        files.push(p);
                    }
                }
            }
            files.sort();
            for p in files {
                let name = p.display().to_string();
                if is_metadata_name(&name) {
                    continue;
                }
                let header = OpenFileOptions::new()
                    .read_until(tags::PIXEL_DATA)
                    .open_file(&p)
                    .map_err(|e| e.to_string());
                study.record(name, Source::File(p), header, &mut groups);
            }
        } else {
            let bytes = std::fs::read(root).map_err(|e| format!("{path}: {e}"))?;
            if !bytes.starts_with(b"PK\x03\x04") {
                return Err(format!("{path}: neither a folder nor a zip"));
            }
            let mut zip = zip::ZipArchive::new(Cursor::new(bytes.as_slice()))
                .map_err(|e| format!("{path}: {e}"))?;
            for index in 0..zip.len() {
                let mut entry = zip.by_index(index).map_err(|e| format!("{path}: {e}"))?;
                if entry.is_dir() || is_metadata_name(entry.name()) {
                    continue;
                }
                let name = format!("{path}/{}", entry.name());
                let mut data = Vec::with_capacity(entry.size() as usize);
                entry
                    .read_to_end(&mut data)
                    .map_err(|e| format!("{name}: {e}"))?;
                let header = OpenFileOptions::new()
                    .read_until(tags::PIXEL_DATA)
                    .from_reader(Cursor::new(data))
                    .map_err(|e| e.to_string());
                study.record(name, Source::Zip { archive: 0, index }, header, &mut groups);
            }
            drop(zip);
            study.archives.push(bytes);
        }
        let mut series: Vec<Series> = groups.into_values().collect();
        series.sort_by(|a, b| a.number.cmp(&b.number).then_with(|| a.uid.cmp(&b.uid)));
        study.series = series;
        Ok(study)
    }

    fn record(
        &mut self,
        name: String,
        source: Source,
        header: Result<DefaultDicomObject, String>,
        groups: &mut BTreeMap<String, Series>,
    ) {
        let obj = match header {
            Ok(obj) => obj,
            Err(reason) => return self.skipped.push((name, reason)),
        };
        let (Some(rows), Some(cols)) = (int(&obj, tags::ROWS), int(&obj, tags::COLUMNS)) else {
            return self.skipped.push((name, "no image (Rows/Columns absent)".into()));
        };
        if int(&obj, tags::NUMBER_OF_FRAMES).unwrap_or(1) > 1 {
            return self.skipped.push((name, "multi-frame instance: not handled yet".into()));
        }
        let position = floats(&obj, tags::IMAGE_POSITION_PATIENT).filter(|p| p.len() == 3);
        let orientation: Option<[f64; 6]> =
            floats(&obj, tags::IMAGE_ORIENTATION_PATIENT).and_then(|o| o.try_into().ok());
        let position = position.map(|p| match orientation {
            Some(o) => {
                let n = normal(&o);
                p[0] * n[0] + p[1] * n[1] + p[2] * n[2]
            }
            None => p[2],
        });
        let spacing = floats(&obj, tags::PIXEL_SPACING)
            .filter(|s| !s.is_empty() && s.iter().all(|v| *v > 0.0))
            .map(|s| (s[0] as f32, s[s.len().min(2) - 1] as f32));
        let number = |tag| floats(&obj, tag).and_then(|v| v.first().copied()).map(|v| v as f32);
        let slice = Slice {
            name,
            source,
            instance_number: int(&obj, tags::INSTANCE_NUMBER),
            acquisition_number: int(&obj, tags::ACQUISITION_NUMBER),
            position,
            orientation,
            spacing,
            thickness: number(tags::SLICE_THICKNESS),
            rescale: (
                number(tags::RESCALE_SLOPE).unwrap_or(1.0),
                number(tags::RESCALE_INTERCEPT).unwrap_or(0.0),
            ),
        };
        let uid = text(&obj, tags::SERIES_INSTANCE_UID).unwrap_or_else(|| "(no series uid)".into());
        groups
            .entry(uid.clone())
            .or_insert_with(|| Series {
                uid,
                number: int(&obj, tags::SERIES_NUMBER),
                description: text(&obj, tags::SERIES_DESCRIPTION).unwrap_or_default(),
                modality: text(&obj, tags::MODALITY).unwrap_or_else(|| "?".into()),
                rows: rows as usize,
                cols: cols as usize,
                slices: Vec::new(),
            })
            .slices
            .push(slice);
    }

    /// One slice in modality units (HU for CT): stored values with Rescale
    /// Slope and Intercept applied, no window.
    pub fn decode(&self, slice: &Slice, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let name = &slice.name;
        let obj = match &slice.source {
            Source::File(p) => dicom_object::open_file(p).map_err(|e| format!("{name}: {e}"))?,
            Source::Zip { archive, index } => {
                let bytes = self.archives.get(*archive).ok_or("no such archive")?;
                let mut zip = zip::ZipArchive::new(Cursor::new(bytes.as_slice()))
                    .map_err(|e| format!("{name}: {e}"))?;
                let mut entry = zip.by_index(*index).map_err(|e| format!("{name}: {e}"))?;
                let mut data = Vec::with_capacity(entry.size() as usize);
                entry
                    .read_to_end(&mut data)
                    .map_err(|e| format!("{name}: {e}"))?;
                dicom_object::from_reader(Cursor::new(data)).map_err(|e| format!("{name}: {e}"))?
            }
        };
        let decoded = obj
            .decode_pixel_data_frame(0)
            .map_err(|e| format!("{name}: {e}"))?;
        if decoded.samples_per_pixel() != 1 {
            return Err(format!("{name}: colour image, not a volume slice"));
        }
        if decoded.rows() as usize != rows || decoded.columns() as usize != cols {
            return Err(format!(
                "{name}: {}x{} in a {cols}x{rows} series",
                decoded.columns(),
                decoded.rows()
            ));
        }
        // Raw stored values; the rescale below is the only transform.
        let options = ConvertOptions::new()
            .with_modality_lut(ModalityLutOption::None)
            .with_voi_lut(VoiLutOption::Identity);
        let mut values: Vec<f32> = decoded
            .to_vec_with_options(&options)
            .map_err(|e| format!("{name}: {e}"))?;
        if values.len() != rows * cols {
            return Err(format!("{name}: {} samples for {cols}x{rows}", values.len()));
        }
        let (slope, intercept) = slice.rescale;
        for v in &mut values {
            *v = *v * slope + intercept;
        }
        Ok(values)
    }
}

/// Slice normal: row direction x column direction.
pub fn normal(o: &[f64; 6]) -> [f64; 3] {
    [
        o[1] * o[5] - o[2] * o[4],
        o[2] * o[3] - o[0] * o[5],
        o[0] * o[4] - o[1] * o[3],
    ]
}

impl Series {
    pub fn label(&self) -> String {
        format!(
            "{}: {} {} ({})",
            self.number.map(|n| n.to_string()).unwrap_or_else(|| "?".into()),
            self.modality,
            self.description,
            self.slices.len()
        )
    }

    /// The series as stacks ordered by position. It is split by Acquisition
    /// Number when slice positions repeat and the acquisitions tell the
    /// repeats apart; otherwise it stays whole, and [`Geometry::problems`]
    /// reports whatever is wrong with it.
    pub fn stacks(&self) -> Vec<Stack<'_>> {
        let whole: Vec<&Slice> = self.slices.iter().collect();
        let mut groups: BTreeMap<Option<i32>, Vec<&Slice>> = BTreeMap::new();
        for s in &self.slices {
            groups.entry(s.acquisition_number).or_default().push(s);
        }
        let split = repeats(&whole) > 0
            && groups.len() > 1
            && groups.values().map(|g| repeats(g)).sum::<usize>() < repeats(&whole);
        let parts: Vec<(Option<i32>, Vec<&Slice>)> = if split {
            groups.into_iter().collect()
        } else {
            vec![(None, whole)]
        };
        parts
            .into_iter()
            .map(|(acquisition, mut slices)| {
                sort(&mut slices);
                Stack {
                    series: self,
                    acquisition: if split { acquisition } else { None },
                    slices,
                }
            })
            .collect()
    }
}

/// Slices that share a position with another slice of the group.
fn repeats(slices: &[&Slice]) -> usize {
    let mut positions: Vec<f64> = slices.iter().filter_map(|s| s.position).collect();
    positions.sort_by(f64::total_cmp);
    positions.windows(2).filter(|w| (w[1] - w[0]).abs() < 1e-6).count()
}

/// By position when every slice has one; Instance Number, then name, break ties.
fn sort(slices: &mut [&Slice]) {
    let positioned = slices.iter().all(|s| s.position.is_some());
    slices.sort_by(|a, b| {
        let by_position = if positioned {
            a.position.unwrap_or(0.0).total_cmp(&b.position.unwrap_or(0.0))
        } else {
            std::cmp::Ordering::Equal
        };
        by_position
            .then_with(|| a.instance_number.cmp(&b.instance_number))
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// How another ordering relates to the order by position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    Same,
    /// Exactly reversed: flips the volume head to foot.
    Reversed,
    /// Sorting by it would scramble the volume.
    Differs,
    /// Not every slice has the value.
    Unknown,
}

impl Agreement {
    /// Compare keys listed in position order.
    pub fn of<K: PartialOrd>(keys: &[Option<K>]) -> Agreement {
        if keys.len() < 2 {
            Agreement::Same
        } else if keys.iter().any(Option::is_none) {
            Agreement::Unknown
        } else if keys.windows(2).all(|w| w[0] < w[1]) {
            Agreement::Same
        } else if keys.windows(2).all(|w| w[0] > w[1]) {
            Agreement::Reversed
        } else {
            Agreement::Differs
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Agreement::Same => "same order",
            Agreement::Reversed => "reversed",
            Agreement::Differs => "DIFFERENT order",
            Agreement::Unknown => "not comparable (values missing)",
        }
    }
}

/// Steps within this of the median count as regular.
pub const STEP_TOLERANCE_MM: f64 = 0.01;

/// What the headers say about a stack as a volume.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    pub cols: usize,
    pub rows: usize,
    pub slices: usize,
    /// Pixel Spacing as (row, column) mm, when every slice agrees.
    pub spacing: Option<(f32, f32)>,
    /// Slice Thickness of the first slice.
    pub thickness: Option<f32>,
    /// Smallest, median and largest distance between neighbouring slices.
    pub step_mm: Option<(f64, f64, f64)>,
    pub missing_positions: usize,
    pub duplicate_positions: usize,
    pub irregular_steps: usize,
    pub instance_number_order: Agreement,
    pub file_name_order: Agreement,
    pub mixed_orientation: usize,
    /// Angle between the slice normal and the patient z axis, in degrees.
    pub tilt_deg: Option<f64>,
    pub mixed_rescale: usize,
    pub rescale: (f32, f32),
    pub mixed_spacing: usize,
}

impl Stack<'_> {
    pub fn label(&self) -> String {
        let s = self.series;
        format!(
            "{}: {} {}{} ({})",
            s.number.map(|n| n.to_string()).unwrap_or_else(|| "?".into()),
            s.modality,
            s.description,
            self.acquisition
                .map(|a| format!(", acquisition {a}"))
                .unwrap_or_default(),
            self.slices.len()
        )
    }

    pub fn geometry(&self) -> Geometry {
        let first = self.slices.first();
        let differing = |same: &dyn Fn(&Slice, &Slice) -> bool| -> usize {
            first.map_or(0, |f| self.slices.iter().filter(|s| !same(f, s)).count())
        };
        let mixed_orientation = differing(&|a, b| match (&a.orientation, &b.orientation) {
            (Some(x), Some(y)) => x.iter().zip(y).all(|(p, q)| (p - q).abs() < 1e-4),
            (None, None) => true,
            _ => false,
        });
        let mixed_rescale = differing(&|a, b| a.rescale == b.rescale);
        let mixed_spacing = differing(&|a, b| a.spacing == b.spacing);

        let positions: Vec<Option<f64>> = self.slices.iter().map(|s| s.position).collect();
        let missing_positions = positions.iter().filter(|p| p.is_none()).count();
        let mut steps: Vec<f64> = positions
            .windows(2)
            .filter_map(|w| Some((w[1]? - w[0]?).abs()))
            .collect();
        let (step_mm, duplicate_positions, irregular_steps) =
            if missing_positions > 0 || steps.is_empty() {
                (None, 0, 0)
            } else {
                let duplicates = steps.iter().filter(|d| **d < 1e-6).count();
                steps.sort_by(f64::total_cmp);
                let median = steps[steps.len() / 2];
                let irregular = steps
                    .iter()
                    .filter(|d| (**d - median).abs() > STEP_TOLERANCE_MM)
                    .count();
                (Some((steps[0], median, steps[steps.len() - 1])), duplicates, irregular)
            };

        Geometry {
            cols: self.series.cols,
            rows: self.series.rows,
            slices: self.slices.len(),
            spacing: if mixed_spacing == 0 { first.and_then(|s| s.spacing) } else { None },
            thickness: first.and_then(|s| s.thickness),
            step_mm,
            missing_positions,
            duplicate_positions,
            irregular_steps,
            instance_number_order: Agreement::of(
                &self.slices.iter().map(|s| s.instance_number).collect::<Vec<_>>(),
            ),
            file_name_order: Agreement::of(
                &self.slices.iter().map(|s| Some(s.name.as_str())).collect::<Vec<_>>(),
            ),
            mixed_orientation,
            tilt_deg: first
                .and_then(|s| s.orientation)
                .map(|o| normal(&o)[2].abs().clamp(0.0, 1.0).acos().to_degrees()),
            mixed_rescale,
            rescale: first.map(|s| s.rescale).unwrap_or((1.0, 0.0)),
            mixed_spacing,
        }
    }
}

impl Geometry {
    /// Voxel size as (column, row, slice) millimetres.
    pub fn voxel_mm(&self) -> Option<(f32, f32, f32)> {
        let (row, col) = self.spacing?;
        Some((col, row, self.step_mm?.1 as f32))
    }

    /// Everything that would make the volume wrong or misleading for a model.
    /// Empty means a regular grid in a known order.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut note = |count: usize, what: &str| {
            if count > 0 {
                out.push(format!("{count} {what}"));
            }
        };
        note(self.missing_positions, "slice(s) without Image Position (Patient)");
        note(self.duplicate_positions, "neighbouring slice pair(s) at the same position");
        note(self.irregular_steps, "slice step(s) differ from the median: gaps or mixed reconstructions");
        note(self.mixed_orientation, "slice(s) with a different orientation");
        note(self.mixed_spacing, "slice(s) with a different pixel spacing");
        if self.slices < 2 {
            out.push("a single slice is not a volume".into());
        }
        if self.spacing.is_none() && self.mixed_spacing == 0 {
            out.push("no Pixel Spacing".into());
        }
        if let Some(tilt) = self.tilt_deg {
            if tilt > 0.5 && (tilt - 90.0).abs() > 0.5 {
                out.push(format!(
                    "slice normal is {tilt:.1} degrees off the patient axes: the grid is sheared"
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(position: f64, acquisition: i32, instance: i32) -> Slice {
        Slice {
            name: format!("{instance:04}.dcm"),
            source: Source::File(PathBuf::new()),
            instance_number: Some(instance),
            acquisition_number: Some(acquisition),
            position: Some(position),
            orientation: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            spacing: Some((0.9, 0.9)),
            thickness: Some(2.5),
            rescale: (1.0, -1024.0),
        }
    }

    fn series(slices: Vec<Slice>) -> Series {
        Series {
            uid: "1.2.3".into(),
            number: Some(4),
            description: "+C".into(),
            modality: "CT".into(),
            rows: 2,
            cols: 2,
            slices,
        }
    }

    #[test]
    fn two_passes_over_the_same_positions_are_split() {
        let mut slices = Vec::new();
        for i in 0..4 {
            slices.push(slice(i as f64 * 2.5, 1, 10 - i));
            slices.push(slice(i as f64 * 2.5, 2, 20 + i));
        }
        slices.push(slice(10.0, 1, 5)); // the first pass reaches further
        let s = series(slices);
        let stacks = s.stacks();
        assert_eq!(stacks.len(), 2);
        assert_eq!(stacks[0].acquisition, Some(1));
        assert_eq!(stacks[0].slices.len(), 5);
        assert_eq!(stacks[1].slices.len(), 4);
        for stack in &stacks {
            let g = stack.geometry();
            assert!(g.problems().is_empty(), "{:?}", g.problems());
            assert_eq!(g.step_mm, Some((2.5, 2.5, 2.5)));
        }
        assert_eq!(stacks[0].geometry().instance_number_order, Agreement::Reversed);
        assert_eq!(stacks[1].geometry().instance_number_order, Agreement::Same);
    }

    #[test]
    fn repeats_within_one_acquisition_stay_a_problem() {
        let s = series((0..4).map(|i| slice(0.0, 1, i)).collect());
        let stacks = s.stacks();
        assert_eq!(stacks.len(), 1);
        assert_eq!(stacks[0].acquisition, None);
        assert_eq!(stacks[0].geometry().duplicate_positions, 3);
    }

    #[test]
    fn a_gap_is_reported() {
        let s = series(vec![slice(0.0, 1, 1), slice(2.5, 1, 2), slice(7.5, 1, 3), slice(10.0, 1, 4)]);
        assert_eq!(s.stacks()[0].geometry().irregular_steps, 1);
    }
}
