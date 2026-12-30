//! DICOM Segmentation objects, as far as a slice-level label needs them:
//! which segments there are, and for each frame its segment, its position
//! and how many voxels are set. The masks themselves are not kept.

use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub segment: u16,
    /// Image Position (Patient) of the frame.
    pub position: [f64; 3],
    /// Voxels set in this frame.
    pub voxels: usize,
    /// Voxels set per block of a `grid x grid` division of the frame, row
    /// by row; empty if the grid does not divide the frame.
    pub blocks: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segmentation {
    pub rows: usize,
    pub cols: usize,
    /// (Segment Number, Segment Label)
    pub segments: Vec<(u16, String)>,
    /// Per segment, what its codes say it is: the meanings of its property
    /// category and type, and its description. Empty strings if absent.
    pub coded: Vec<(u16, String)>,
    pub frames: Vec<Frame>,
}

fn first<'a>(obj: &'a InMemDicomObject, tag: dicom_core::Tag) -> Option<&'a InMemDicomObject> {
    obj.element(tag).ok()?.items()?.first()
}

/// Voxels set in frame `index` of a bit-packed (`bits == 1`) or
/// byte-per-voxel (`bits == 8`) pixel buffer.
pub fn count_set(pixels: &[u8], index: usize, voxels: usize, bits: u16) -> Option<usize> {
    match bits {
        8 => Some(pixels.get(index * voxels..(index + 1) * voxels)?.iter().filter(|v| **v != 0).count()),
        1 => {
            let (start, end) = (index * voxels, (index + 1) * voxels);
            if end.div_ceil(8) > pixels.len() {
                return None;
            }
            if start % 8 == 0 && end % 8 == 0 {
                return Some(pixels[start / 8..end / 8].iter().map(|b| b.count_ones() as usize).sum());
            }
            // Frames are packed without padding, least significant bit first.
            Some((start..end).filter(|bit| pixels[bit / 8] >> (bit % 8) & 1 == 1).count())
        }
        _ => None,
    }
}

/// Voxels set per block of a `grid x grid` division of frame `index`.
pub fn count_blocks(pixels: &[u8], index: usize, rows: usize, cols: usize, bits: u16, grid: usize) -> Vec<u32> {
    let mut blocks = vec![0u32; grid * grid];
    let (bh, bw) = (rows / grid, cols / grid);
    let start = index * rows * cols;
    let mut hit = |voxel: usize| blocks[(voxel / cols) / bh * grid + (voxel % cols) / bw] += 1;
    match bits {
        8 => {
            for (voxel, value) in pixels[start..start + rows * cols].iter().enumerate() {
                if *value != 0 {
                    hit(voxel);
                }
            }
        }
        _ => {
            for bit in start..start + rows * cols {
                let byte = pixels[bit / 8];
                if byte != 0 && byte >> (bit % 8) & 1 == 1 {
                    hit(bit - start);
                }
            }
        }
    }
    blocks
}

/// Read a Segmentation object, or say why the file is not one this reads.
pub fn read(path: &str, grid: usize) -> Result<Segmentation, String> {
    let obj = dicom_object::open_file(path).map_err(|e| format!("{path}: {e}"))?;
    let text = |o: &InMemDicomObject, tag| -> Option<String> {
        Some(o.element(tag).ok()?.to_str().ok()?.trim().to_string())
    };
    if text(&obj, tags::MODALITY).as_deref() != Some("SEG") {
        return Err(format!("{path}: not a segmentation"));
    }
    let int = |tag| obj.element(tag).ok().and_then(|e| e.to_int::<u32>().ok());
    let (Some(rows), Some(cols)) = (int(tags::ROWS), int(tags::COLUMNS)) else {
        return Err(format!("{path}: no Rows/Columns"));
    };
    let bits = int(tags::BITS_ALLOCATED).unwrap_or(0) as u16;
    let voxels = rows as usize * cols as usize;

    let mut segments = Vec::new();
    let mut coded = Vec::new();
    for item in obj.element(tags::SEGMENT_SEQUENCE).ok().and_then(|e| e.items()).unwrap_or(&[]) {
        let number = item.element(tags::SEGMENT_NUMBER).ok().and_then(|e| e.to_int::<u16>().ok());
        if let Some(number) = number {
            segments.push((number, text(item, tags::SEGMENT_LABEL).unwrap_or_default()));
            let meaning = |tag| first(item, tag).and_then(|o| text(o, tags::CODE_MEANING)).unwrap_or_default();
            coded.push((
                number,
                format!(
                    "{} / {} / {}",
                    meaning(tags::SEGMENTED_PROPERTY_CATEGORY_CODE_SEQUENCE),
                    meaning(tags::SEGMENTED_PROPERTY_TYPE_CODE_SEQUENCE),
                    text(item, tags::SEGMENT_DESCRIPTION).unwrap_or_default()
                ),
            ));
        }
    }

    let groups = obj
        .element(tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE)
        .ok()
        .and_then(|e| e.items())
        .ok_or_else(|| format!("{path}: no per-frame functional groups"))?;
    let pixels = obj
        .element(tags::PIXEL_DATA)
        .map_err(|e| format!("{path}: {e}"))?
        .to_bytes()
        .map_err(|e| format!("{path}: pixel data is not plain bytes ({e})"))?;
    // A file with one segment may name it once, in the shared groups, or
    // not at all for the frames.
    let segment_of = |o: &InMemDicomObject| {
        first(o, tags::SEGMENT_IDENTIFICATION_SEQUENCE)
            .and_then(|o| o.element(tags::REFERENCED_SEGMENT_NUMBER).ok()?.to_int::<u16>().ok())
    };
    let shared = obj
        .element(tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE)
        .ok()
        .and_then(|e| e.items())
        .and_then(|items| items.first())
        .and_then(segment_of)
        .or(match segments.as_slice() {
            [(only, _)] => Some(*only),
            _ => None,
        });
    let mut frames = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        let segment = segment_of(group)
            .or(shared)
            .ok_or_else(|| format!("{path}: frame {index} names no segment"))?;
        let position: [f64; 3] = first(group, tags::PLANE_POSITION_SEQUENCE)
            .and_then(|o| o.element(tags::IMAGE_POSITION_PATIENT).ok()?.to_multi_float64().ok())
            .and_then(|p| p.try_into().ok())
            .ok_or_else(|| format!("{path}: frame {index} has no position"))?;
        let voxels = count_set(&pixels, index, voxels, bits)
            .ok_or_else(|| format!("{path}: frame {index} is outside the pixel data ({bits} bit)"))?;
        let (rows, cols) = (rows as usize, cols as usize);
        let blocks = if voxels > 0 && grid > 0 && rows % grid == 0 && cols % grid == 0 {
            count_blocks(&pixels, index, rows, cols, bits, grid)
        } else {
            Vec::new()
        };
        frames.push(Frame { segment, position, voxels, blocks });
    }
    Ok(Segmentation { rows: rows as usize, cols: cols as usize, segments, coded, frames })
}

#[cfg(test)]
mod tests {
    use super::count_set;

    #[test]
    fn counts_bits_per_frame() {
        // Two frames of 12 voxels, bit-packed: frame 0 has bits 0 and 11,
        // frame 1 has bits 12, 13 and 23.
        let pixels = [0b0000_0001, 0b0011_1000, 0b1000_0000];
        assert_eq!(count_set(&pixels, 0, 12, 1), Some(2));
        assert_eq!(count_set(&pixels, 1, 12, 1), Some(3));
        assert_eq!(count_set(&pixels, 2, 12, 1), None);
        assert_eq!(count_set(&pixels, 0, 8, 1), Some(1));
        assert_eq!(count_set(&[0, 3, 0, 0, 9, 1], 1, 3, 8), Some(2));
        // One 4 x 4 frame, bit-packed, after one frame of padding: voxels
        // (0,0), (1,3) and (3,3) are set; blocks are 2 x 2.
        let frame = [0, 0, 0b1000_0001, 0b1000_0000];
        assert_eq!(super::count_blocks(&frame, 1, 4, 4, 1, 2), [1, 1, 0, 1]);
    }
}
