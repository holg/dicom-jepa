//! A reader for the safetensors container: eight bytes of header length, a
//! JSON header naming each tensor's dtype, shape and byte range, then the
//! raw little-endian data. Tensors are read one at a time by seeking, so the
//! predictor half of the checkpoint never enters memory.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

pub struct Entry {
    pub shape: Vec<usize>,
    range: (u64, u64),
}

pub struct Checkpoint {
    file: File,
    data_start: u64,
    pub entries: BTreeMap<String, Entry>,
    /// The header's `__metadata__`: free-form strings.
    pub metadata: BTreeMap<String, String>,
}

impl Checkpoint {
    pub fn open(path: &str) -> Result<Checkpoint, String> {
        let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut len = [0u8; 8];
        file.read_exact(&mut len)
            .map_err(|e| format!("{path}: {e}"))?;
        let len = u64::from_le_bytes(len);
        if len > 100_000_000 {
            return Err(format!("{path}: not a safetensors file"));
        }
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header)
            .map_err(|e| format!("{path}: {e}"))?;
        let json: serde_json::Value =
            serde_json::from_slice(&header).map_err(|e| format!("{path}: header: {e}"))?;
        let object = json.as_object().ok_or("header is not an object")?;
        let mut entries = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in object {
            if name == "__metadata__" {
                for (key, text) in value.as_object().into_iter().flatten() {
                    if let Some(text) = text.as_str() {
                        metadata.insert(key.clone(), text.to_string());
                    }
                }
                continue;
            }
            let dtype = value["dtype"].as_str().unwrap_or("");
            // Counters such as a batch norm's `num_batches_tracked` are not
            // floats and are not needed: left out, so reading one fails by name.
            if dtype != "F32" {
                continue;
            }
            let numbers = |key: &str| -> Result<Vec<u64>, String> {
                value[key]
                    .as_array()
                    .ok_or_else(|| format!("{name}: no {key}"))?
                    .iter()
                    .map(|v| v.as_u64().ok_or_else(|| format!("{name}: bad {key}")))
                    .collect()
            };
            let shape: Vec<usize> = numbers("shape")?.into_iter().map(|n| n as usize).collect();
            let offsets = numbers("data_offsets")?;
            let [start, end] = offsets[..] else {
                return Err(format!("{name}: bad data_offsets"));
            };
            if end < start || (end - start) as usize != shape.iter().product::<usize>() * 4 {
                return Err(format!("{name}: byte range does not match its shape"));
            }
            entries.insert(name.clone(), Entry { shape, range: (start, end) });
        }
        Ok(Checkpoint {
            file,
            data_start: 8 + len,
            entries,
            metadata,
        })
    }

    /// One tensor's values, checked against the shape the model expects.
    pub fn read(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("{name}: not in the checkpoint"))?;
        if entry.shape != shape {
            return Err(format!(
                "{name}: shape {:?}, expected {shape:?}",
                entry.shape
            ));
        }
        let (start, end) = entry.range;
        let mut bytes = vec![0u8; (end - start) as usize];
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .and_then(|_| self.file.read_exact(&mut bytes))
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

/// Write F32 tensors and metadata as one safetensors file.
pub fn write(path: &str, tensors: &[(String, Vec<usize>, Vec<f32>)], metadata: &BTreeMap<String, String>) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::json!(metadata));
    let mut offset = 0usize;
    for (name, shape, values) in tensors {
        if shape.iter().product::<usize>() != values.len() {
            return Err(format!("{name}: {} values for shape {shape:?}", values.len()));
        }
        let end = offset + values.len() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, end] }),
        );
        offset = end;
    }
    let mut json = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    // The data must start on an eight-byte boundary.
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    let mut bytes = Vec::with_capacity(8 + json.len() + offset);
    bytes.extend((json.len() as u64).to_le_bytes());
    bytes.extend(json);
    for (_, _, values) in tensors {
        for v in values {
            bytes.extend(v.to_le_bytes());
        }
    }
    if let Some(parent) = std::path::Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_file_reads_back() {
        let dir = std::env::temp_dir().join(format!("dicom-jepa-weights-{}", std::process::id()));
        let path = dir.join("t.safetensors").to_string_lossy().to_string();
        let tensors = vec![
            ("a".to_string(), vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5]),
            ("b".to_string(), vec![1], vec![-7.0]),
        ];
        let metadata = BTreeMap::from([("format".to_string(), "test".to_string())]);
        write(&path, &tensors, &metadata).unwrap();
        let mut ck = Checkpoint::open(&path).unwrap();
        assert_eq!(ck.metadata["format"], "test");
        assert_eq!(ck.read("a", &[2, 3]).unwrap(), tensors[0].2);
        assert_eq!(ck.read("b", &[1]).unwrap(), [-7.0]);
        assert!(ck.read("a", &[3, 2]).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
