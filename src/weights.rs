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
        for (name, value) in object {
            if name == "__metadata__" {
                continue;
            }
            let dtype = value["dtype"].as_str().unwrap_or("");
            if dtype != "F32" {
                return Err(format!("{name}: dtype {dtype}, only F32 is read"));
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
