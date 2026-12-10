use std::sync::Arc;

use hashbrown::HashMap;

use crate::descriptor::ResourceDescription;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub canonical_bytes: u64,
}

struct CacheEntry<T> {
    description: ResourceDescription,
    value: Arc<T>,
}

pub struct DescriptionCache<T> {
    buckets: HashMap<u64, Vec<CacheEntry<T>>>,
    stats: CacheStats,
}

impl<T> Default for DescriptionCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DescriptionCache<T> {
    pub fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            stats: CacheStats::default(),
        }
    }

    pub fn get(&self, description: &ResourceDescription) -> Option<Arc<T>> {
        let hash = description.content_hash().ok()?;
        self.buckets
            .get(&hash)?
            .iter()
            .find(|entry| entry.description == *description)
            .map(|entry| Arc::clone(&entry.value))
    }

    pub fn insert(&mut self, description: ResourceDescription, value: Arc<T>) {
        let hash = description
            .content_hash()
            .expect("validated descriptions are cacheable");
        let canonical_bytes = description
            .canonical_bytes()
            .expect("validated descriptions encode")
            .len() as u64;
        self.buckets
            .entry(hash)
            .or_default()
            .push(CacheEntry { description, value });
        self.stats.misses += 1;
        self.stats.canonical_bytes += canonical_bytes;
        self.stats.entries = self.buckets.values().map(Vec::len).sum();
    }

    pub fn record_hit(&mut self) {
        self.stats.hits += 1;
    }

    pub fn stats(&self) -> CacheStats {
        let mut stats = self.stats;
        stats.entries = self.buckets.values().map(Vec::len).sum();
        stats
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
        self.stats = CacheStats::default();
    }
}
