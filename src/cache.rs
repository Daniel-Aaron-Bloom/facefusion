//! A small keyed cache for things that are expensive to compute and cheap to hold (decoded previews, detections,
//! voice tracks). When it is full the oldest entry goes.

use parking_lot::Mutex;
use std::{
    borrow::Borrow,
    collections::{HashMap, VecDeque},
    hash::Hash,
};

pub struct Cache<K, V> {
    limit: usize,
    inner: Mutex<Inner<K, V>>,
}

struct Inner<K, V> {
    entries: HashMap<K, V>,
    /// Keys, oldest first.
    order: VecDeque<K>,
}

impl<K: Hash + Eq + Clone, V: Clone> Cache<K, V> {
    /// Holds at most `limit` entries (at least one).
    pub fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    pub fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.inner.lock().entries.get(key).cloned()
    }

    pub fn insert(&self, key: K, value: V) {
        let mut inner = self.inner.lock();
        if inner.entries.insert(key.clone(), value).is_some() {
            return; // replaced in place; it keeps its age
        }
        inner.order.push_back(key);
        while inner.order.len() > self.limit {
            if let Some(oldest) = inner.order.pop_front() {
                inner.entries.remove(&oldest);
            }
        }
    }

    /// The cached value, or `make()` stored for next time. The lock is not held while `make` runs, so two callers
    /// asking at once may both compute it; the results are the same, so the later one just replaces the earlier.
    pub fn get_or_try_insert_with<E>(
        &self,
        key: K,
        make: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let value = make()?;
        self.insert(key, value.clone());
        Ok(value)
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.entries.clear();
        inner.order.clear();
    }

    pub fn len(&self) -> usize {
        self.inner.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_entry_goes_when_full() {
        let cache = Cache::new(2);
        cache.insert("a", 1);
        cache.insert("b", 2);
        cache.insert("c", 3);
        assert_eq!(
            (cache.get(&"a"), cache.get(&"b"), cache.get(&"c")),
            (None, Some(2), Some(3))
        );
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn replacing_a_value_does_not_make_it_younger_or_grow_the_cache() {
        let cache = Cache::new(2);
        cache.insert("a", 1);
        cache.insert("b", 2);
        cache.insert("a", 10);
        assert_eq!(cache.len(), 2);
        cache.insert("c", 3);
        assert_eq!(
            (cache.get(&"a"), cache.get(&"b")),
            (None, Some(2)),
            "`a` was still the oldest"
        );
    }

    #[test]
    fn computes_once_and_does_not_keep_failures() {
        let cache = Cache::new(4);
        let mut calls = 0;
        for _ in 0..3 {
            assert_eq!(
                cache.get_or_try_insert_with("k", || {
                    calls += 1;
                    Ok::<_, ()>(7)
                }),
                Ok(7)
            );
        }
        assert_eq!(calls, 1);
        assert_eq!(
            cache.get_or_try_insert_with("bad", || Err::<i32, _>("no")),
            Err("no")
        );
        assert!(cache.get(&"bad").is_none());
        cache.clear();
        assert!(cache.is_empty());
    }
}
