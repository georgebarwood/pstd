//! [`BTreeMap`] similar to [`std::collections::BTreeMap`].
//!
//! # Differences compared to [`std::collections::BTreeMap`]
//!
//! This BTreeMap does not treat a map being out-of-order as unsafe ( since this cannot be guaranteed for all key types in any case ).
//! So [`CursorMut::with_mutable_key`], [`CursorMutKey::insert_before_unchecked`]
//! and [`CursorMutKey::insert_after_unchecked`] are not marked as unsafe and
//! crates should not rely on arbitrary maps being ordered for safety.
//!
//! This BTreeMap has the trait [`Tuning`] which gives control over the allocation
//! of the map in addition to where it is allocated via the [`Allocator`] trait.
//! This and other implementation differences mean that less memory is allocated.
//!
//! Performance is mostly similar, but clone and serde deserialisation are significantly faster.
//!
//! # Example
//!
//! ```
//!     use pstd::collections::btree_map::BTreeMap;
//!     let mut mymap = BTreeMap::new();
//!     mymap.insert("England", "London");
//!     mymap.insert("France", "Paris");
//!     println!("The capital of France is {}", mymap["France"]);
//! ```
//!
//!# Features
//!
//! This crate supports the following cargo features:
//! - `serde` : enables serialisation of [`BTreeMapA`] via serde crate.
//! - `unsafe-optim` : uses unsafe code for extra optimisation.

use std::{
    alloc::Layout,
    cmp::Ordering,
    error::Error,
    fmt,
    fmt::Debug,
    iter::FusedIterator,
    marker::PhantomData,
    mem,
    ops::{Bound, RangeBounds},
    ptr::NonNull,
};

use crate::alloc::{AllocError, Allocator, Global};

pub use equivalent::{Comparable, Equivalent};

/// Special purpose vectors for implementing [`BTreeMap`] : [`PairVec`] and [`ShortVec`].
mod vecs;
use vecs::{IntoIterPairVec, IntoIterShortVec, IterMutPairVec, IterPairVec, PairVec, ShortVec};

/// StkVec is used for stacks of pointers.
type StkVec<T> = Vec<T>; // type StkVec<T> = vecs::Stack<T, 8>;
// Note : with the current compiler, vecs::Stack does not work well for small maps.
// See https://users.rust-lang.org/t/large-enums-are-they-moved-around-during-construction/138168/13

/// BTreeMap allocated from Global
pub type BTreeMap<K, V> = BTreeMapA<K, V, CustomTuning<Global>>;

/// `BTreeMapA` is similar to [`std::collections::BTreeMap`].
///
/// General guide to implementation:
///
/// [`BTreeMapA`] has a length and a `Tree`, where `Tree` is an enum that can be `Leaf` or `NonLeaf`.
///
/// The [Entry] API is implemented using [`CursorMut`].
///
/// [`CursorMut`] is implemented using [`CursorMutKey`] which has a stack of raw pointer/index pairs
/// to keep track of non-leaf positions.
///
/// Roughly speaking, unsafe code is limited to the vecs module and the implementation of [`CursorMut`] and [`CursorMutKey`].
pub struct BTreeMapA<K, V, A: Tuning> {
    len: usize,
    tree: Tree<K, V>,
    atune: A,
}
impl<K, V, A: Tuning + Default> Default for BTreeMapA<K, V, A> {
    /// Creates an empty BTreeMapA.
    fn default() -> Self {
        Self::new()
    }
}
impl<K, V, A: Tuning> Drop for BTreeMapA<K, V, A> {
    fn drop(&mut self) {
        self.tree.dealloc(&self.atune);
    }
}
impl<K: Clone, V: Clone, A: Tuning> Clone for BTreeMapA<K, V, A> {
    fn clone(&self) -> Self {
        Self {
            len: self.len,
            tree: self.tree.aclone(&self.atune),
            atune: self.atune.clone(),
        }
    }
}

impl<K, V, A: Tuning> BTreeMapA<K, V, A> {
    #[cfg(all(test, feature = "stdtests"))]
    pub(crate) fn check(&self) {}

    /// Returns a new, empty map.
    #[must_use]
    pub fn new() -> Self
    where
        A: Default,
    {
        Self::with_tuning(A::default())
    }

    /// Returns a new, empty map with specified allocator.
    ///
    /// # Example
    ///
    /// ```
    /// use pstd::{ alloc::Global, collections::btree_map::{BTreeMapA,CustomTuning} };
    /// let mut map = BTreeMapA::<&str,&str,CustomTuning<Global>>::new_in(Global);
    /// map.insert("England", "London");
    /// ```
    #[must_use]
    pub const fn new_in<AL>(a: AL) -> BTreeMapA<K, V, CustomTuning<AL>>
    where
        AL: Allocator + Clone,
    {
        BTreeMapA::with_tuning(CustomTuning::new_in_def(a))
    }

    /// Returns a new, empty map with specified allocation tuning.
    ///
    /// # Example
    ///
    /// ```
    ///     use pstd::collections::btree_map::{BTreeMapA,DefaultTuning};
    ///     let mut mymap = BTreeMapA::with_tuning(DefaultTuning::new(8,2));
    ///     mymap.insert("England", "London");
    ///     mymap.insert("France", "Paris");
    ///     println!("The capital of France is {}", mymap["France"]);
    /// ```
    #[must_use]
    pub const fn with_tuning(atune: A) -> Self {
        Self {
            len: 0,
            tree: Tree::new(),
            atune,
        }
    }

    /// Get reference to tuning.
    pub fn tuning(&self) -> &A {
        &self.atune
    }

    /// Get mut reference to tuning.
    pub fn tuning_mut(&mut self) -> &mut A {
        &mut self.atune
    }

    /// Clear the map.
    pub fn clear(&mut self) {
        self.len = 0;
        self.tree.dealloc(&self.atune);
        self.tree = Tree::new();
    }

    /// Get number of key-value pairs in the map.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the bytes requested from the map's allocator for its current
    /// key, value and child buffers, including spare capacity and alignment padding.
    ///
    /// This excludes the map itself, separately boxed internal nodes, allocator
    /// overhead and any allocations owned by the keys or values.
    ///
    /// Takes time proportional to the number of tree nodes. It does not visit
    /// individual entries or allocate memory.
    #[must_use]
    pub fn buffer_bytes(&self) -> usize {
        self.tree.buffer_bytes()
    }

    /// Is the map empty?
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get Entry for map key.
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, A>
    where
        K: Ord,
    {
        let mut cursor = self.lower_bound_mut(Bound::Included(&key));
        let found = if let Some(kv) = cursor.peek_next() {
            kv.0 == &key
        } else {
            false
        };
        if found {
            Entry::Occupied(OccupiedEntry { cursor })
        } else {
            Entry::Vacant(VacantEntry { key, cursor })
        }
    }

    /// Get first Entry.
    pub fn first_entry(&mut self) -> Option<OccupiedEntry<'_, K, V, A>>
    where
        K: Ord,
    {
        if self.is_empty() {
            None
        } else {
            let cursor = self.lower_bound_mut(Bound::<&K>::Unbounded);
            Some(OccupiedEntry { cursor })
        }
    }

    /// Get last Entry.
    pub fn last_entry(&mut self) -> Option<OccupiedEntry<'_, K, V, A>>
    where
        K: Ord,
    {
        if self.is_empty() {
            None
        } else {
            let mut cursor = self.upper_bound_mut(Bound::<&K>::Unbounded);
            cursor.prev();
            Some(OccupiedEntry { cursor })
        }
    }

    /// Insert key-value pair into map, or if key is already in map, replaces value and returns old value.
    pub fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: Ord,
    {
        let mut x = InsertCtx {
            value: Some(value),
            split: None,
            atune: &self.atune,
        };
        self.tree.insert(key, &mut x);
        if let Some(split) = x.split {
            self.tree.new_root(split, &self.atune);
        }
        if x.value.is_none() {
            self.len += 1;
        }
        x.value
    }

    /// Tries to insert a key-value pair into the map, and returns
    /// a mutable reference to the value in the entry.
    ///
    /// If the map already had this key present, nothing is updated, and
    /// an error containing the occupied entry and the value is returned.
    pub fn try_insert(&mut self, key: K, value: V) -> Result<&mut V, OccupiedError<'_, K, V, A>>
    where
        K: Ord,
    {
        match self.entry(key) {
            Entry::Occupied(entry) => Err(OccupiedError { entry, value }),
            Entry::Vacant(entry) => Ok(entry.insert(value)),
        }
    }

    /// Does the map have an entry for the specified key.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Remove key-value pair from map, returning just the value.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.remove_entry(key).map(|(_k, v)| v)
    }

    /// Remove key-value pair from map.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let result = self.tree.remove(key, &self.atune)?;
        self.len -= 1;
        Some(result)
    }

    /// Remove first key-value pair from map.
    pub fn pop_first(&mut self) -> Option<(K, V)> {
        let result = self.tree.pop_first(&self.atune)?;
        self.len -= 1;
        Some(result)
    }

    /// Remove last key-value pair from map.
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        let result = self.tree.pop_last(&self.atune)?;
        self.len -= 1;
        Some(result)
    }

    /// Remove all key-value pairs, visited in ascending order, for which f returns false.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
        K: Ord,
    {
        let mut c = self.lower_bound_mut(Bound::<&K>::Unbounded);
        while let Some((k, v)) = c.next() {
            if !f(k, v) {
                c.remove_prev();
            }
        }
    }

    /// Get reference to the value corresponding to the key.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.tree.get(key)
    }

    /// Get a mutable reference to the value corresponding to the key.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.tree.get_mut(key)
    }

    /// Get references to the corresponding key and value.
    pub fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.tree.get_key_value(key)
    }

    /// Get references to first key and value.
    #[must_use]
    pub fn first_key_value(&self) -> Option<(&K, &V)> {
        self.tree.iter().next()
    }

    /// Gets references to last key and value.
    #[must_use]
    pub fn last_key_value(&self) -> Option<(&K, &V)> {
        self.tree.iter().next_back()
    }

    /// Moves all elements from `other` into `self`, leaving `other` empty.
    ///
    /// If a key from `other` is already present in `self`, the respective
    /// value from `self` will be overwritten with the respective value from `other`.
    pub fn append(&mut self, other: &mut BTreeMapA<K, V, A>)
    where
        K: Ord,
    {
        let rep = Tree::new();
        let tree = mem::replace(&mut other.tree, rep);
        let temp = BTreeMapA {
            len: other.len,
            tree,
            atune: other.atune.clone(),
        };
        other.len = 0;
        for (k, v) in temp {
            self.insert(k, v);
        }
    }

    /// Splits the collection into two at the given key.
    /// Returns everything after the given key, including the key.
    pub fn split_off<Q>(&mut self, key: &Q) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut map = Self::with_tuning(self.atune.clone());
        let mut from = self.lower_bound_mut(Bound::<&Q>::Included(key));
        let mut to = map.lower_bound_mut(Bound::<&Q>::Unbounded);
        while let Some((k, v)) = from.remove_next() {
            to.insert_before_unchecked(k, v);
        }
        map
    }

    /// Returns iterator that visits all elements (key-value pairs) in ascending key order
    /// and uses a closure to determine if an element should be removed.
    pub fn extract_if<F>(&mut self, pred: F) -> ExtractIf<'_, K, V, F, A>
    where
        K: Ord,
        F: FnMut(&K, &mut V) -> bool,
    {
        let source = self.lower_bound_mut(Bound::<&K>::Unbounded);
        ExtractIf { source, pred }
    }

    /// Get iterator of references to key-value pairs.
    #[must_use]
    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        let mut x = Iter {
            len: self.len,
            inner: Range::default(),
        };
        x.inner.push_tree(&self.tree, true);
        x
    }

    /// Get iterator of mutable references to key-value pairs.
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            len: self.len,
            inner: self.tree.iter_mut(),
        }
    }

    /// Get iterator for range of references to key-value pairs.
    pub fn range<'a, Q, R>(&'a self, range: R) -> Range<'a, K, V>
    where
        Q: Comparable<K> + Ord + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        check_range(&range);
        self.tree.range(&range)
    }

    /// Get iterator for range of mutable references to key-value pairs.
    pub fn range_mut<Q, R>(&mut self, range: R) -> RangeMut<'_, K, V>
    where
        Q: Comparable<K> + Ord + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        check_range(&range);
        self.tree.range_mut(&range)
    }

    /// Get iterator of references to keys.
    #[must_use]
    #[inline]
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys(self.iter())
    }

    /// Get iterator of references to values.
    #[must_use]
    pub fn values(&self) -> Values<'_, K, V> {
        Values(self.iter())
    }

    /// Get iterator of mutable references to values.
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        ValuesMut(self.iter_mut())
    }

    /// Get consuming iterator that returns all the keys, in sorted order.
    #[must_use]
    pub fn into_keys(self) -> IntoKeys<K, V, A> {
        IntoKeys(self.into_iter())
    }

    /// Get consuming iterator that returns all the values, in sorted order.
    #[must_use]
    pub fn into_values(self) -> IntoValues<K, V, A> {
        IntoValues(self.into_iter())
    }

    /// Get cursor positioned just after bound.
    #[must_use]
    pub fn lower_bound<Q>(&self, bound: Bound<&Q>) -> Cursor<'_, K, V, A>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Cursor::lower_bound(self, bound)
    }

    /// Get cursor positioned just before bound.
    #[must_use]
    pub fn upper_bound<Q>(&self, bound: Bound<&Q>) -> Cursor<'_, K, V, A>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Cursor::upper_bound(self, bound)
    }

    /// Get a cursor positioned just after bound that permits map mutation.
    pub fn lower_bound_mut<Q>(&mut self, bound: Bound<&Q>) -> CursorMut<'_, K, V, A>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        CursorMut::lower_bound(self, bound)
    }

    /// Get a cursor positioned just before bound that permits map mutation.
    pub fn upper_bound_mut<Q>(&mut self, bound: Bound<&Q>) -> CursorMut<'_, K, V, A>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        CursorMut::upper_bound(self, bound)
    }
} // End impl BTreeMapA

use std::hash::{Hash, Hasher};
impl<K: Hash, V: Hash, A: Tuning> Hash for BTreeMapA<K, V, A> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // state.write_length_prefix(self.len());
        for elt in self {
            elt.hash(state);
        }
    }
}
impl<K: PartialEq, V: PartialEq, A: Tuning> PartialEq for BTreeMapA<K, V, A> {
    fn eq(&self, other: &BTreeMapA<K, V, A>) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter()).all(|(a, b)| a == b)
    }
}
impl<K: Eq, V: Eq, A: Tuning> Eq for BTreeMapA<K, V, A> {}

impl<K: PartialOrd, V: PartialOrd, A: Tuning> PartialOrd for BTreeMapA<K, V, A> {
    fn partial_cmp(&self, other: &BTreeMapA<K, V, A>) -> Option<Ordering> {
        self.iter().partial_cmp(other.iter())
    }
}
impl<K: Ord, V: Ord, A: Tuning> Ord for BTreeMapA<K, V, A> {
    fn cmp(&self, other: &BTreeMapA<K, V, A>) -> Ordering {
        self.iter().cmp(other.iter())
    }
}
impl<K, V, A: Tuning> IntoIterator for BTreeMapA<K, V, A> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V, A>;

    /// Convert `BTreeMapA` to [`IntoIter`].
    fn into_iter(self) -> IntoIter<K, V, A> {
        IntoIter::new(self)
    }
}
impl<'a, K, V, A: Tuning> IntoIterator for &'a BTreeMapA<K, V, A> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}
impl<'a, K, V, A: Tuning> IntoIterator for &'a mut BTreeMapA<K, V, A> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}
impl<K: Ord, V, A: Tuning + Default> FromIterator<(K, V)> for BTreeMapA<K, V, A> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> BTreeMapA<K, V, A> {
        let mut map = BTreeMapA::new();
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}
impl<K: Ord, V, A: Tuning + Default, const N: usize> From<[(K, V); N]> for BTreeMapA<K, V, A> {
    fn from(arr: [(K, V); N]) -> BTreeMapA<K, V, A> {
        let mut map = BTreeMapA::new();
        for (k, v) in arr {
            map.insert(k, v);
        }
        map
    }
}
impl<K: Ord, V, A: Tuning> Extend<(K, V)> for BTreeMapA<K, V, A> {
    fn extend<T>(&mut self, iter: T)
    where
        T: IntoIterator<Item = (K, V)>,
    {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}
impl<'a, K: Ord + Copy, V: Copy, A: Tuning> Extend<(&'a K, &'a V)> for BTreeMapA<K, V, A> {
    fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = (&'a K, &'a V)>,
    {
        for (&k, &v) in iter {
            self.insert(k, v);
        }
    }
}
impl<K, Q, V, A: Tuning> std::ops::Index<&Q> for BTreeMapA<K, V, A>
where
    K: Ord,
    Q: Comparable<K> + ?Sized,
{
    type Output = V;

    /// Returns a reference to the value corresponding to the supplied key.
    ///
    /// Panics if the key is not present in the `BTreeMapA`.
    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("no entry found for key")
    }
}
impl<K: Debug, V: Debug, A: Tuning> Debug for BTreeMapA<K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[cfg(feature = "serde")]
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, Visitor},
    ser::SerializeMap,
};

#[cfg(feature = "serde")]
impl<K: Serialize, V: Serialize, A: Tuning> Serialize for BTreeMapA<K, V, A> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (k, v) in self {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// For implementation of serde deserialisation.
#[cfg(feature = "serde")]
struct XVisitor<K, V, A: Tuning + Default> {
    marker: PhantomData<BTreeMapA<K, V, A>>,
}

#[cfg(feature = "serde")]
impl<K, V, A: Tuning + Default> XVisitor<K, V, A> {
    fn new() -> Self {
        Self {
            marker: PhantomData,
        }
    }
}

#[cfg(feature = "serde")]
impl<'de, K, V, A: Tuning + Default> Visitor<'de> for XVisitor<K, V, A>
where
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    type Value = BTreeMapA<K, V, A>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("BTreeMapA")
    }

    fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
    where
        M: MapAccess<'de>,
    {
        let mut map = BTreeMapA::<K, V, A>::new();
        let save = map.tuning_mut().set_seq(true);
        {
            let mut c = map.lower_bound_mut(Bound::<&K>::Unbounded);
            loop {
                if let Some((k, v)) = access.next_entry()? {
                    if let Some((pk, _)) = c.peek_prev()
                        && pk >= &k
                    {
                        map.insert(k, v);
                        break;
                    }
                    c.insert_before_unchecked(k, v);
                } else {
                    map.tuning_mut().set_seq(save);
                    return Ok(map);
                }
            }
        }
        map.tuning_mut().set_seq(save);
        while let Some((k, v)) = access.next_entry()? {
            map.insert(k, v);
        }
        Ok(map)
    }
}

#[cfg(feature = "serde")]
impl<'de, K, V, A: Tuning + Default> Deserialize<'de> for BTreeMapA<K, V, A>
where
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(XVisitor::new())
    }
}

/// Type returned by [Tuning::full_action].
pub enum FullAction {
    /// Vec is to be split at indicated point with the indicated new allocations.
    Split(usize, usize, usize),
    /// Vec is to be extended to indicated length.
    Extend(usize),
}

/// Trait for controlling storage allocation for [BTreeMapA].
pub trait Tuning: Clone + Allocator {
    /// Determine what to do when the size of an underlying BTree vector needs to be increased.
    fn full_action(&self, i: usize, len: usize) -> FullAction;
    /// Returns the new allocation if the allocation should be reduced based on the current length and allocation.
    fn space_action(&self, state: (usize, usize)) -> Option<usize>;
    /// Set allocation mode to be optimal for sequential (ordered) inserts.
    fn set_seq(&mut self, x: bool) -> bool;
}

/// Default allocation tuning.
pub type DefaultTuning = CustomTuning<Global>;

/// Implementation of [Tuning]. Default branch is 64, default allocation unit is 16.
#[derive(Clone, Debug)]
pub struct CustomTuning<AL: Allocator + Clone = Global> {
    branch: u16,
    alloc_unit: u16,
    seq: bool,
    allocator: AL,
}
impl<AL: Allocator + Clone> CustomTuning<AL> {
    /// Construct with specified branch and allocation unit.
    pub fn new(branch: u16, alloc_unit: u16) -> Self
    where
        AL: Default,
    {
        assert!(branch >= 6);
        assert!(alloc_unit > 0);
        Self {
            branch,
            alloc_unit,
            seq: false,
            allocator: AL::default(),
        }
    }

    /// Construct with specified branch, allocation unit and allocator.
    ///
    /// The minimum branch is 6. A small branch is faster for insertion but slower for retrieval.
    ///
    /// A small alloc_unit is slower for insertion but uses less memory.
    pub const fn new_in(branch: u16, alloc_unit: u16, alloc: AL) -> Self {
        assert!(branch >= 6);
        assert!(alloc_unit > 0);
        Self {
            branch,
            alloc_unit,
            seq: false,
            allocator: alloc,
        }
    }

    /// Construct with specified allocator and default branch and allocation unit (currently 64,16).
    pub const fn new_in_def(alloc: AL) -> Self {
        Self::new_in(64, 16, alloc)
    }
}
impl<AL: Allocator + Clone + Default> Default for CustomTuning<AL> {
    /// Construct with default allocator and default branch and allocation unit (currently 64,16).
    fn default() -> Self {
        Self::new_in_def(AL::default())
    }
}
impl<AL: Allocator + Clone> Tuning for CustomTuning<AL> {
    fn full_action(&self, i: usize, len: usize) -> FullAction {
        let lim = (self.branch as usize) * 2;
        if len >= lim {
            if self.seq && i == len {
                let b = len - 1;
                FullAction::Split(b, b + 1, lim)
            } else if self.seq && i == 0 {
                FullAction::Split(0, lim, len)
            } else {
                let b = len / 2;
                let r = usize::from(i > b);
                let au = self.alloc_unit as usize;
                FullAction::Split(b, b + (1 - r) * au, (len - b) + r * au)
            }
        } else {
            let mut na = len + self.alloc_unit as usize;
            if na > lim {
                na = lim;
            }
            FullAction::Extend(na)
        }
    }
    fn space_action(&self, (len, alloc): (usize, usize)) -> Option<usize> {
        if alloc - len >= self.alloc_unit as usize {
            Some(len)
        } else {
            None
        }
    }
    fn set_seq(&mut self, x: bool) -> bool {
        let result = self.seq;
        self.seq = x;
        result
    }
}
unsafe impl<AL: Allocator + Clone> Allocator for CustomTuning<AL> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.allocator.allocate(layout)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe {
            self.allocator.deallocate(ptr, layout);
        }
    }
}

/// Result of splitting a node due to it being full.
type Split<K, V> = ((K, V), Tree<K, V>);

/// Context for [`BTreeMapA::insert`]
struct InsertCtx<'a, K, V, A: Tuning> {
    value: Option<V>,
    split: Option<Split<K, V>>,
    atune: &'a A,
}

/// Checks range start is less than range end ( can be equal in some cases ).
fn check_range<Q, R>(range: &R)
where
    Q: Ord + ?Sized,
    R: RangeBounds<Q>,
{
    use Bound::{Excluded, Included};
    match (range.start_bound(), range.end_bound()) {
        (Included(s) | Excluded(s), Included(e)) | (Included(s), Excluded(e)) => {
            assert!(e >= s, "range start is greater than range end");
        }
        (Excluded(s), Excluded(e)) => {
            assert!(e != s, "range start and end are equal and excluded");
            assert!(e >= s, "range start is greater than range end");
        }
        _ => {}
    }
}

/// For implementation of [`BTreeMapA`], either [`Leaf`] or [`NonLeaf`].
#[derive(Debug)]
enum Tree<K, V> {
    L(Leaf<K, V>),
    NL(NonLeaf<K, V>),
}
impl<K, V> Default for Tree<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> Tree<K, V> {
    const fn new() -> Self {
        Tree::L(Leaf::new())
    }

    fn buffer_bytes(&self) -> usize {
        match self {
            Tree::L(leaf) => leaf.0.buffer_bytes(),
            Tree::NL(node) => {
                node.v.buffer_bytes()
                    + node.c.buffer_bytes()
                    + node.c.iter().map(Self::buffer_bytes).sum::<usize>()
            }
        }
    }

    fn aclone<A: Tuning>(&self, a: &A) -> Self
    where
        K: Clone,
        V: Clone,
    {
        match self {
            Tree::L(leaf) => Tree::L(Leaf(leaf.0.clone(a))),
            Tree::NL(nonleaf) => Tree::NL(nonleaf.aclone(a)),
        }
    }

    fn dealloc<A: Tuning>(&mut self, alloc: &A) {
        match self {
            Tree::L(leaf) => leaf.dealloc(alloc),
            Tree::NL(nonleaf) => nonleaf.dealloc(alloc),
        }
    }

    fn insert<A: Tuning>(&mut self, key: K, x: &mut InsertCtx<K, V, A>)
    where
        K: Ord,
    {
        match self {
            Tree::L(leaf) => leaf.insert(key, x),
            Tree::NL(nonleaf) => nonleaf.insert(key, x),
        }
    }

    fn new_root<A: Tuning>(&mut self, (med, right): Split<K, V>, alloc: &A) {
        let mut nl = NonLeafInner::new();
        nl.v.set_alloc(1, alloc);
        nl.v.push(med);
        nl.c.set_alloc(2, alloc);
        nl.c.push(mem::take(self));
        nl.c.push(right);
        *self = Tree::NL(nl);
    }

    unsafe fn nonleaf(&mut self) -> &mut NonLeaf<K, V> {
        match self {
            Tree::NL(nl) => nl,
            Tree::L(_) => unsafe { std::hint::unreachable_unchecked() },
        }
    }

    unsafe fn leaf(&mut self) -> &mut Leaf<K, V> {
        match self {
            Tree::L(leaf) => leaf,
            Tree::NL(_) => unsafe { std::hint::unreachable_unchecked() },
        }
    }

    fn remove<Q, A: Tuning>(&mut self, key: &Q, atune: &A) -> Option<(K, V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        match self {
            Tree::L(leaf) => leaf.remove(key, atune),
            Tree::NL(nonleaf) => nonleaf.remove(key, atune),
        }
    }

    fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut s = self;
        loop {
            match s {
                Tree::L(leaf) => return leaf.get_key_value(key),
                Tree::NL(nl) => match nl.v.search(key) {
                    Ok(i) => return Some(nl.v.ix(i)),
                    Err(i) => s = nl.c.ix(i),
                },
            }
        }
    }

    fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut s = self;
        loop {
            match s {
                Tree::L(leaf) => return leaf.get(key),
                Tree::NL(nl) => match nl.v.search(key) {
                    Ok(i) => return Some(nl.v.ixv(i)),
                    Err(i) => s = nl.c.ix(i),
                },
            }
        }
    }

    fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut s = self;
        loop {
            match s {
                Tree::L(leaf) => return leaf.get_mut(key),
                Tree::NL(nl) => match nl.v.search(key) {
                    Ok(i) => return Some(nl.v.ixmv(i)),
                    Err(i) => s = nl.c.ixm(i),
                },
            }
        }
    }

    fn pop_first<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        match self {
            Tree::L(leaf) => leaf.pop_first(atune),
            Tree::NL(nonleaf) => nonleaf.pop_first(atune),
        }
    }

    fn pop_last<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        match self {
            Tree::L(leaf) => leaf.pop_last(atune),
            Tree::NL(nonleaf) => nonleaf.pop_last(atune),
        }
    }

    fn iter_mut(&mut self) -> RangeMut<'_, K, V> {
        let mut x = RangeMut::new();
        x.push_tree(self, true);
        x
    }

    #[inline]
    fn iter(&self) -> Range<'_, K, V> {
        let mut x = Range::new();
        x.push_tree(self, true);
        x
    }

    fn range_mut<Q, R>(&mut self, range: &R) -> RangeMut<'_, K, V>
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        let mut x = RangeMut::new();
        x.push_range(self, range);
        x
    }

    fn range<Q, R>(&self, range: &R) -> Range<'_, K, V>
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        let mut x = Range::new();
        x.push_range(self, range);
        x
    }
} // End impl Tree

impl<K, V> Default for Leaf<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

/// Leaf of [`Tree`] = vector of key value pairs.
#[derive(Debug)]
struct Leaf<K, V>(PairVec<K, V>);

impl<K, V> Leaf<K, V> {
    const fn new() -> Self {
        Self(PairVec::new())
    }

    fn dealloc<A: Tuning>(&mut self, alloc: &A) {
        self.0.dealloc(alloc);
    }

    fn full(&self) -> bool {
        self.0.full()
    }

    #[inline]
    fn look<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        self.0.search(key)
    }

    fn insert<A: Tuning>(&mut self, key: K, x: &mut InsertCtx<K, V, A>)
    where
        K: Ord,
    {
        match self.look(&key) {
            // Matching key already exists, overwrite existing key and swap value.
            Ok(i) => {
                let (k, v) = self.0.ixbm(i);
                *k = key;
                let xv = x.value.as_mut().unwrap();
                mem::swap(v, xv);
            }
            Err(mut i) => {
                let value = x.value.take().unwrap();
                if self.full() {
                    match x.atune.full_action(i, self.0.len()) {
                        FullAction::Split(b, a1, a2) => {
                            let (med, mut right) = self.0.split(b, a1, a2, x.atune);
                            if i > b {
                                i -= b + 1;
                                assert!(i < a2);
                                right.insert(i, (key, value));
                            } else {
                                assert!(i < a1);
                                self.0.insert(i, (key, value));
                            }
                            let right = Tree::L(Self(right));
                            x.split = Some((med, right));
                            return;
                        }
                        FullAction::Extend(na) => self.0.set_alloc(na, x.atune),
                    }
                }
                self.0.insert(i, (key, value));
            }
        }
    }

    fn remove<Q, A: Tuning>(&mut self, key: &Q, atune: &A) -> Option<(K, V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let ix = self.look(key).ok()?;
        let result = self.0.remove(ix);
        if let Some(na) = atune.space_action(self.0.state()) {
            self.0.set_alloc(na, atune);
        }
        Some(result)
    }

    #[inline]
    fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Some(self.0.ix(self.look(key).ok()?))
    }

    #[inline]
    fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Some(self.0.ixv(self.look(key).ok()?))
    }

    #[inline]
    fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Some(self.0.ixmv(self.look(key).ok()?))
    }

    fn pop_first<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        if self.0.is_empty() {
            return None;
        }
        let result = Some(self.0.remove(0));
        if let Some(na) = atune.space_action(self.0.state()) {
            self.0.set_alloc(na, atune);
        }
        result
    }

    fn pop_last<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        if self.0.is_empty() {
            return None;
        }
        let result = self.0.pop();
        if let Some(na) = atune.space_action(self.0.state()) {
            self.0.set_alloc(na, atune);
        }
        result
    }

    fn iter_mut(&mut self) -> IterMutPairVec<'_, K, V> {
        self.0.iter_mut()
    }

    fn iter(&self) -> IterPairVec<'_, K, V> {
        self.0.iter()
    }
} // End impl Leaf

/// Boxing NonLeaf saves some memory by reducing size of Tree enum.
type NonLeaf<K, V> = Box<NonLeafInner<K, V>>;

/// This stops memory leaking if a panic occurs during clone.
struct TreeVecDropper<'a, K, V, A: Tuning> {
    c: ShortVec<Tree<K, V>>,
    alloc: &'a A,
}
#[cfg(panic = "unwind")]
impl<'a, K, V, A: Tuning> Drop for TreeVecDropper<'a, K, V, A> {
    fn drop(&mut self) { 
        {
            while let Some(mut t) = self.c.pop() {
                t.dealloc(self.alloc);
            }
            self.c.set_alloc(0, self.alloc);
        }
    }
}

/// Branch node for [Tree], vector of key-value pairs and vector of child nodes.
/// The number of child nodes is always one more than the number of key-value pairs.
#[derive(Debug)]
struct NonLeafInner<K, V> {
    v: PairVec<K, V>,
    c: ShortVec<Tree<K, V>>,
}
impl<K, V> NonLeafInner<K, V> {
    fn new() -> Box<Self> {
        Box::new(Self {
            v: PairVec::new(),
            c: ShortVec::new(),
        })
    }

    fn dealloc<A: Tuning>(&mut self, alloc: &A) {
        self.v.dealloc(alloc);
        while let Some(mut t) = self.c.pop() {
            t.dealloc(alloc);
        }
        self.c.set_alloc(0, alloc);
    }

    fn aclone<A: Tuning>(&self, alloc: &A) -> Box<Self>
    where
        K: Clone,
        V: Clone,
    {
        let mut c = ShortVec::new();
        c.set_alloc(self.v.alloc() + 1, alloc);
        let mut tvd = TreeVecDropper { c, alloc };
        for t in self.c.iter() {
            tvd.c.push(t.aclone(alloc));
        }
        let c = mem::take(&mut tvd.c);
        Box::new(Self {
            v: self.v.clone(alloc),
            c,
        })
    }

    fn into_iter(mut self) -> (IntoIterPairVec<K, V>, IntoIterShortVec<Tree<K, V>>) {
        let v = mem::take(&mut self.v);
        let c = mem::take(&mut self.c);
        (v.into_iter(), c.sv_into_iter())
    }

    fn remove_at<A: Tuning>(&mut self, i: usize, atune: &A) -> ((K, V), usize) {
        if let Some(kv) = self.c.ixm(i).pop_last(atune) {
            let (kp, vp) = self.v.ixbm(i);
            let k = mem::replace(kp, kv.0);
            let v = mem::replace(vp, kv.1);
            ((k, v), i + 1)
        } else {
            let mut t = self.c.remove(i);
            t.dealloc(atune);
            let kv = self.v.remove(i);
            if let Some(na) = atune.space_action(self.v.state()) {
                self.v.set_alloc(na, atune);
                self.c.set_alloc(na + 1, atune);
            }
            (kv, i)
        }
    }

    fn split<A: Tuning>(
        &mut self,
        b: usize,
        a1: usize,
        a2: usize,
        alloc: &A,
    ) -> ((K, V), Box<Self>) {
        let (med, right) = self.v.split(b, a1, a2, alloc);
        let right = Box::new(Self {
            v: right,
            c: self.c.split(b + 1, a1 + 1, a2 + 1, alloc),
        });
        debug_assert!(right.v.alloc() + 1 == right.c.alloc());
        debug_assert!(self.v.alloc() + 1 == self.c.alloc());
        (med, right)
    }

    fn insert<A: Tuning>(&mut self, key: K, x: &mut InsertCtx<K, V, A>)
    where
        K: Ord,
    {
        match self.v.search(&key) {
            Ok(i) => {
                let (k, v) = self.v.ixbm(i);
                *k = key;
                let xv = x.value.as_mut().unwrap();
                mem::swap(v, xv);
            }
            Err(mut i) => {
                self.c.ixm(i).insert(key, x);
                if let Some((med, right)) = x.split.take() {
                    if self.v.full() {
                        match x.atune.full_action(i, self.v.len()) {
                            FullAction::Split(b, a1, a2) => {
                                let (pmed, mut pright) = self.split(b, a1, a2, x.atune);
                                if i > b {
                                    i -= b + 1;
                                    assert!(i < a2);
                                    pright.v.insert(i, med);
                                    pright.c.insert(i + 1, right);
                                } else {
                                    assert!(i < a1);
                                    self.v.insert(i, med);
                                    self.c.insert(i + 1, right);
                                }
                                x.split = Some((pmed, Tree::NL(pright)));
                                return;
                            }
                            FullAction::Extend(to) => {
                                self.v.set_alloc(to, x.atune);
                                self.c.set_alloc(to + 1, x.atune);
                            }
                        }
                    }
                    self.v.insert(i, med);
                    self.c.insert(i + 1, right);
                }
            }
        }
    }

    fn remove<Q, A: Tuning>(&mut self, key: &Q, atune: &A) -> Option<(K, V)>
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        match self.v.search(key) {
            Ok(i) => Some(self.remove_at(i, atune).0),
            Err(i) => self.c.ixm(i).remove(key, atune),
        }
    }

    fn pop_first<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        if let Some(x) = self.c.ixm(0).pop_first(atune) {
            Some(x)
        } else if self.v.is_empty() {
            None
        } else {
            let mut child = self.c.remove(0);
            child.dealloc(atune);
            let result = Some(self.v.remove(0));
            if let Some(na) = atune.space_action(self.v.state()) {
                self.v.set_alloc(na, atune);
                self.c.set_alloc(na + 1, atune);
            }
            result
        }
    }

    fn pop_last<A: Tuning>(&mut self, atune: &A) -> Option<(K, V)> {
        let i = self.c.len();
        if let Some(x) = self.c.ixm(i - 1).pop_last(atune) {
            Some(x)
        } else if self.v.is_empty() {
            None
        } else {
            let mut child = self.c.pop().expect("non-leaf must have a child");
            child.dealloc(atune);
            let result = self.v.pop();
            if let Some(na) = atune.space_action(self.v.state()) {
                self.v.set_alloc(na, atune);
                self.c.set_alloc(na + 1, atune);
            }
            result
        }
    }
} // End impl NonLeafInner

/// Error returned by [`BTreeMapA::try_insert`].
pub struct OccupiedError<'a, K, V, A: Tuning>
where
    K: 'a,
    V: 'a,
{
    /// Occupied entry, has the key that was not inserted.
    pub entry: OccupiedEntry<'a, K, V, A>,
    /// Value that was not inserted.
    pub value: V,
}
impl<K: Debug + Ord, V: Debug, A: Tuning> Debug for OccupiedError<'_, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedError")
            .field("key", self.entry.key())
            .field("old_value", self.entry.get())
            .field("new_value", &self.value)
            .finish()
    }
}
impl<'a, K: Debug + Ord, V: Debug, A: Tuning> fmt::Display for OccupiedError<'a, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "failed to insert {:?}, key {:?} already exists with value {:?}",
            self.value,
            self.entry.key(),
            self.entry.get(),
        )
    }
}
impl<'a, K: Debug + Ord, V: Debug, A: Tuning> Error for OccupiedError<'a, K, V, A> {}

/// Entry in `BTreeMapA`, returned by [`BTreeMapA::entry`].
pub enum Entry<'a, K, V, A: Tuning = DefaultTuning> {
    /// Vacant entry - map doesn't yet contain key.
    Vacant(VacantEntry<'a, K, V, A>),
    /// Occupied entry - map already contains key.
    Occupied(OccupiedEntry<'a, K, V, A>),
}
impl<K, V, A> Debug for Entry<'_, K, V, A>
where
    K: Debug + Ord,
    V: Debug,
    A: Tuning,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vacant(x) => f.debug_tuple("Vacant").field(x).finish(),
            Self::Occupied(x) => f.debug_tuple("Occupied").field(x).finish(),
        }
    }
}
impl<'a, K, V, A: Tuning> Entry<'a, K, V, A>
where
    K: Ord,
{
    /// Get reference to entry key.
    pub fn key(&self) -> &K {
        match self {
            Entry::Vacant(e) => &e.key,
            Entry::Occupied(e) => e.key(),
        }
    }

    /// Sets the value of the entry, and returns an `OccupiedEntry`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pstd::collections::BTreeMap;
    ///
    /// let mut map: BTreeMap<&str, String> = BTreeMap::new();
    /// let entry = map.entry("poneyland").insert_entry("hoho".to_string());
    ///
    /// assert_eq!(entry.key(), &"poneyland");
    /// ```
    #[inline]
    pub fn insert_entry(self, value: V) -> OccupiedEntry<'a, K, V, A> {
        match self {
            Entry::Occupied(mut e) => {
                e.insert(value);
                e
            }
            Entry::Vacant(e) => e.insert_entry(value),
        }
    }

    /// Insert default value, returning mutable reference to inserted value.
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        match self {
            Entry::Vacant(e) => e.insert(Default::default()),
            Entry::Occupied(e) => e.into_mut(),
        }
    }

    /// Insert value, returning mutable reference to inserted value.
    pub fn or_insert(self, value: V) -> &'a mut V {
        match self {
            Entry::Vacant(e) => e.insert(value),
            Entry::Occupied(e) => e.into_mut(),
        }
    }

    /// Insert default value obtained from function, returning mutable reference to inserted value.
    pub fn or_insert_with<F>(self, default: F) -> &'a mut V
    where
        F: FnOnce() -> V,
    {
        match self {
            Entry::Vacant(e) => e.insert(default()),
            Entry::Occupied(e) => e.into_mut(),
        }
    }

    /// Insert default value obtained from function called with key, returning mutable reference to inserted value.
    pub fn or_insert_with_key<F>(self, default: F) -> &'a mut V
    where
        F: FnOnce(&K) -> V,
    {
        match self {
            Entry::Vacant(e) => {
                let value = default(e.key());
                e.insert(value)
            }
            Entry::Occupied(e) => e.into_mut(),
        }
    }

    /// Modify existing value ( if entry is occupied ).
    pub fn and_modify<F>(mut self, f: F) -> Entry<'a, K, V, A>
    where
        F: FnOnce(&mut V),
    {
        match &mut self {
            Entry::Vacant(_e) => {}
            Entry::Occupied(e) => {
                let v = e.get_mut();
                f(v);
            }
        }
        self
    }
}

/// Vacant [Entry].
pub struct VacantEntry<'a, K, V, A: Tuning = DefaultTuning> {
    key: K,
    cursor: CursorMut<'a, K, V, A>,
}

impl<'a, K: Debug + Ord, V, A: Tuning> Debug for VacantEntry<'a, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VacantEntry").field(self.key()).finish()
    }
}

impl<'a, K, V, A: Tuning> VacantEntry<'a, K, V, A>
where
    K: Ord,
{
    /// Get reference to entry key.
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Get entry key.
    pub fn into_key(self) -> K {
        self.key
    }

    /// Insert value into map returning reference to inserted value.
    pub fn insert(mut self, value: V) -> &'a mut V {
        self.cursor.insert_after_unchecked(self.key, value);
        unsafe { self.cursor.into_mut() }
    }

    /// Sets the value of the entry with the `VacantEntry`'s key,
    /// and returns an `OccupiedEntry`.
    pub fn insert_entry(mut self, value: V) -> OccupiedEntry<'a, K, V, A> {
        self.cursor.insert_after_unchecked(self.key, value);
        OccupiedEntry {
            cursor: self.cursor,
        }
    }
}

/// Occupied [Entry].
pub struct OccupiedEntry<'a, K, V, A: Tuning = DefaultTuning> {
    cursor: CursorMut<'a, K, V, A>,
}
impl<K: Debug + Ord, V: Debug, A: Tuning> Debug for OccupiedEntry<'_, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", self.key())
            .field("value", self.get())
            .finish()
    }
}

impl<'a, K, V, A: Tuning> OccupiedEntry<'a, K, V, A>
where
    K: Ord,
{
    /// Get reference to entry key.
    #[must_use]
    pub fn key(&self) -> &K {
        self.cursor.0.peek_next_nonmut().unwrap().0
    }

    /// Converts the entry into a reference to its key.
    pub(crate) fn into_key(self) -> &'a K {
        unsafe { self.cursor.into_mut_key() }
    }

    /// Remove (key,value) from map, returning key and value.
    #[must_use]
    pub fn remove_entry(mut self) -> (K, V) {
        self.cursor.remove_next().unwrap()
    }

    /// Remove (key,value) from map, returning the value.
    #[must_use]
    pub fn remove(self) -> V {
        self.remove_entry().1
    }

    /// Get reference to the value.
    #[must_use]
    pub fn get(&self) -> &V {
        self.cursor.0.peek_next_nonmut().unwrap().1
    }

    /// Get mutable reference to the value.
    pub fn get_mut(&mut self) -> &mut V {
        self.cursor.peek_next().unwrap().1
    }

    /// Get mutable reference to the value, consuming the entry.
    #[must_use]
    pub fn into_mut(self) -> &'a mut V {
        unsafe { self.cursor.into_mut() }
    }

    /// Update the value returns the old value.
    pub fn insert(&mut self, value: V) -> V {
        mem::replace(self.get_mut(), value)
    }
}

// Mutable reference iteration.

/// Iterator returned by [`BTreeMapA::iter_mut`].
#[derive(Debug)]
pub struct IterMut<'a, K, V> {
    len: usize,
    inner: RangeMut<'a, K, V>,
}
impl<K, V> Default for IterMut<'_, K, V> {
    fn default() -> Self {
        Self {
            len: Default::default(),
            inner: Default::default(),
        }
    }
}
impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<Self::Item> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            self.inner.next()
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<'a, K, V> ExactSizeIterator for IterMut<'a, K, V> {
    fn len(&self) -> usize {
        self.len
    }
}
impl<'a, K, V> DoubleEndedIterator for IterMut<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            self.inner.next_back()
        }
    }
}
impl<'a, K, V> FusedIterator for IterMut<'a, K, V> {}

/// Stack element for [`RangeMut`].
#[derive(Debug)]
struct StkMut<'a, K, V> {
    v: IterMutPairVec<'a, K, V>,
    c: std::slice::IterMut<'a, Tree<K, V>>,
}

/// Iterator returned by [`BTreeMapA::range_mut`].
#[derive(Debug)]
pub struct RangeMut<'a, K, V> {
    /* There are two iterations going on to implement DoubleEndedIterator.
       fwd_leaf and fwd_stk are initially used for forward (next) iteration,
       once they are exhausted, key-value pairs and child trees are "stolen" from
       bck_stk and bck_leaf which are (conversely) initially used for next_back iteration.
    */
    fwd_leaf: IterMutPairVec<'a, K, V>,
    bck_leaf: IterMutPairVec<'a, K, V>,
    fwd_stk: StkVec<StkMut<'a, K, V>>,
    bck_stk: StkVec<StkMut<'a, K, V>>,
}
impl<'a, K, V> RangeMut<'a, K, V> {
    #[inline]
    fn new() -> Self {
        Self {
            fwd_leaf: IterMutPairVec::default(),
            bck_leaf: IterMutPairVec::default(),
            fwd_stk: StkVec::new(),
            bck_stk: StkVec::new(),
        }
    }
    fn push_tree(&mut self, tree: &'a mut Tree<K, V>, both: bool) {
        match tree {
            Tree::L(leaf) => self.fwd_leaf = leaf.iter_mut(),
            Tree::NL(nl) => {
                let (v, mut c) = (nl.v.iter_mut(), nl.c.iter_mut());
                let ct = c.next();
                let ct_back = if both { c.next_back() } else { None };
                let both = both && ct_back.is_none();
                self.fwd_stk.push(StkMut { v, c });
                if let Some(ct) = ct {
                    self.push_tree(ct, both);
                }
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    fn push_range<Q, R>(&mut self, tree: &'a mut Tree<K, V>, range: &R)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = leaf.0.get_xy(range);
                self.fwd_leaf = leaf.0.range_mut(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = nl.v.get_xy(range);
                let (v, mut c) = (nl.v.range_mut(x, y), nl.c[x..=y].iter_mut());
                let ct = c.next();
                let ct_back = c.next_back();
                self.fwd_stk.push(StkMut { v, c });
                if let Some(ct) = ct {
                    if let Some(ct_back) = ct_back {
                        self.push_bound(ct, range.start_bound());
                        self.push_bound_back(ct_back, range.end_bound());
                    } else {
                        self.push_range(ct, range);
                    }
                }
            }
        }
    }
    fn push_bound<Q>(&mut self, tree: &'a mut Tree<K, V>, lb: Bound<&Q>)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = (leaf.0.get_lower(lb), leaf.0.len());
                self.fwd_leaf = leaf.0.range_mut(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = (nl.v.get_lower(lb), nl.v.len());
                let (v, mut c) = (nl.v.range_mut(x, y), nl.c[x..=y].iter_mut());
                let ct = c.next();
                self.fwd_stk.push(StkMut { v, c });
                if let Some(ct) = ct {
                    self.push_bound(ct, lb);
                }
            }
        }
    }
    fn push_bound_back<Q>(&mut self, tree: &'a mut Tree<K, V>, ub: Bound<&Q>)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = (0, leaf.0.get_upper(ub));
                self.bck_leaf = leaf.0.range_mut(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = (0, nl.v.get_upper(ub));
                let (v, mut c) = (nl.v.range_mut(x, y), nl.c[x..=y].iter_mut());
                let ct_back = c.next_back();
                self.bck_stk.push(StkMut { v, c });
                if let Some(ct_back) = ct_back {
                    self.push_bound_back(ct_back, ub);
                }
            }
        }
    }
    fn push_tree_back(&mut self, tree: &'a mut Tree<K, V>) {
        match tree {
            Tree::L(leaf) => self.bck_leaf = leaf.iter_mut(),
            Tree::NL(nl) => {
                let (v, mut c) = (nl.v.iter_mut(), nl.c.iter_mut());
                let ct_back = c.next_back();
                self.bck_stk.push(StkMut { v, c });
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    #[cold]
    fn next_cold(&mut self) -> Option<(&'a K, &'a mut V)> {
        'outer: loop {
            while let Some(s) = self.fwd_stk.last_mut() {
                if let Some(kv) = s.v.next() {
                    if let Some(ct) = s.c.next() {
                        self.push_tree(ct, false);
                    }
                    return Some(kv);
                }
                self.fwd_stk.pop();
            }
            for s in &mut self.bck_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next();
                } else if let Some(ct) = s.c.next() {
                    self.push_tree(ct, false);
                    if let Some(x) = self.fwd_leaf.next() {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.bck_leaf.next() {
                return Some(x);
            }
            return None;
        }
    }
    #[cold]
    fn next_back_cold(&mut self) -> Option<(&'a K, &'a mut V)> {
        'outer: loop {
            while let Some(s) = self.bck_stk.last_mut() {
                if let Some(kv) = s.v.next_back() {
                    if let Some(ct) = s.c.next_back() {
                        self.push_tree_back(ct);
                    }
                    return Some(kv);
                }
                self.bck_stk.pop();
            }

            for s in &mut self.fwd_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next_back();
                } else if let Some(ct) = s.c.next_back() {
                    self.push_tree_back(ct);
                    if let Some(x) = self.bck_leaf.next_back() {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.fwd_leaf.next_back() {
                return Some(x);
            }
            return None;
        }
    }
}
impl<K, V> Default for RangeMut<'_, K, V> {
    fn default() -> Self {
        Self {
            fwd_leaf: Default::default(),
            bck_leaf: Default::default(),
            fwd_stk: Default::default(),
            bck_stk: Default::default(),
        }
    }
}
impl<'a, K, V> Iterator for RangeMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(x) = self.fwd_leaf.next() {
            return Some(x);
        }
        self.next_cold()
    }
}
impl<'a, K, V> DoubleEndedIterator for RangeMut<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(x) = self.bck_leaf.next_back() {
            return Some(x);
        }
        self.next_back_cold()
    }
}
impl<'a, K, V> FusedIterator for RangeMut<'a, K, V> {}

// Consuming iteration.

/// Consuming iterator for [`BTreeMapA`].
pub struct IntoIter<K, V, A: Tuning = DefaultTuning> {
    len: usize,
    inner: IntoIterInner<K, V, A>,
}
impl<K, V, A: Tuning> IntoIter<K, V, A> {
    fn new(mut bt: BTreeMapA<K, V, A>) -> Self {
        let atune = bt.atune.clone();
        let len = bt.len();
        let mut s = Self {
            len,
            inner: IntoIterInner::new(atune),
        };
        let t = mem::take(&mut bt.tree);
        s.inner.push_tree(t, true);
        s
    }
}
impl<K: Debug, V: Debug, A: Tuning> Debug for IntoIter<K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntoIter")
            .field("len", &self.len)
            .field("inner", &self.inner)
            .finish()
    }
}

impl<K, V> Default for IntoIter<K, V> {
    fn default() -> Self {
        BTreeMapA::new().into_iter()
    }
}

impl<K, V, A: Tuning> Iterator for IntoIter<K, V, A> {
    type Item = (K, V);
    fn next(&mut self) -> Option<Self::Item> {
        let result = self.inner.next()?;
        self.len -= 1;
        Some(result)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<K, V, A: Tuning> DoubleEndedIterator for IntoIter<K, V, A> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let result = self.inner.next_back()?;
        self.len -= 1;
        Some(result)
    }
}
impl<K, V, A: Tuning> ExactSizeIterator for IntoIter<K, V, A> {
    fn len(&self) -> usize {
        self.len
    }
}
impl<K, V, A: Tuning> FusedIterator for IntoIter<K, V, A> {}

/// Stack element for [`IntoIterInner`].
#[derive(Debug)]
struct StkCon<K, V> {
    v: IntoIterPairVec<K, V>,
    c: IntoIterShortVec<Tree<K, V>>,
}

/// For implementation of [`IntoIter`].
struct IntoIterInner<K, V, A: Tuning = DefaultTuning> {
    fwd_leaf: IntoIterPairVec<K, V>,
    bck_leaf: IntoIterPairVec<K, V>,
    fwd_stk: StkVec<StkCon<K, V>>,
    bck_stk: StkVec<StkCon<K, V>>,
    alloc: A,
}
impl<K: Debug, V: Debug, A: Tuning> Debug for IntoIterInner<K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntoIterInner")
            .field("fwd_leaf", &self.fwd_leaf)
            .field("bck_leaf", &self.bck_leaf)
            .field("fwd_stk", &self.fwd_stk)
            .field("bck_stk", &self.bck_stk)
            .finish_non_exhaustive()
    }
}
impl<K, V, A: Tuning> Drop for IntoIterInner<K, V, A> {
    fn drop(&mut self) {
        while self.next().is_some() {}
    }
}
impl<K, V, A: Tuning> IntoIterInner<K, V, A> {
    fn new(alloc: A) -> Self {
        Self {
            fwd_leaf: IntoIterPairVec::empty(),
            bck_leaf: IntoIterPairVec::empty(),
            fwd_stk: StkVec::new(),
            bck_stk: StkVec::new(),
            alloc,
        }
    }
    fn push_tree(&mut self, tree: Tree<K, V>, both: bool) {
        match tree {
            Tree::L(leaf) => self.fwd_leaf = leaf.0.into_iter(),
            Tree::NL(nl) => {
                let (v, mut c) = nl.into_iter();
                let ct = c.next(&self.alloc);
                let ct_back = if both { c.next_back(&self.alloc) } else { None };
                let both = both && ct_back.is_none();
                self.fwd_stk.push(StkCon { v, c });
                if let Some(ct) = ct {
                    self.push_tree(ct, both);
                }
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    fn push_tree_back(&mut self, tree: Tree<K, V>) {
        match tree {
            Tree::L(leaf) => self.bck_leaf = leaf.0.into_iter(),
            Tree::NL(nl) => {
                let (v, mut c) = nl.into_iter();
                let ct_back = c.next_back(&self.alloc);
                self.bck_stk.push(StkCon { v, c });
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    #[cold]
    fn next_cold(&mut self) -> Option<(K, V)> {
        'outer: loop {
            while let Some(s) = self.fwd_stk.last_mut() {
                if let Some(kv) = s.v.next(&self.alloc) {
                    if let Some(ct) = s.c.next(&self.alloc) {
                        self.push_tree(ct, false);
                    }
                    return Some(kv);
                }
                self.fwd_stk.pop();
            }
            for s in &mut self.bck_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next(&self.alloc);
                } else if let Some(ct) = s.c.next(&self.alloc) {
                    self.push_tree(ct, false);
                    if let Some(x) = self.fwd_leaf.next(&self.alloc) {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.bck_leaf.next(&self.alloc) {
                return Some(x);
            }
            return None;
        }
    }
    #[cold]
    fn next_back_cold(&mut self) -> Option<(K, V)> {
        'outer: loop {
            while let Some(s) = self.bck_stk.last_mut() {
                if let Some(kv) = s.v.next_back(&self.alloc) {
                    if let Some(ct) = s.c.next_back(&self.alloc) {
                        self.push_tree_back(ct);
                    }
                    return Some(kv);
                }
                self.bck_stk.pop();
            }
            for s in &mut self.fwd_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next_back(&self.alloc);
                } else if let Some(ct) = s.c.next_back(&self.alloc) {
                    self.push_tree_back(ct);
                    if let Some(x) = self.bck_leaf.next_back(&self.alloc) {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.fwd_leaf.next_back(&self.alloc) {
                return Some(x);
            }
            return None;
        }
    }
    fn next(&mut self) -> Option<(K, V)> {
        if let Some(x) = self.fwd_leaf.next(&self.alloc) {
            return Some(x);
        }
        self.next_cold()
    }
    fn next_back(&mut self) -> Option<(K, V)> {
        if let Some(x) = self.bck_leaf.next_back(&self.alloc) {
            return Some(x);
        }
        self.next_back_cold()
    }
}

// Immutable reference iteration.

/// Iterator returned by [`BTreeMapA::iter`].
#[derive(Debug)]
pub struct Iter<'a, K, V> {
    len: usize,
    inner: Range<'a, K, V>,
}
impl<K, V> Clone for Iter<'_, K, V> {
    fn clone(&self) -> Self {
        Self {
            len: self.len,
            inner: self.inner.clone(),
        }
    }
}
impl<K, V> Default for Iter<'_, K, V> {
    fn default() -> Self {
        Self {
            len: Default::default(),
            inner: Default::default(),
        }
    }
}
impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            self.inner.next()
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}
impl<'a, K, V> ExactSizeIterator for Iter<'a, K, V> {
    fn len(&self) -> usize {
        self.len
    }
}
impl<'a, K, V> DoubleEndedIterator for Iter<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            self.inner.next_back()
        }
    }
}
impl<'a, K, V> FusedIterator for Iter<'a, K, V> {}

/// Stack element for [`Range`].
#[derive(Debug)]
struct Stk<'a, K, V> {
    v: IterPairVec<'a, K, V>,
    c: std::slice::Iter<'a, Tree<K, V>>,
}
impl<K, V> Clone for Stk<'_, K, V> {
    fn clone(&self) -> Self {
        Self {
            v: self.v.clone(),
            c: self.c.clone(),
        }
    }
}

/// Iterator returned by [`BTreeMapA::range`].
#[derive(Debug)]
pub struct Range<'a, K, V> {
    fwd_leaf: IterPairVec<'a, K, V>,
    bck_leaf: IterPairVec<'a, K, V>,
    fwd_stk: StkVec<Stk<'a, K, V>>,
    bck_stk: StkVec<Stk<'a, K, V>>,
}
impl<'a, K, V> Range<'a, K, V> {
    #[inline]
    fn new() -> Self {
        Self {
            fwd_leaf: IterPairVec::default(),
            bck_leaf: IterPairVec::default(),
            fwd_stk: StkVec::new(),
            bck_stk: StkVec::new(),
        }
    }
    fn push_tree(&mut self, tree: &'a Tree<K, V>, both: bool) {
        match tree {
            Tree::L(leaf) => self.fwd_leaf = leaf.0.iter(),
            Tree::NL(nl) => {
                let (v, mut c) = (nl.v.iter(), nl.c.iter());
                let ct = c.next();
                let ct_back = if both { c.next_back() } else { None };
                let both = both && ct_back.is_none();
                self.fwd_stk.push(Stk { v, c });
                if let Some(ct) = ct {
                    self.push_tree(ct, both);
                }
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    fn push_range<Q, R>(&mut self, tree: &'a Tree<K, V>, range: &R)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
        R: RangeBounds<Q>,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = leaf.0.get_xy(range);
                self.fwd_leaf = leaf.0.range(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = nl.v.get_xy(range);
                let (v, mut c) = (nl.v.range(x, y), nl.c[x..=y].iter());
                let ct = c.next();
                let ct_back = c.next_back();
                self.fwd_stk.push(Stk { v, c });
                if let Some(ct) = ct {
                    if let Some(ct_back) = ct_back {
                        self.push_bound(ct, range.start_bound());
                        self.push_bound_back(ct_back, range.end_bound());
                    } else {
                        self.push_range(ct, range);
                    }
                }
            }
        }
    }
    fn push_bound<Q>(&mut self, tree: &'a Tree<K, V>, lb: Bound<&Q>)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = (leaf.0.get_lower(lb), leaf.0.len());
                self.fwd_leaf = leaf.0.range(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = (nl.v.get_lower(lb), nl.v.len());
                let (v, mut c) = (nl.v.range(x, y), nl.c[x..=y].iter());
                let ct = c.next();
                self.fwd_stk.push(Stk { v, c });
                if let Some(ct) = ct {
                    self.push_bound(ct, lb);
                }
            }
        }
    }
    fn push_bound_back<Q>(&mut self, tree: &'a Tree<K, V>, ub: Bound<&Q>)
    where
        Q: Comparable<K> + ?Sized,
        K: Ord,
    {
        match tree {
            Tree::L(leaf) => {
                let (x, y) = (0, leaf.0.get_upper(ub));
                self.bck_leaf = leaf.0.range(x, y);
            }
            Tree::NL(nl) => {
                let (x, y) = (0, nl.v.get_upper(ub));
                let (v, mut c) = (nl.v.range(x, y), nl.c[x..=y].iter());
                let ct_back = c.next_back();
                self.bck_stk.push(Stk { v, c });
                if let Some(ct_back) = ct_back {
                    self.push_bound_back(ct_back, ub);
                }
            }
        }
    }
    fn push_tree_back(&mut self, tree: &'a Tree<K, V>) {
        match tree {
            Tree::L(leaf) => {
                self.bck_leaf = leaf.iter();
            }
            Tree::NL(nl) => {
                let (v, mut c) = (nl.v.iter(), nl.c.iter());
                let ct_back = c.next_back();
                self.bck_stk.push(Stk { v, c });
                if let Some(ct_back) = ct_back {
                    self.push_tree_back(ct_back);
                }
            }
        }
    }
    #[cold]
    fn next_cold(&mut self) -> Option<(&'a K, &'a V)> {
        'outer: loop {
            while let Some(s) = self.fwd_stk.last_mut() {
                if let Some(kv) = s.v.next() {
                    if let Some(ct) = s.c.next() {
                        self.push_tree(ct, false);
                    }
                    return Some(kv);
                }
                self.fwd_stk.pop();
            }
            for s in &mut self.bck_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next();
                } else if let Some(ct) = s.c.next() {
                    self.push_tree(ct, false);
                    if let Some(x) = self.fwd_leaf.next() {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.bck_leaf.next() {
                return Some(x);
            }
            return None;
        }
    }
    #[cold]
    fn next_back_cold(&mut self) -> Option<(&'a K, &'a V)> {
        'outer: loop {
            while let Some(s) = self.bck_stk.last_mut() {
                if let Some(kv) = s.v.next_back() {
                    if let Some(ct) = s.c.next_back() {
                        self.push_tree_back(ct);
                    }
                    return Some(kv);
                }
                self.bck_stk.pop();
            }
            for s in &mut self.fwd_stk {
                if s.v.len() > s.c.len() {
                    return s.v.next_back();
                } else if let Some(ct) = s.c.next_back() {
                    self.push_tree_back(ct);
                    if let Some(x) = self.bck_leaf.next_back() {
                        return Some(x);
                    }
                    continue 'outer;
                }
            }
            if let Some(x) = self.fwd_leaf.next_back() {
                return Some(x);
            }
            return None;
        }
    }
}
impl<K, V> Clone for Range<'_, K, V> {
    fn clone(&self) -> Self {
        Self {
            fwd_leaf: self.fwd_leaf.clone(),
            bck_leaf: self.bck_leaf.clone(),
            fwd_stk: self.fwd_stk.clone(),
            bck_stk: self.bck_stk.clone(),
        }
    }
}
impl<K, V> Default for Range<'_, K, V> {
    fn default() -> Self {
        Self {
            fwd_leaf: Default::default(),
            bck_leaf: Default::default(),
            fwd_stk: Default::default(),
            bck_stk: Default::default(),
        }
    }
}
impl<'a, K, V> Iterator for Range<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(x) = self.fwd_leaf.next() {
            return Some(x);
        }
        self.next_cold()
    }
}
impl<'a, K, V> DoubleEndedIterator for Range<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(x) = self.bck_leaf.next_back() {
            return Some(x);
        }
        self.next_back_cold()
    }
}
impl<'a, K, V> FusedIterator for Range<'a, K, V> {}

/// Consuming iterator returned by [`BTreeMapA::into_keys`].
#[derive(Debug)]
pub struct IntoKeys<K, V, A: Tuning = DefaultTuning>(IntoIter<K, V, A>);
impl<K, V> Default for IntoKeys<K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}
impl<K, V, A: Tuning> Iterator for IntoKeys<K, V, A> {
    type Item = K;
    fn next(&mut self) -> Option<Self::Item> {
        Some(self.0.next()?.0)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl<K, V, A: Tuning> DoubleEndedIterator for IntoKeys<K, V, A> {
    fn next_back(&mut self) -> Option<Self::Item> {
        Some(self.0.next_back()?.0)
    }
}
impl<K, V, A: Tuning> ExactSizeIterator for IntoKeys<K, V, A> {
    fn len(&self) -> usize {
        self.0.len()
    }
}
impl<K, V, A: Tuning> FusedIterator for IntoKeys<K, V, A> {}

/// Consuming iterator returned by [`BTreeMapA::into_values`].
pub struct IntoValues<K, V, A: Tuning = DefaultTuning>(IntoIter<K, V, A>);
impl<K: Debug, V: Debug, A: Tuning> Debug for IntoValues<K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("IntoValues").field(&self.0).finish()
    }
}
impl<K, V> Default for IntoValues<K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}
impl<K, V, A: Tuning> Iterator for IntoValues<K, V, A> {
    type Item = V;
    fn next(&mut self) -> Option<Self::Item> {
        Some(self.0.next()?.1)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl<K, V, A: Tuning> DoubleEndedIterator for IntoValues<K, V, A> {
    fn next_back(&mut self) -> Option<Self::Item> {
        Some(self.0.next_back()?.1)
    }
}
impl<K, V, A: Tuning> ExactSizeIterator for IntoValues<K, V, A> {
    fn len(&self) -> usize {
        self.0.len()
    }
}
impl<K, V, A: Tuning> FusedIterator for IntoValues<K, V, A> {}

// Trivial iterators.

/// Iterator returned by [`BTreeMapA::values_mut`].
#[derive(Debug)]
pub struct ValuesMut<'a, K, V>(IterMut<'a, K, V>);
impl<K, V> Default for ValuesMut<'_, K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}
impl<'a, K, V> Iterator for ValuesMut<'a, K, V> {
    type Item = &'a mut V;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(_, v)| v)
    }
}
impl<'a, K, V> DoubleEndedIterator for ValuesMut<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(_, v)| v)
    }
}
impl<'a, K, V> ExactSizeIterator for ValuesMut<'a, K, V> {
    fn len(&self) -> usize {
        self.0.len()
    }
}
impl<'a, K, V> FusedIterator for ValuesMut<'a, K, V> {}

/// Iterator returned by [`BTreeMapA::values`].
#[derive(Debug)]
pub struct Values<'a, K, V>(Iter<'a, K, V>);
impl<K, V> Clone for Values<'_, K, V> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<K, V> Default for Values<'_, K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}
impl<'a, K, V> Iterator for Values<'a, K, V> {
    type Item = &'a V;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(_, v)| v)
    }
}
impl<'a, K, V> DoubleEndedIterator for Values<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(_, v)| v)
    }
}
impl<'a, K, V> ExactSizeIterator for Values<'a, K, V> {
    fn len(&self) -> usize {
        self.0.len()
    }
}
impl<'a, K, V> FusedIterator for Values<'a, K, V> {}

/// Iterator returned by [`BTreeMapA::keys`].
#[derive(Debug)]
pub struct Keys<'a, K, V>(Iter<'a, K, V>);
impl<K, V> Clone for Keys<'_, K, V> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<K, V> Default for Keys<'_, K, V> {
    fn default() -> Self {
        Self(Default::default())
    }
}
impl<'a, K, V> Iterator for Keys<'a, K, V> {
    type Item = &'a K;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(k, _)| k)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.0.len(), Some(self.0.len()))
    }
}
impl<'a, K, V> DoubleEndedIterator for Keys<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(k, _)| k)
    }
}
impl<'a, K, V> ExactSizeIterator for Keys<'a, K, V> {
    fn len(&self) -> usize {
        self.0.len()
    }
}
impl<'a, K, V> FusedIterator for Keys<'a, K, V> {}

/// Iterator returned by [`BTreeMapA::extract_if`].
// #[derive(Debug)]
pub struct ExtractIf<'a, K, V, F, A: Tuning = DefaultTuning>
where
    F: FnMut(&K, &mut V) -> bool,
{
    source: CursorMut<'a, K, V, A>,
    pred: F,
}
impl<K, V, A: Tuning, F> fmt::Debug for ExtractIf<'_, K, V, F, A>
where
    K: fmt::Debug,
    V: fmt::Debug,
    F: FnMut(&K, &mut V) -> bool,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ExtractIf")
            .field(&self.source.0.peek_next_nonmut())
            .finish()
    }
}
impl<'a, K, V, A: Tuning, F> Iterator for ExtractIf<'a, K, V, F, A>
where
    F: FnMut(&K, &mut V) -> bool,
{
    type Item = (K, V);
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (k, v) = self.source.peek_next()?;
            if (self.pred)(k, v) {
                return self.source.remove_next();
            }
            self.source.next();
        }
    }
}
impl<'a, K, V, A: Tuning, F> FusedIterator for ExtractIf<'a, K, V, F, A> where
    F: FnMut(&K, &mut V) -> bool
{
}

// Cursors.

/// Error type for [`CursorMut::insert_before`] and [`CursorMut::insert_after`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnorderedKeyError {}
impl fmt::Display for UnorderedKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "key is not properly ordered relative to neighbors")
    }
}
impl std::error::Error for UnorderedKeyError {}

/// Cursor that allows mutation of map, returned by [`BTreeMapA::lower_bound_mut`], [`BTreeMapA::upper_bound_mut`].
pub struct CursorMut<'a, K, V, A: Tuning = DefaultTuning>(CursorMutKey<'a, K, V, A>);
impl<'a, K, V, A: Tuning> CursorMut<'a, K, V, A> {
    fn lower_bound<Q>(map: &'a mut BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Self(CursorMutKey::lower(map, bound))
    }

    fn upper_bound<Q>(map: &'a mut BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        Self(CursorMutKey::upper(map, bound))
    }

    /// Insert leaving cursor after newly inserted element.
    pub fn insert_before(&mut self, key: K, value: V) -> Result<(), UnorderedKeyError>
    where
        K: Ord,
    {
        self.0.insert_before(key, value)
    }

    /// Insert leaving cursor before newly inserted element.
    pub fn insert_after(&mut self, key: K, value: V) -> Result<(), UnorderedKeyError>
    where
        K: Ord,
    {
        self.0.insert_after(key, value)
    }

    /// Insert leaving cursor after newly inserted element.
    pub fn insert_before_unchecked(&mut self, key: K, value: V) {
        self.0.insert_before_unchecked(key, value);
    }

    /// Insert leaving cursor before newly inserted element.
    pub fn insert_after_unchecked(&mut self, key: K, value: V) {
        self.0.insert_after_unchecked(key, value);
    }

    /// Remove previous element.
    pub fn remove_prev(&mut self) -> Option<(K, V)> {
        self.0.remove_prev()
    }

    /// Remove next element.
    pub fn remove_next(&mut self) -> Option<(K, V)> {
        self.0.remove_next()
    }

    /// Advance the cursor, returns references to the key and value of the element that it moved over.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<(&K, &mut V)> {
        let (k, v) = self.0.next()?;
        Some((&*k, v))
    }

    /// Move the cursor back, returns references to the key and value of the element that it moved over.
    pub fn prev(&mut self) -> Option<(&K, &mut V)> {
        let (k, v) = self.0.prev()?;
        Some((&*k, v))
    }

    /// Get references to the next key/value pair.
    #[must_use]
    pub fn peek_next(&mut self) -> Option<(&K, &mut V)> {
        let (k, v) = self.0.peek_next()?;
        Some((&*k, v))
    }

    /// Get references to the previous key/value pair.
    #[must_use]
    pub fn peek_prev(&mut self) -> Option<(&K, &mut V)> {
        let (k, v) = self.0.peek_prev()?;
        Some((&*k, v))
    }

    /// Converts the cursor into a `CursorMutKey`, which allows mutating the key of elements in the tree.
    #[must_use]
    pub fn with_mutable_key(self) -> CursorMutKey<'a, K, V, A> {
        self.0
    }

    /// Returns a read-only cursor pointing to the same location as the `CursorMut`.
    #[must_use]
    pub fn as_cursor(&self) -> Cursor<'_, K, V, A> {
        self.0.as_cursor()
    }

    /// Convert into reference to current (next) value.
    /// This is needed for the implementation of the [Entry] API.
    ///
    /// Safety : the cursor must be on a record ( true if insert_after has just been called ).
    unsafe fn into_mut(self) -> &'a mut V {
        unsafe { self.0.into_mut() }
    }

    /// Convert into reference to current (next) key.
    /// This is needed for the implementation of the [Entry] API and also [`super::btree_set::CursorMut::into`].
    ///
    /// Safety : the cursor must be on a record ( true if insert_after has just been called ).
    pub(crate) unsafe fn into_mut_key(self) -> &'a mut K {
        unsafe { self.0.into_mut_key() }
    }
}

impl<K: Debug, V: Debug, A: Tuning> Debug for CursorMut<'_, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CursorMut").field(&self.0).finish()
    }
}

/// Cursor that allows mutation of map keys, returned by [`CursorMut::with_mutable_key`].
pub struct CursorMutKey<'a, K, V, A: Tuning = DefaultTuning> {
    map: *mut BTreeMapA<K, V, A>,
    leaf: *mut Leaf<K, V>,
    index: usize,
    stack: StkVec<(*mut NonLeaf<K, V>, usize)>,
    _pd: PhantomData<&'a mut BTreeMapA<K, V, A>>,
}

unsafe impl<'a, K: Send, V: Send, A: Tuning + Send> Send for CursorMutKey<'a, K, V, A> {}
unsafe impl<'a, K: Sync, V: Sync, A: Tuning + Sync> Sync for CursorMutKey<'a, K, V, A> {}

impl<'a, K, V, A: Tuning> CursorMutKey<'a, K, V, A> {
    fn lower<Q>(map: &mut BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut stack = StkVec::new();
        let mut tree = &mut map.tree;
        loop {
            match tree {
                Tree::L(leaf) => {
                    let index = leaf.0.get_lower(bound);
                    return Self {
                        index,
                        leaf,
                        stack,
                        map,
                        _pd: PhantomData,
                    };
                }
                Tree::NL(nl) => {
                    let ix = nl.v.get_lower(bound);
                    stack.push((nl, ix));
                    tree = nl.c.ixm(ix);
                }
            }
        }
    }

    fn upper<Q>(map: &mut BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut stack = StkVec::new();
        let mut tree = &mut map.tree;
        loop {
            match tree {
                Tree::L(leaf) => {
                    let index = leaf.0.get_upper(bound);
                    return Self {
                        index,
                        leaf,
                        stack,
                        map,
                        _pd: PhantomData,
                    };
                }
                Tree::NL(nl) => {
                    let ix = nl.v.get_upper(bound);
                    stack.push((nl, ix));
                    tree = nl.c.ixm(ix);
                }
            }
        }
    }

    fn push(&mut self, mut tsp: usize, mut tree: &mut Tree<K, V>) {
        loop {
            match tree {
                Tree::L(leaf) => {
                    self.index = 0;
                    self.leaf = leaf;
                    break;
                }
                Tree::NL(nl) => {
                    self.stack[tsp] = (nl, 0);
                    tree = nl.c.ixm(0);
                    tsp += 1;
                }
            }
        }
    }

    fn push_back(&mut self, mut tsp: usize, mut tree: &mut Tree<K, V>) {
        loop {
            match tree {
                Tree::L(leaf) => {
                    self.index = leaf.0.len();
                    self.leaf = leaf;
                    break;
                }
                Tree::NL(nl) => {
                    let ix = nl.v.len();
                    self.stack[tsp] = (nl, ix);
                    tree = nl.c.ixm(ix);
                    tsp += 1;
                }
            }
        }
    }

    /// Insert leaving cursor after newly inserted element.
    pub fn insert_before(&mut self, key: K, value: V) -> Result<(), UnorderedKeyError>
    where
        K: Ord,
    {
        if let Some((prev, _)) = self.peek_prev()
            && &key <= prev
        {
            return Err(UnorderedKeyError {});
        }
        if let Some((next, _)) = self.peek_next()
            && &key >= next
        {
            return Err(UnorderedKeyError {});
        }
        self.insert_before_unchecked(key, value);
        Ok(())
    }

    /// Insert leaving cursor before newly inserted element.
    pub fn insert_after(&mut self, key: K, value: V) -> Result<(), UnorderedKeyError>
    where
        K: Ord,
    {
        if let Some((prev, _)) = self.peek_prev()
            && &key <= prev
        {
            return Err(UnorderedKeyError {});
        }
        if let Some((next, _)) = self.peek_next()
            && &key >= next
        {
            return Err(UnorderedKeyError {});
        }
        self.insert_after_unchecked(key, value);
        Ok(())
    }

    /// Insert leaving cursor after newly inserted element.
    pub fn insert_before_unchecked(&mut self, key: K, value: V) {
        self.insert_after_unchecked(key, value);
        self.index += 1;
    }

    /// Insert leaving cursor before newly inserted element.
    pub fn insert_after_unchecked(&mut self, key: K, value: V) {
        unsafe {
            let mut leaf = self.leaf;
            (*self.map).len += 1;
            if (*leaf).full() {
                leaf = self.insert_after_full(leaf);
            }
            (*leaf).0.insert(self.index, (key, value));
        }
    }

    #[cold]
    fn insert_after_full(&mut self, mut leaf: *mut Leaf<K, V>) -> *mut Leaf<K, V> {
        unsafe {
            let a = &(*self.map).atune;
            match a.full_action(self.index, (*leaf).0.len()) {
                FullAction::Split(b, a1, a2) => {
                    let (med, right) = (*leaf).0.split(b, a1, a2, a);
                    let right = Tree::L(Leaf(right));
                    let r = usize::from(self.index > b);
                    self.index -= r * (b + 1);
                    assert!(self.index < if r == 1 { a2 } else { a1 });
                    let t = self.save_split(med, right, r);
                    leaf = (*t).leaf();
                    self.leaf = leaf;
                }
                FullAction::Extend(to) => (*leaf).0.set_alloc(to, a),
            }
            leaf
        }
    }

    fn save_split(&mut self, med: (K, V), tree: Tree<K, V>, r: usize) -> *mut Tree<K, V> {
        unsafe {
            if let Some((mut nl, mut ix)) = self.stack.pop() {
                if (*nl).v.full() {
                    let a = &(*self.map).atune;
                    match a.full_action(ix, (*nl).v.len()) {
                        FullAction::Split(b, a1, a2) => {
                            let (med, right) = (*nl).split(b, a1, a2, a);
                            let r = usize::from(ix > b);
                            ix -= r * (b + 1);
                            assert!(ix < if r == 1 { a2 } else { a1 });
                            let t = self.save_split(med, Tree::NL(right), r);
                            nl = (*t).nonleaf();
                        }
                        FullAction::Extend(to) => {
                            (*nl).v.set_alloc(to, a);
                            (*nl).c.set_alloc(to + 1, a);
                        }
                    }
                }
                (*nl).v.insert(ix, med);
                (*nl).c.insert(ix + 1, tree);
                ix += r;
                self.stack.push((nl, ix));
                (*nl).c.ixm(ix)
            } else {
                let a = &(*self.map).atune;
                (*self.map).tree.new_root((med, tree), a);
                let nl = (*self.map).tree.nonleaf();
                self.stack.push((nl, r));
                nl.c.ixm(r)
            }
        }
    }

    /// Remove previous element.
    pub fn remove_prev(&mut self) -> Option<(K, V)> {
        self.prev()?;
        self.remove_next()
    }

    /// Remove next element.
    pub fn remove_next(&mut self) -> Option<(K, V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.remove_next_cold()
            } else {
                (*self.map).len -= 1;
                Some((*self.leaf).0.remove(self.index))
            }
        }
    }

    #[cold]
    fn remove_next_cold(&mut self) -> Option<(K, V)> {
        unsafe {
            let mut tsp = self.stack.len();
            while tsp > 0 {
                tsp -= 1;
                let (nl, ix) = self.stack[tsp];
                if ix < (*nl).v.len() {
                    let a = &(*self.map).atune;
                    let (kv, ix) = (*nl).remove_at(ix, a);
                    self.stack[tsp] = (nl, ix);
                    self.push(tsp + 1, (*nl).c.ixm(ix));
                    (*self.map).len -= 1;
                    return Some(kv);
                }
            }
            None
        }
    }

    /// Advance the cursor, returns references to the key and value of the element that it moved over.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.next_cold()
            } else {
                let kv = (*self.leaf).0.ixbm(self.index);
                self.index += 1;
                Some(kv)
            }
        }
    }

    #[cold]
    fn next_cold(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            let mut tsp = self.stack.len();
            while tsp > 0 {
                tsp -= 1;
                let (nl, mut ix) = self.stack[tsp];
                if ix < (*nl).v.len() {
                    let kv = (*nl).v.ixbm(ix);
                    ix += 1;
                    self.stack[tsp] = (nl, ix);
                    self.push(tsp + 1, (*nl).c.ixm(ix));
                    return Some(kv);
                }
            }
            None
        }
    }

    /// Move the cursor back, returns references to the key and value of the element that it moved over.
    pub fn prev(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            if self.index == 0 {
                self.prev_cold()
            } else {
                self.index -= 1;
                Some((*self.leaf).0.ixbm(self.index))
            }
        }
    }

    #[cold]
    fn prev_cold(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            let mut tsp = self.stack.len();
            while tsp > 0 {
                tsp -= 1;
                let (nl, mut ix) = self.stack[tsp];
                if ix > 0 {
                    ix -= 1;
                    let kv = (*nl).v.ixbm(ix);
                    self.stack[tsp] = (nl, ix);
                    self.push_back(tsp + 1, (*nl).c.ixm(ix));
                    return Some(kv);
                }
            }
            None
        }
    }

    /// Returns mutable references to the next key/value pair.
    #[must_use]
    pub fn peek_next(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.peek_next_cold()
            } else {
                Some((*self.leaf).0.ixbm(self.index))
            }
        }
    }

    /// Returns references to the next key/value pair.
    #[must_use]
    pub fn peek_next_nonmut(&self) -> Option<(&K, &V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.peek_next_cold_nonmut()
            } else {
                Some((*self.leaf).0.ix(self.index))
            }
        }
    }

    #[cold]
    fn peek_next_cold(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            for (nl, ix) in self.stack.iter().rev() {
                if *ix < (**nl).v.len() {
                    return Some((**nl).v.ixbm(*ix));
                }
            }
            None
        }
    }

    #[cold]
    fn peek_next_cold_nonmut(&self) -> Option<(&K, &V)> {
        unsafe {
            for (nl, ix) in self.stack.iter().rev() {
                if *ix < (**nl).v.len() {
                    return Some((**nl).v.ix(*ix));
                }
            }
            None
        }
    }

    /// Returns mutable references to the previous key/value pair.
    #[must_use]
    pub fn peek_prev(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            if self.index == 0 {
                self.peek_prev_cold()
            } else {
                Some((*self.leaf).0.ixbm(self.index - 1))
            }
        }
    }

    #[cold]
    fn peek_prev_cold(&mut self) -> Option<(&mut K, &mut V)> {
        unsafe {
            for (nl, ix) in self.stack.iter().rev() {
                if *ix > 0 {
                    return Some((**nl).v.ixbm(*ix - 1));
                }
            }
            None
        }
    }

    /// Returns a read-only cursor pointing to the same location as the `CursorMutKey`.
    #[must_use]
    pub fn as_cursor(&self) -> Cursor<'a, K, V, A> {
        unsafe {
            let mut stack = StkVec::<(*const NonLeaf<K, V>, usize)>::new();
            for (nl, ix) in &self.stack {
                stack.push((&(**nl), *ix));
            }
            Cursor {
                index: self.index,
                leaf: &*self.leaf,
                stack,
                _pd: PhantomData,
            }
        }
    }

    /// Convert cursor to reference to current (peek_next) value.
    /// This is needed for the implementation of the [Entry] API.
    ///
    /// Safety : the cursor must be on a record ( true if insert_after has just been called or peek_next returned Some ).
    unsafe fn into_mut(self) -> &'a mut V {
        unsafe { (*self.leaf).0.ixmv(self.index) }
    }

    /// Convert cursor to reference to current (peek_next) key.
    /// This is needed for the implementation of the [Entry] API and [`super::btree_set::CursorMut::into`].
    ///
    /// Safety : the cursor must be on a record ( true if insert_after has just been called or peek_next returned Some ).
    unsafe fn into_mut_key(self) -> &'a mut K {
        unsafe { (*self.leaf).0.ixmk(self.index) }
    }
}

impl<K: Debug, V: Debug, A: Tuning> Debug for CursorMutKey<'_, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CursorMutKey")
            .field("map", &self.map)
            .field("leaf", &self.leaf)
            .field("index", &self.index)
            .field("stack", &self.stack)
            .finish()
    }
}

/// Cursor returned by [`BTreeMapA::lower_bound`], [`BTreeMapA::upper_bound`].
pub struct Cursor<'a, K, V, A: Tuning = DefaultTuning> {
    leaf: *const Leaf<K, V>,
    index: usize,
    stack: StkVec<(*const NonLeaf<K, V>, usize)>,
    _pd: PhantomData<&'a BTreeMapA<K, V, A>>,
}

unsafe impl<'a, K: Send, V: Send, A: Tuning + Send> Send for Cursor<'a, K, V, A> {}
unsafe impl<'a, K: Sync, V: Sync, A: Tuning + Sync> Sync for Cursor<'a, K, V, A> {}

impl<'a, K, V, A: Tuning> Cursor<'a, K, V, A> {
    fn lower_bound<Q>(bt: &'a BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut stack = StkVec::new();
        let mut tree = &bt.tree;
        loop {
            match tree {
                Tree::L(leaf) => {
                    let index = leaf.0.get_lower(bound);
                    return Self {
                        stack,
                        index,
                        leaf,
                        _pd: PhantomData,
                    };
                }
                Tree::NL(nl) => {
                    let ix = nl.v.get_lower(bound);
                    stack.push((nl, ix));
                    tree = nl.c.ix(ix);
                }
            }
        }
    }

    fn upper_bound<Q>(bt: &'a BTreeMapA<K, V, A>, bound: Bound<&Q>) -> Self
    where
        K: Ord,
        Q: Comparable<K> + ?Sized,
    {
        let mut stack = StkVec::new();
        let mut tree = &bt.tree;
        loop {
            match tree {
                Tree::L(leaf) => {
                    let index = leaf.0.get_upper(bound);
                    return Self {
                        stack,
                        index,
                        leaf,
                        _pd: PhantomData,
                    };
                }
                Tree::NL(nl) => {
                    let ix = nl.v.get_upper(bound);
                    stack.push((nl, ix));
                    tree = nl.c.ix(ix);
                }
            }
        }
    }

    fn push(&mut self, mut tsp: usize, mut tree: &Tree<K, V>) {
        loop {
            match tree {
                Tree::L(leaf) => {
                    self.leaf = leaf;
                    self.index = 0;
                    break;
                }
                Tree::NL(nl) => {
                    self.stack[tsp] = (nl, 0);
                    tree = nl.c.ix(0);
                    tsp += 1;
                }
            }
        }
    }

    fn push_back(&mut self, mut tsp: usize, mut tree: &Tree<K, V>) {
        loop {
            match tree {
                Tree::L(leaf) => {
                    self.leaf = leaf;
                    self.index = leaf.0.len();
                    break;
                }
                Tree::NL(nl) => {
                    let ix = nl.v.len();
                    self.stack[tsp] = (nl, ix);
                    tree = nl.c.ix(ix);
                    tsp += 1;
                }
            }
        }
    }

    /// Advance the cursor, returns references to the key and value of the element that it moved over.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<(&K, &V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.next_cold()
            } else {
                let kv = (*self.leaf).0.ix(self.index);
                self.index += 1;
                Some(kv)
            }
        }
    }

    #[cold]
    fn next_cold(&mut self) -> Option<(&K, &V)> {
        unsafe {
            let mut tsp = self.stack.len();
            while tsp > 0 {
                tsp -= 1;
                let (nl, mut ix) = self.stack[tsp];
                if ix < (*nl).v.len() {
                    let kv = (*nl).v.ix(ix);
                    ix += 1;
                    self.stack[tsp] = (nl, ix);
                    let ct = (*nl).c.ix(ix);
                    self.push(tsp + 1, ct);
                    return Some(kv);
                }
            }
            None
        }
    }

    /// Move the cursor back, returns references to the key and value of the element that it moved over.
    pub fn prev(&mut self) -> Option<(&K, &V)> {
        unsafe {
            if self.index == 0 {
                self.prev_cold()
            } else {
                self.index -= 1;
                Some((*self.leaf).0.ix(self.index))
            }
        }
    }

    #[cold]
    fn prev_cold(&mut self) -> Option<(&K, &V)> {
        unsafe {
            let mut tsp = self.stack.len();
            while tsp > 0 {
                tsp -= 1;
                let (nl, mut ix) = self.stack[tsp];
                if ix > 0 {
                    ix -= 1;
                    let kv = (*nl).v.ix(ix);
                    self.stack[tsp] = (nl, ix);
                    let ct = (*nl).c.ix(ix);
                    self.push_back(tsp + 1, ct);
                    return Some(kv);
                }
            }
            None
        }
    }

    /// Returns references to the next key/value pair.
    #[must_use]
    pub fn peek_next(&self) -> Option<(&K, &V)> {
        unsafe {
            if self.index == (*self.leaf).0.len() {
                self.peek_next_cold()
            } else {
                Some((*self.leaf).0.ix(self.index))
            }
        }
    }

    #[cold]
    fn peek_next_cold(&self) -> Option<(&K, &V)> {
        unsafe {
            for (nl, ix) in self.stack.iter().rev() {
                if *ix < (**nl).v.len() {
                    return Some((**nl).v.ix(*ix));
                }
            }
            None
        }
    }
    /// Returns references to the previous key/value pair.
    #[must_use]
    pub fn peek_prev(&self) -> Option<(&K, &V)> {
        unsafe {
            if self.index == 0 {
                self.peek_prev_cold()
            } else {
                Some((*self.leaf).0.ix(self.index - 1))
            }
        }
    }

    #[cold]
    fn peek_prev_cold(&self) -> Option<(&K, &V)> {
        unsafe {
            for (nl, ix) in self.stack.iter().rev() {
                if *ix > 0 {
                    return Some((**nl).v.ix(*ix - 1));
                }
            }
            None
        }
    }
}

impl<K, V, A: Tuning> Clone for Cursor<'_, K, V, A> {
    fn clone(&self) -> Self {
        Self {
            leaf: self.leaf,
            index: self.index,
            stack: self.stack.clone(),
            _pd: self._pd,
        }
    }
}

impl<K: Debug, V: Debug, A: Tuning> Debug for Cursor<'_, K, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cursor")
            .field("leaf", &self.leaf)
            .field("index", &self.index)
            .field("stack", &self.stack)
            .finish()
    }
}

// Tests.

/* mimalloc cannot be used with miri */
/*
#[cfg(all(test, not(miri)))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
*/

#[cfg(all(test, not(miri)))]
use crate::localalloc::Perm;

#[cfg(all(test, not(miri)))]
#[global_allocator]
static GLOBAL: Perm = Perm;

#[cfg(all(test, feature = "mytests"))]
mod mytests;

#[cfg(all(test, feature = "stdtests"))]
mod stdtests;

#[cfg(test)]
mod extratests;
