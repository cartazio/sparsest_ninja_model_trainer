use std::sync::Arc;

/// Array adds a name, not a semantic layer.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Array<Format>(Format);

impl<Format> Array<Format> {
    pub fn new(format: Format) -> Self {
        Self(format)
    }

    pub fn format(&self) -> &Format {
        &self.0
    }

    pub fn format_mut(&mut self) -> &mut Format {
        &mut self.0
    }

    pub fn into_format(self) -> Format {
        self.0
    }
}

impl<Layout, Buffer> Array<(Layout, Buffer)> {
    pub fn layout(&self) -> &Layout {
        &self.0 .0
    }

    pub fn buffer(&self) -> &Buffer {
        &self.0 .1
    }

    pub fn buffer_mut(&mut self) -> &mut Buffer {
        &mut self.0 .1
    }

    pub fn into_parts(self) -> (Layout, Buffer) {
        self.0
    }
}

/// Shared ownership of one complete buffer.
///
/// A view or recursive decomposition clones this reference, not the buffer.
/// Address transforms remain layout state; this type deliberately does not
/// pretend to be an independently owned interior slice.
#[repr(transparent)]
pub struct BufferRef<Buffer>(Arc<Buffer>);

impl<Buffer> BufferRef<Buffer> {
    pub fn new(buffer: Buffer) -> Self {
        Self(Arc::new(buffer))
    }

    pub fn buffer(&self) -> &Buffer {
        &self.0
    }

    /// Safe exclusive access exists only while this is the sole live
    /// reference. Shared mutable decomposition requires a later, explicit
    /// disjointness capability; it must not silently become copy-on-write.
    pub fn buffer_mut(&mut self) -> Option<&mut Buffer> {
        Arc::get_mut(&mut self.0)
    }

    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub fn shares_backing_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn try_into_buffer(self) -> Result<Buffer, Self> {
        Arc::try_unwrap(self.0).map_err(Self)
    }
}

impl<Buffer> Clone for BufferRef<Buffer> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<Buffer> std::ops::Deref for BufferRef<Buffer> {
    type Target = Buffer;

    fn deref(&self) -> &Self::Target {
        self.buffer()
    }
}

impl<Buffer: std::fmt::Debug> std::fmt::Debug for BufferRef<Buffer> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("BufferRef")
            .field(self.buffer())
            .finish()
    }
}

impl<Buffer: PartialEq> PartialEq for BufferRef<Buffer> {
    fn eq(&self, other: &Self) -> bool {
        self.buffer() == other.buffer()
    }
}

impl<Buffer: Eq> Eq for BufferRef<Buffer> {}

pub struct FlatBuffer<T> {
    values: std::ptr::NonNull<T>,
    len: usize,
}

impl<T> FlatBuffer<T> {
    pub fn new(values: impl Into<Box<[T]>>) -> Self {
        const CACHE_LINE: usize = 64;
        let values = values.into();
        let len = values.len();
        if len == 0 || std::mem::size_of::<T>() == 0 {
            let alignment = CACHE_LINE.max(std::mem::align_of::<T>());
            let pointer = unsafe { std::ptr::NonNull::new_unchecked(alignment as *mut T) };
            std::mem::forget(values);
            return Self {
                values: pointer,
                len,
            };
        }
        let layout = std::alloc::Layout::from_size_align(
            len.checked_mul(std::mem::size_of::<T>())
                .expect("flat buffer size overflow"),
            CACHE_LINE.max(std::mem::align_of::<T>()),
        )
        .expect("flat buffer alignment is valid");
        let allocation = unsafe { std::alloc::alloc(layout) }.cast::<T>();
        let allocation = std::ptr::NonNull::new(allocation)
            .unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        for (index, value) in values.into_vec().into_iter().enumerate() {
            unsafe { allocation.as_ptr().add(index).write(value) };
        }
        Self {
            values: allocation,
            len,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.values.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.values.as_ptr(), self.len) }
    }
}

impl<T> Drop for FlatBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.values.as_ptr(),
                self.len,
            ));
        }
        if self.len != 0 && std::mem::size_of::<T>() != 0 {
            let layout = std::alloc::Layout::from_size_align(
                self.len * std::mem::size_of::<T>(),
                64.max(std::mem::align_of::<T>()),
            )
            .expect("flat buffer alignment is valid");
            unsafe { std::alloc::dealloc(self.values.as_ptr().cast::<u8>(), layout) };
        }
    }
}

impl<T: Clone> Clone for FlatBuffer<T> {
    fn clone(&self) -> Self {
        Self::new(self.as_slice().to_vec())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for FlatBuffer<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("FlatBuffer")
            .field(&self.as_slice())
            .finish()
    }
}

impl<T: PartialEq> PartialEq for FlatBuffer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for FlatBuffer<T> {}

unsafe impl<T: Send> Send for FlatBuffer<T> {}
unsafe impl<T: Sync> Sync for FlatBuffer<T> {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticPagedStorage<Storage> {
    pages: Vec<Storage>,
}

impl<Storage> StaticPagedStorage<Storage> {
    pub fn new(pages: Vec<Storage>) -> Self {
        Self { pages }
    }

    pub fn pages(&self) -> &[Storage] {
        &self.pages
    }

    pub fn page(&self, page: usize) -> Option<&Storage> {
        self.pages.get(page)
    }

    pub fn page_mut(&mut self, page: usize) -> Option<&mut Storage> {
        self.pages.get_mut(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_is_a_transparent_newtype() {
        let array = Array::new((17_u32, FlatBuffer::new(vec![1_u8, 2, 3])));
        assert_eq!(array.layout(), &17);
        assert_eq!(array.buffer().as_slice(), &[1, 2, 3]);
        assert_eq!(array.buffer().as_slice().as_ptr() as usize % 64, 0);
        assert_eq!(
            std::mem::size_of_val(&array),
            std::mem::size_of::<(u32, FlatBuffer<u8>)>()
        );
    }

    #[test]
    fn buffer_ref_clones_share_one_complete_buffer() {
        let mut original = BufferRef::new(FlatBuffer::new(vec![1_u8, 2, 3]));
        assert_eq!(original.strong_count(), 1);
        assert_eq!(
            original.buffer_mut().unwrap().as_mut_slice(),
            &mut [1, 2, 3]
        );

        let shared = original.clone();
        assert!(original.shares_backing_with(&shared));
        assert_eq!(original.strong_count(), 2);
        assert!(original.buffer_mut().is_none());
        drop(shared);

        original.buffer_mut().unwrap().as_mut_slice()[1] = 9;
        assert_eq!(original.as_slice(), &[1, 9, 3]);
    }
}
