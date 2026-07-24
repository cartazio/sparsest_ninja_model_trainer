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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatBuffer<T> {
    values: Box<[T]>,
}

impl<T> FlatBuffer<T> {
    pub fn new(values: impl Into<Box<[T]>>) -> Self {
        Self {
            values: values.into(),
        }
    }

    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }
}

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
        assert_eq!(
            std::mem::size_of_val(&array),
            std::mem::size_of::<(u32, FlatBuffer<u8>)>()
        );
    }
}
