//! Bounding-box geometry shared with `oar-ocr-core`.

pub use oar_ocr_core::processors::{BoundingBox, Point};

pub(crate) fn point_from_grid(point: [f32; 2], grid: f32, width: u32, height: u32) -> Point {
    Point::new(
        point[0] / grid * width as f32,
        point[1] / grid * height as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_the_extent_of_a_rectangle() {
        let bbox = BoundingBox::from_coords(10.0, 20.0, 40.0, 60.0);
        assert_eq!(bbox.x_min(), 10.0);
        assert_eq!(bbox.y_min(), 20.0);
        assert_eq!(bbox.x_max(), 40.0);
        assert_eq!(bbox.y_max(), 60.0);
        assert_eq!(bbox.width(), 30.0);
        assert_eq!(bbox.height(), 40.0);
    }

    /// An empty box must not leak infinities into downstream arithmetic.
    #[test]
    fn reports_zero_for_an_empty_box() {
        let bbox = BoundingBox::new(Vec::new());
        assert_eq!(bbox.x_min(), 0.0);
        assert_eq!(bbox.y_max(), 0.0);
    }
}
