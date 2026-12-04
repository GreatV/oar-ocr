//! Two-dimensional arithmetic used by contour geometry and reading-order projection.
use std::ops::{Add, Div, Mul, Sub};

/// A two-dimensional vector in image coordinates.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Vector2<T> {
    pub x: T,
    pub y: T,
}

impl<T> Vector2<T> {
    pub fn new(x: T, y: T) -> Self {
        Self { x, y }
    }

    pub fn map<U>(self, f: impl Fn(T) -> U) -> Vector2<U> {
        Vector2::new(f(self.x), f(self.y))
    }
}

impl<T: Add<Output = T>> Add for Vector2<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl<T: Sub<Output = T>> Sub for Vector2<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl<T: Copy + Mul<Output = T>> Mul<T> for Vector2<T> {
    type Output = Self;
    fn mul(self, scale: T) -> Self {
        Self::new(self.x * scale, self.y * scale)
    }
}

impl Div<f64> for Vector2<f64> {
    type Output = Self;
    fn div(self, scale: f64) -> Self {
        Self::new(self.x / scale, self.y / scale)
    }
}

impl<T: Copy + Mul<Output = T> + Add<Output = T>> Vector2<T> {
    pub fn dot(self, other: Self) -> T {
        self.x * other.x + self.y * other.y
    }
}

impl Vector2<f32> {
    pub fn norm(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn perp(self, other: Self) -> f32 {
        self.x * other.y - self.y * other.x
    }
}

impl Vector2<f64> {
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
}
