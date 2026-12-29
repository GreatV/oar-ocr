//! Unified layout-first document parser: detect layout (PP-DocLayout v2/v3),
//! then crop and recognize each region with a pluggable backend into structured
//! results. The layout source supplies the regions in reading order.
//!
//! Supported backends include PaddleOCR-VL, HunyuanOCR, GLM-OCR, MinerU2.5,
//! MonkeyOCRv2, OvisOCR2, and MinerU-Diffusion.
//!
//! The `doc_parser` example exposes the layout-first PaddleOCR-VL and GLM-OCR
//! paths. For reference-quality full-page parsing, prefer HunyuanOCR's native
//! page prompt and the MinerU models' native two-step extraction pipeline.

use crate::api::error::Error;
use crate::api::generation::GenerationOptions;
use crate::document::geometry::BoundingBox;
use crate::document::page::ParseDiagnostic;
use crate::document::structure::{
    LayoutElement, LayoutElementType, StructureResult, TableResult, TableType,
};
use crate::pipeline::geometry::{
    calculate_overlap_ratio, calculate_projection_overlap_ratio, crop_margin,
};
use crate::pipeline::layout::{LayoutShapeMode, LayoutSource};
use crate::pipeline::page_rectify::PageCorrection;
use crate::render::table::convert_otsl_to_html_with_options;
use crate::render::text::{self, truncate_repetitive_content};
use image::RgbImage;
use image::{Rgb, imageops};
use std::borrow::Cow;
use std::sync::Arc;

pub use crate::api::recognition::{
    AuxiliaryLabelAction, AuxiliaryLabelRule, DocParserOptions, DocParserProfile,
    EmptyLayoutBehavior, FormulaNumberComposition, RecognitionBackend, RecognitionTask,
    RegionErrorBehavior,
};

#[derive(Debug)]
pub(crate) struct ParsedPage {
    pub structure: StructureResult,
    pub diagnostics: Vec<ParseDiagnostic>,
    pub raw_output: Option<String>,
    pub width: u32,
    pub height: u32,
}

/// Configuration for the unified document parser.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DocParserConfig {
    /// Adds extra padding around each detected region before cropping.
    pub crop_pad_ratio: f32,
    /// Maximum tokens for generation per region.
    pub max_tokens: usize,
    /// Drops header/footer/aside/number regions early to reduce recognition calls.
    pub skip_auxiliary_regions: bool,
    /// Drops PP-DocBlockLayout regions (if present).
    pub skip_region_blocks: bool,
    /// Labels to ignore when converting to markdown.
    pub markdown_ignore_labels: Vec<String>,
    /// Centre captions and tables with inline HTML in markdown output, as the
    /// PaddleOCR-VL reference does.
    pub markdown_pretty: bool,
}

impl DocParserConfig {
    /// Set extra padding ratio added around each detected region before cropping.
    pub fn with_crop_pad_ratio(mut self, ratio: f32) -> Self {
        self.crop_pad_ratio = ratio;
        self
    }

    /// Set the maximum generated tokens per region.
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set whether to skip auxiliary regions (headers, footers, asides, numbers).
    pub fn with_skip_auxiliary_regions(mut self, skip: bool) -> Self {
        self.skip_auxiliary_regions = skip;
        self
    }

    /// Set whether to drop PP-DocBlockLayout region blocks.
    pub fn with_skip_region_blocks(mut self, skip: bool) -> Self {
        self.skip_region_blocks = skip;
        self
    }

    /// Set labels to ignore when rendering markdown.
    pub fn with_markdown_ignore_labels(mut self, labels: Vec<String>) -> Self {
        self.markdown_ignore_labels = labels;
        self
    }

    /// Set whether to use inline HTML alignment in markdown output.
    pub fn with_markdown_pretty(mut self, pretty: bool) -> Self {
        self.markdown_pretty = pretty;
        self
    }
}

impl Default for DocParserConfig {
    fn default() -> Self {
        Self {
            // Keep detected region bounds unchanged by default.
            crop_pad_ratio: 0.0,
            max_tokens: 4096,
            skip_auxiliary_regions: true,
            skip_region_blocks: true,
            markdown_ignore_labels: crate::render::markdown::default_markdown_ignore_labels(),
            markdown_pretty: true,
        }
    }
}

/// Unified document parser combining layout detection with recognition backend.
pub struct DocParser<'a, B: RecognitionBackend + ?Sized> {
    backend: &'a B,
    config: DocParserConfig,
    config_override: Option<DocParserConfig>,
    options: DocParserOptions,
    profile: DocParserProfile,
    region_batch_size: usize,
    page_preprocessor: Option<std::panic::AssertUnwindSafe<&'a dyn crate::PagePreprocessor>>,
}

impl<'a, B: RecognitionBackend + ?Sized> DocParser<'a, B> {
    /// Create a new document parser with the given backend.
    pub fn new(backend: &'a B) -> Self {
        Self::build(backend, None)
    }

    /// Create a document parser with an explicit six-field configuration.
    pub fn with_config(backend: &'a B, config: DocParserConfig) -> Self {
        Self::build(backend, Some(config))
    }

    fn build(backend: &'a B, config_override: Option<DocParserConfig>) -> Self {
        let mut parser = Self {
            backend,
            config: DocParserConfig::default(),
            config_override,
            options: DocParserOptions::default(),
            profile: DocParserProfile::default(),
            region_batch_size: backend.recommended_region_batch_size().max(1),
            page_preprocessor: None,
        };
        parser.resolve_options();
        parser
    }

    /// Apply document overrides above the backend profile and explicit config.
    pub fn with_options(mut self, options: DocParserOptions) -> Self {
        self.options = self.options.merge(&options);
        self.resolve_options();
        self
    }

    /// Set the page transform applied before layout detection.
    pub fn with_page_preprocessor(mut self, preprocessor: &'a dyn crate::PagePreprocessor) -> Self {
        self.page_preprocessor = Some(std::panic::AssertUnwindSafe(preprocessor));
        self
    }

    fn resolve_options(&mut self) {
        let mut profile = self
            .options
            .profile
            .clone()
            .unwrap_or_else(|| self.backend.doc_parser_profile());
        if self.options.profile.is_none()
            && self.options.merge_labels.is_none()
            && !self.backend.merge_adjacent_text_regions()
        {
            profile.merge_labels.clear();
        }
        if let Some(config) = &self.config_override {
            profile.crop_pad_ratio = config.crop_pad_ratio;
            profile.max_tokens = config.max_tokens;
            profile.skip_auxiliary_regions = config.skip_auxiliary_regions;
            profile.skip_region_blocks = config.skip_region_blocks;
            profile.markdown_ignore_labels = config.markdown_ignore_labels.clone();
            profile.markdown_pretty = config.markdown_pretty;
        }
        self.options.apply(&mut profile);
        self.config = DocParserConfig {
            crop_pad_ratio: profile.crop_pad_ratio,
            max_tokens: profile.max_tokens,
            skip_auxiliary_regions: profile.skip_auxiliary_regions,
            skip_region_blocks: profile.skip_region_blocks,
            markdown_ignore_labels: profile.markdown_ignore_labels.clone(),
            markdown_pretty: profile.markdown_pretty,
        };
        self.profile = profile;
    }

    fn skips_auxiliary(&self, label: &str, kind: LayoutElementType) -> bool {
        if let Some(skip) = self.options.skip_auxiliary_regions {
            return skip && is_auxiliary_element(kind);
        }
        if let Some(rules) = &self.options.auxiliary_labels
            && let Some(rule) = rules.iter().find(|rule| rule.label == label)
        {
            return rule.action == AuxiliaryLabelAction::Drop;
        }
        if let Some(config) = &self.config_override {
            return config.skip_auxiliary_regions && is_auxiliary_element(kind);
        }
        match self
            .profile
            .auxiliary_labels
            .iter()
            .find(|rule| rule.label == label)
        {
            Some(rule) => rule.action == AuxiliaryLabelAction::Drop,
            None => self.profile.skip_auxiliary_regions && is_auxiliary_element(kind),
        }
    }

    fn crop_region(
        &self,
        correction: Option<&PageCorrection>,
        image: &RgbImage,
        bbox: &BoundingBox,
        polygon: Option<&BoundingBox>,
        figures: Option<(&super::table_figures::TableFigures, usize)>,
    ) -> Result<RgbImage, Error> {
        let bounds = [bbox.x_min(), bbox.y_min(), bbox.x_max(), bbox.y_max()].map(f64::from);
        let polygon = polygon.filter(|_| self.profile.crop.shape_mode != LayoutShapeMode::Rect);
        match correction {
            Some(PageCorrection::Homography(homography)) => {
                let shape = region_shape(bounds, polygon);
                if let Some((mut crop, matrix)) =
                    super::page_rectify::rectify_shape_crop(image, &shape, homography)
                {
                    if let Some((figures, index)) = figures {
                        figures.paint_projected(index, &mut crop, &matrix);
                    }
                    return Ok(crop);
                }
                // A degenerate rectified region falls back to the plain crop.
            }
            Some(&PageCorrection::Rot90(turns)) => {
                let (crop, origin) = super::crop::crop_with_polygon_origin(
                    image,
                    bounds,
                    polygon,
                    &self.profile.crop,
                )?;
                let (width, height) = crop.dimensions();
                let mut turned = super::page_rectify::rotate_quarter_turns(&crop, turns);
                if let Some((figures, index)) = figures {
                    let shift = [
                        [1., 0., -f64::from(origin[0])],
                        [0., 1., -f64::from(origin[1])],
                        [0., 0., 1.],
                    ];
                    let matrix = super::page_rectify::mul(
                        &super::page_rectify::rot90_matrix(turns, width, height),
                        &shift,
                    );
                    figures.paint_projected(index, &mut turned, &matrix);
                }
                return Ok(turned);
            }
            None => {}
        }
        super::crop::crop_with_polygon_and_paint(
            image,
            bounds,
            polygon,
            &self.profile.crop,
            |crop, origin| {
                if let Some((figures, index)) = figures {
                    figures.paint(index, crop, origin);
                }
            },
        )
    }

    fn empty_layout_result(
        &self,
        input_path: Arc<str>,
        index: usize,
        image: Cow<'_, RgbImage>,
        raw_output: Option<String>,
        diagnostics: Vec<ParseDiagnostic>,
    ) -> Result<ParsedPage, Error> {
        let (width, height) = image.dimensions();
        let result = match self.profile.empty_layout {
            EmptyLayoutBehavior::Empty => StructureResult::new(input_path, index),
            EmptyLayoutBehavior::FullPageOcr => {
                self.recognize_full_image(input_path, index, image.into_owned())?
            }
        };
        Ok(ParsedPage {
            structure: result,
            diagnostics,
            raw_output,
            width,
            height,
        })
    }

    /// Render recognized regions with this parser's document settings.
    pub fn render_markdown(&self, result: &StructureResult) -> String {
        self.render_with_size(result, None)
    }

    pub(crate) fn render_with_size(
        &self,
        result: &StructureResult,
        size: Option<(u32, u32)>,
    ) -> String {
        let mut ignored = self.config.markdown_ignore_labels.clone();
        if self.options.markdown_ignore_labels.is_none()
            && (self.options.auxiliary_labels.is_some() || self.config_override.is_none())
        {
            for rule in &self.profile.auxiliary_labels {
                match rule.action {
                    AuxiliaryLabelAction::HideAtRender if !ignored.contains(&rule.label) => {
                        ignored.push(rule.label.clone())
                    }
                    AuxiliaryLabelAction::Recognize => ignored.retain(|label| label != &rule.label),
                    _ => {}
                }
            }
        }
        if let Some(markdown) = self.backend.page_markdown(
            &result.layout_elements,
            size,
            &ignored,
            self.profile.formula_numbers,
        ) {
            return markdown;
        }
        let mut projected = std::borrow::Cow::Borrowed(result.layout_elements.as_slice());
        if self.profile.table_figure_tokens {
            let figures = super::table_figures::TableFigures::new(&projected);
            ignored.push(crate::render::table::TABLE_FIGURE_LABEL.into());
            for (index, element) in projected.to_mut().iter_mut().enumerate() {
                if figures.absorbed(index) {
                    element.label = Some(crate::render::table::TABLE_FIGURE_LABEL.into());
                }
            }
        }
        let elements = crate::render::markdown::assembly::compose_formula_numbers(
            &projected,
            self.profile.formula_numbers,
        );
        crate::render::markdown::to_markdown_with_style(
            &elements,
            &ignored,
            self.config.markdown_pretty,
            &self.profile.render_style,
        )
    }

    /// Set the maximum number of regions decoded concurrently. A value of zero
    /// is treated as one. Compatible jobs may wait in a larger mixed-task queue.
    ///
    /// The backend recommends the initial batch size. Supported Metal region
    /// decoders share decoder projections across active crops of different sizes.
    pub fn with_region_batch_size(mut self, size: usize) -> Self {
        self.region_batch_size = size.max(1);
        self
    }

    /// Return the configured cropped-region batch size.
    pub fn region_batch_size(&self) -> usize {
        self.region_batch_size
    }

    /// Returns a reference to the parser's configuration.
    pub fn config(&self) -> &DocParserConfig {
        &self.config
    }

    /// Parse a document image using layout-first pipeline.
    ///
    /// `layout` is any [`LayoutSource`]: [`PpDocLayout`](crate::PpDocLayout),
    /// which runs on Candle like the rest of this crate, or a detector of your
    /// own. Its regions are used in the order returned.
    pub fn parse<L: LayoutSource + ?Sized>(
        &self,
        layout: &L,
        image: RgbImage,
    ) -> Result<StructureResult, Error> {
        self.parse_with_path(layout, "<memory>", 0, image)
    }

    /// Parse a document image without layout detection (single full-image OCR).
    ///
    /// Use this for end-to-end models that handle layout internally.
    /// For models requiring separate layout detection, use [`parse`](Self::parse) instead.
    pub fn parse_without_layout(&self, image: RgbImage) -> Result<StructureResult, Error> {
        let image = super::page_preprocessing::prepare_page(
            Cow::Owned(image),
            self.page_preprocessor
                .as_ref()
                .map(|hook| hook.0)
                .or_else(|| self.backend.page_preprocessor()),
        )?;
        self.recognize_full_image("<memory>".into(), 0, image.into_owned())
    }

    /// Parse a document image with source path information.
    pub fn parse_with_path<L: LayoutSource + ?Sized>(
        &self,
        layout: &L,
        input_path: impl Into<Arc<str>>,
        index: usize,
        image: RgbImage,
    ) -> Result<StructureResult, Error> {
        self.parse_with_path_image(layout, input_path.into(), index, Cow::Owned(image))
            .map(|parsed| parsed.structure)
    }

    pub(crate) fn parse_image<L: LayoutSource + ?Sized>(
        &self,
        layout: &L,
        image: &RgbImage,
    ) -> Result<ParsedPage, Error> {
        self.parse_with_path_image(layout, "<memory>".into(), 0, Cow::Borrowed(image))
    }

    fn parse_with_path_image<L: LayoutSource + ?Sized>(
        &self,
        layout: &L,
        input_path: Arc<str>,
        index: usize,
        image: Cow<'_, RgbImage>,
    ) -> Result<ParsedPage, Error> {
        let image = super::page_preprocessing::prepare_page(
            image,
            self.page_preprocessor
                .as_ref()
                .map(|hook| hook.0)
                .or_else(|| self.backend.page_preprocessor()),
        )?;
        let (page_w, page_h) = (image.width() as f32, image.height() as f32);

        let mut prediction = match &self.profile.layout {
            Some(options) => layout.detect_with_options(&image, options)?,
            // Crop rectification needs the page deformation, which the
            // rectangles alone do not carry.
            None if self.profile.layout_deform.enabled => layout.detect_prediction(&image)?,
            None => layout.detect(&image)?.into(),
        };
        let correction = prediction
            .page_deformation
            .filter(|_| self.profile.layout_deform.enabled)
            .and_then(|deformation| {
                super::page_rectify::plan_page_correction(
                    (image.height(), image.width()),
                    &deformation,
                    &self.profile.layout_deform,
                )
            });
        let table_figure_pool = self.profile.table_figure_tokens.then(|| {
            prediction
                .detections
                .elements
                .iter()
                .map(|element| {
                    LayoutElement::new(
                        element.bbox.clone(),
                        LayoutElementType::from_label(&element.element_type),
                        element.score,
                    )
                    .with_label(element.element_type.clone())
                })
                .collect::<Vec<_>>()
        });
        super::geometry::layout_filter::filter_document_layout(
            &mut prediction,
            self.profile.layout.as_ref().unwrap_or(&Default::default()),
        );
        if self
            .profile
            .layout
            .as_ref()
            .is_some_and(|options| options.split_formula)
        {
            super::formula_split::split_formulas(&image, &mut prediction);
        }
        let detected = prediction.detections.elements;
        let mut polygons = Vec::with_capacity(detected.len());
        let mut crop_polygons = prediction.polygons.into_iter();

        // Step 2: Filter and prepare elements
        let mut elements: Vec<LayoutElement> = Vec::with_capacity(detected.len());
        for element in detected {
            let polygon = crop_polygons.next().flatten();
            let element_type = LayoutElementType::from_label(&element.element_type);
            if self.config.skip_region_blocks && element_type == LayoutElementType::Region {
                continue;
            }
            if self.skips_auxiliary(&element.element_type, element_type) {
                continue;
            }

            elements.push(
                LayoutElement::new(element.bbox, element_type, element.score)
                    .with_label(element.element_type),
            );
            polygons.push(polygon);
        }

        if elements.is_empty() {
            return self.empty_layout_result(
                input_path,
                index,
                image,
                prediction.raw_output,
                prediction.diagnostics,
            );
        }

        // A backend may refine detector order using its trained page protocol.
        // Invalid predictions preserve every region and report a diagnostic.
        let mut diagnostics = prediction.diagnostics;
        if elements.len() > 1
            && let Some(order) =
                self.backend
                    .predict_reading_order(&image, &elements, self.config.max_tokens)?
        {
            let mut sorted_ids = order.clone();
            sorted_ids.sort_unstable();
            if sorted_ids.iter().copied().eq(0..elements.len()) {
                let mut slots: Vec<_> = elements.into_iter().map(Some).collect();
                polygons = order.iter().map(|&i| polygons[i].clone()).collect();
                elements = order
                    .into_iter()
                    .map(|index| slots[index].take().expect("validated permutation"))
                    .collect();
            } else {
                diagnostics.push(ParseDiagnostic {
                    block_index: None,
                    stage: "reading_order".into(),
                    message: "Invalid reading-order permutation; retained detector order".into(),
                });
            }
        }
        let mut sorted_elements = elements;
        assign_order_indices(&mut sorted_elements);

        // Step 4: Recognize each element with adjacent text-block merging.
        //
        // Vertically stack compatible adjacent text crops before recognition.
        // This improves recognition quality for fragmented detections.
        let merge_groups = if !self.profile.merge_labels.is_empty() {
            // A corrected page groups regions by where they land after the
            // correction; the elements keep their page coordinates.
            let merge_elements = match &correction {
                Some(correction) => Cow::Owned(
                    sorted_elements
                        .iter()
                        .zip(&polygons)
                        .map(|(element, polygon)| {
                            let polygon = polygon
                                .as_ref()
                                .filter(|_| self.profile.crop.shape_mode != LayoutShapeMode::Rect);
                            let b = &element.bbox;
                            let shape = region_shape(
                                [b.x_min(), b.y_min(), b.x_max(), b.y_max()].map(f64::from),
                                polygon,
                            );
                            let transform = correction.transform();
                            let points: Vec<_> = shape
                                .iter()
                                .map(|&p| super::page_rectify::project(&transform, p))
                                .collect();
                            let axis = |a: usize, f: fn(f64, f64) -> f64, init: f64| {
                                points.iter().map(|p| p[a]).fold(init, f) as f32
                            };
                            let mut projected = element.clone();
                            projected.bbox = BoundingBox::from_coords(
                                axis(0, f64::min, f64::INFINITY),
                                axis(1, f64::min, f64::INFINITY),
                                axis(0, f64::max, f64::NEG_INFINITY),
                                axis(1, f64::max, f64::NEG_INFINITY),
                            );
                            projected
                        })
                        .collect::<Vec<_>>(),
                ),
                None => Cow::Borrowed(sorted_elements.as_slice()),
            };
            compute_adjacent_text_merge_groups_with_profile(&merge_elements, &self.profile)
        } else {
            Vec::new()
        };
        let group_by_first: std::collections::HashMap<_, _> = merge_groups
            .into_iter()
            .map(|group| (group.indices[0], group))
            .collect();
        let mut merged = vec![false; sorted_elements.len()];

        type Job<'a> = (usize, RgbImage, RecognitionTask, &'a str);
        let mixed_limit = (self.region_batch_size > 1)
            .then(|| self.backend.mixed_task_batch_limit(self.region_batch_size))
            .flatten();
        let queue_limit = mixed_limit.unwrap_or(self.region_batch_size);
        let mut queues = std::collections::BTreeMap::new();
        let max_pending_jobs =
            mixed_limit.unwrap_or_else(|| self.region_batch_size.saturating_mul(8).max(8));
        let mut pending = 0;
        let mut generated_by_element: Vec<_> = (0..sorted_elements.len()).map(|_| None).collect();
        let mut flush = |(_, budget, _), mut jobs: Vec<Job<'_>>| -> Result<(), Error> {
            if mixed_limit.is_some() {
                // Start expensive tables first, including on fixed CUDA graphs.
                jobs.sort_by_key(|(_, img, task, _)| {
                    std::cmp::Reverse((
                        *task == RecognitionTask::Table,
                        u64::from(img.width()) * u64::from(img.height()),
                    ))
                });
            }
            let (indices, images, tasks, labels): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) =
                jobs.into_iter().collect();
            let mut options = GenerationOptions::new(budget);
            if mixed_limit.is_some() {
                options = options.with_region_batch_size(self.region_batch_size);
            }
            let results = self
                .backend
                .recognize_labeled_batch_with_options(images, &tasks, &labels, &options)?;
            if results.len() != indices.len() {
                return Err(Error::invalid_input(format!(
                    "recognition backend returned {} results for {} inputs",
                    results.len(),
                    indices.len()
                )));
            }
            for ((index, task), result) in indices.into_iter().zip(tasks).zip(results) {
                generated_by_element[index] = Some((task, result));
            }
            Ok(())
        };
        let table_figures = table_figure_pool
            .as_ref()
            .map(|pool| super::table_figures::TableFigures::from_pool(&sorted_elements, pool));
        for (idx, element) in sorted_elements.iter().enumerate() {
            if merged[idx] {
                continue;
            }

            // Determine task for element
            let label = element
                .label
                .as_deref()
                .unwrap_or(element.element_type.as_str());
            let Some(task) = self
                .backend
                .recognition_task_for_label(label, task_for_element_type(element.element_type))
            else {
                continue;
            };
            // Backends that cannot read charts leave those regions
            // unrecognized; the element stays in the document without text
            // rather than collecting whatever the model emits for a figure
            // its prompt tells it to ignore.
            if task == RecognitionTask::Chart && !self.backend.capabilities().supports_chart {
                continue;
            }

            let mut crop = |index: usize| {
                let bbox = &sorted_elements.get(index)?.bbox;
                let padded;
                let bbox = if self.config.crop_pad_ratio > 0.0 {
                    padded = pad_bbox(bbox, page_w, page_h, self.config.crop_pad_ratio);
                    &padded
                } else {
                    bbox
                };
                let custom = if correction.is_none() && self.config.crop_pad_ratio == 0. {
                    self.backend.crop_unrectified(
                        &image,
                        index,
                        &sorted_elements,
                        &polygons,
                        &self.profile.crop,
                    )
                } else {
                    None
                };
                custom
                    .unwrap_or_else(|| {
                        self.crop_region(
                            correction.as_ref(),
                            &image,
                            bbox,
                            polygons[index].as_ref(),
                            table_figures.as_ref().map(|figures| (figures, index)),
                        )
                    })
                    .inspect_err(|error| {
                        diagnostics.push(ParseDiagnostic {
                            block_index: Some(index),
                            stage: "crop".into(),
                            message: error.to_string(),
                        })
                    })
                    .ok()
            };
            let cropped = if let Some(group) = group_by_first.get(&idx) {
                let mut first_crop_pos = None;
                let mut crops = Vec::with_capacity(group.indices.len());
                let mut all_cropped = true;
                for &index in &group.indices {
                    if let Some(img) = crop(index) {
                        if index == idx {
                            first_crop_pos = Some(crops.len());
                        }
                        crops.push(img);
                    } else {
                        all_cropped = false;
                    }
                }
                if crops.is_empty() {
                    continue;
                }
                let width = crops.iter().map(RgbImage::width).max().unwrap_or(0);
                let height: u32 = crops.iter().map(RgbImage::height).sum();
                if all_cropped
                    && crops.len() > 1
                    && width > 0
                    && (height as f32 / width as f32) < 3.0
                {
                    for &index in &group.indices {
                        merged[index] = true;
                    }
                    Some(merge_images_vertically(&crops, &group.aligns))
                } else {
                    first_crop_pos.map(|pos| crops.swap_remove(pos))
                }
            } else {
                crop(idx)
            };
            let Some(mut cropped) = cropped else {
                continue;
            };

            // Apply preprocessing if needed
            if task == RecognitionTask::Formula
                && self.backend.capabilities().preprocess_formula_margin
            {
                cropped = crop_margin(&cropped);
            }

            let max_tokens = self
                .backend
                .region_token_budget(label, task)
                .map_or(self.config.max_tokens, |budget| {
                    budget.min(self.config.max_tokens)
                });
            let key = (
                mixed_limit.is_none().then_some(task),
                max_tokens,
                self.backend.recognition_batch_key(&cropped, task),
            );
            let queue: &mut Vec<_> = queues.entry(key).or_default();
            queue.push((idx, cropped, task, label));
            pending += 1;
            // Keep only nonempty queues. At the global crop cap, drain the fullest
            // queue, using the ordered batch key to break ties as before.
            let ready = if queue.len() == queue_limit {
                Some(key)
            } else if pending >= max_pending_jobs {
                queues
                    .iter()
                    .max_by_key(|(_, jobs)| jobs.len())
                    .map(|(&key, _)| key)
            } else {
                None
            };
            if let Some(key) = ready {
                let jobs = queues.remove(&key).expect("selected a pending batch");
                pending -= jobs.len();
                flush(key, jobs)?;
            }
        }
        for (key, jobs) in queues {
            flush(key, jobs)?;
        }

        let mut tables: Vec<TableResult> = Vec::new();
        let mut table_indices = Vec::new();
        for (idx, generated) in generated_by_element.into_iter().enumerate() {
            let Some((task, generated)) = generated else {
                continue;
            };
            let element = &mut sorted_elements[idx];
            let mut generated = match generated {
                Ok(value) => value,
                Err(error) if self.profile.region_errors == RegionErrorBehavior::KeepRegion => {
                    diagnostics.push(ParseDiagnostic {
                        block_index: Some(idx),
                        stage: "recognition".into(),
                        message: error.to_string(),
                    });
                    continue;
                }
                Err(error) => return Err(error),
            };
            if generated.trim().is_empty() {
                continue;
            }

            // Apply repetition truncation if needed. Table markup is
            // exempt: legitimate tables repeat identical rows well past
            // the threshold, and collapsing them yields invalid HTML.
            if let Some(options) = &self.profile.repetition {
                generated =
                    text::clean_repetition(&generated, task == RecognitionTask::Table, options);
            } else if self.backend.capabilities().truncate_repetitive_output
                && task != RecognitionTask::Table
            {
                generated = truncate_repetitive_content(&generated, 10, 10, 10);
            }

            // Apply post-processing based on task.
            //
            // Note: Table blocks should remain HTML/OTSL-derived HTML; do not run the text normalizer
            // on table markup.
            let label = element
                .label
                .as_deref()
                .unwrap_or(element.element_type.as_str());
            let processed = if let Some(native) = self
                .backend
                .postprocess_region_output(label, task, &generated)
            {
                native
            } else if task == RecognitionTask::Table {
                if self.backend.capabilities().table_output_is_otsl {
                    convert_otsl_to_html_with_options(&generated, &self.profile.table)
                } else {
                    generated.trim().to_string()
                }
            } else if task == RecognitionTask::Formula {
                text::format_formula_with_options(&generated, &self.profile.formula)
            } else if let Some(options) = &self.profile.delimiters {
                text::normalize_math_delimiters(&generated, options)
            } else {
                text::format_text(&generated)
            };

            if element.element_type == LayoutElementType::Table {
                table_indices.push(idx);
                tables.push(
                    TableResult::new(element.bbox.clone(), TableType::Unknown)
                        .with_html_structure(processed.clone()),
                );
            }

            element.text = Some(processed);
        }

        if let Some(figures) = &table_figures {
            for (&index, table) in table_indices.iter().zip(&mut tables) {
                if let Some(content) = sorted_elements[index].text.as_deref() {
                    let restored = figures.restore(index, content, &sorted_elements);
                    sorted_elements[index].text = Some(restored.clone());
                    table.html_structure = Some(restored);
                }
            }
        }

        if self.profile.render_style.normalize_bullets {
            let formulas = crate::render::markdown::assembly::compose_formula_numbers(
                &sorted_elements,
                self.profile.formula_numbers,
            );
            let projected = crate::render::markdown::assembly::prepare_text(
                &formulas,
                self.profile
                    .render_style
                    .merge_hyphenated_text
                    .then_some(crate::render::markdown::assembly::HyphenTarget::NextText),
                Some(crate::render::markdown::assembly::BulletAlignment {
                    page_width: page_w,
                    grid: self.profile.crop.coordinate_grid.unwrap_or(1000),
                    tolerance: 10.,
                }),
            );
            let numbered: Vec<_> = projected
                .iter()
                .filter(|element| {
                    element.label.as_deref() == Some("text")
                        && element.text.as_deref().is_some_and(|s| s.starts_with("- "))
                })
                .filter_map(|element| element.order_index)
                .collect();
            for element in &mut sorted_elements {
                if element
                    .order_index
                    .is_some_and(|index| numbered.contains(&index))
                    && element.label.as_deref() == Some("text")
                    && !element.text.as_deref().unwrap_or("").starts_with("- ")
                {
                    element.text = Some(format!("- {}", element.text.as_deref().unwrap_or("")));
                }
            }
        }

        let result = StructureResult::new(input_path, index)
            .with_layout_elements(sorted_elements)
            .with_tables(tables);
        Ok(ParsedPage {
            structure: result,
            diagnostics,
            raw_output: prediction.raw_output,
            width: page_w as u32,
            height: page_h as u32,
        })
    }

    /// Parse a document and convert to markdown.
    ///
    /// Uses [`DocParserConfig::markdown_ignore_labels`] and
    /// [`DocParserConfig::markdown_pretty`].
    pub fn parse_to_markdown<L: LayoutSource + ?Sized>(
        &self,
        layout: &L,
        image: RgbImage,
    ) -> Result<String, Error> {
        let result = self.parse_with_path_image(layout, "<memory>".into(), 0, Cow::Owned(image))?;
        Ok(self.render_with_size(&result.structure, Some((result.width, result.height))))
    }

    fn recognize_full_image(
        &self,
        input_path: Arc<str>,
        index: usize,
        image: RgbImage,
    ) -> Result<StructureResult, Error> {
        let (page_w, page_h) = (image.width() as f32, image.height() as f32);
        let text = self.backend.recognize_with_options(
            image,
            RecognitionTask::Ocr,
            &GenerationOptions::new(self.config.max_tokens),
        )?;
        let element = LayoutElement::new(
            BoundingBox::from_coords(0.0, 0.0, page_w, page_h),
            LayoutElementType::Text,
            1.0,
        )
        .with_label("text")
        .with_text(text.trim());
        Ok(StructureResult::new(input_path, index).with_layout_elements(vec![element]))
    }
}

fn is_auxiliary_element(element_type: LayoutElementType) -> bool {
    matches!(
        element_type,
        LayoutElementType::Number
            | LayoutElementType::Footnote
            | LayoutElementType::Header
            | LayoutElementType::HeaderImage
            | LayoutElementType::Footer
            | LayoutElementType::FooterImage
            | LayoutElementType::AsideText
    )
}

fn task_for_element_type(element_type: LayoutElementType) -> Option<RecognitionTask> {
    match element_type {
        LayoutElementType::Table => Some(RecognitionTask::Table),
        LayoutElementType::Chart => Some(RecognitionTask::Chart),
        LayoutElementType::Formula => Some(RecognitionTask::Formula),
        // Skip pure visual regions
        LayoutElementType::Image
        | LayoutElementType::HeaderImage
        | LayoutElementType::FooterImage
        | LayoutElementType::Seal => None,
        _ => Some(RecognitionTask::Ocr),
    }
}

/// The shape a corrected crop is framed by: the detector polygon, or the
/// rectangle corners of the truncated bounds (PaddleX `_region_shape`).
fn region_shape(bounds: [f64; 4], polygon: Option<&BoundingBox>) -> Vec<[f64; 2]> {
    match polygon {
        Some(polygon) if polygon.points.len() >= 3 => polygon
            .points
            .iter()
            .map(|p| [f64::from(p.x), f64::from(p.y)])
            .collect(),
        _ => {
            let [x1, y1, x2, y2] = bounds.map(f64::trunc);
            vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        }
    }
}

fn pad_bbox(bbox: &BoundingBox, page_w: f32, page_h: f32, pad_ratio: f32) -> BoundingBox {
    let x1 = bbox.x_min();
    let y1 = bbox.y_min();
    let x2 = bbox.x_max();
    let y2 = bbox.y_max();
    let w = (x2 - x1).max(1.0);
    let h = (y2 - y1).max(1.0);
    let pad_x = w * pad_ratio;
    let pad_y = h * pad_ratio;

    BoundingBox::from_coords(
        (x1 - pad_x).max(0.0),
        (y1 - pad_y).max(0.0),
        (x2 + pad_x).min(page_w),
        (y2 + pad_y).min(page_h),
    )
}

fn assign_order_indices(elements: &mut [LayoutElement]) {
    let mut order_index = 1u32;
    for element in elements.iter_mut() {
        if should_have_order_index(element.element_type) {
            element.order_index = Some(order_index);
            order_index += 1;
        }
    }
}

fn should_have_order_index(element_type: LayoutElementType) -> bool {
    matches!(
        element_type,
        LayoutElementType::Text
            | LayoutElementType::Content
            | LayoutElementType::Abstract
            | LayoutElementType::DocTitle
            | LayoutElementType::ParagraphTitle
            | LayoutElementType::Table
            | LayoutElementType::Image
            | LayoutElementType::Chart
            | LayoutElementType::Formula
            | LayoutElementType::Seal
            | LayoutElementType::Reference
            | LayoutElementType::ReferenceContent
            | LayoutElementType::List
            | LayoutElementType::FigureTitle
            | LayoutElementType::TableTitle
            | LayoutElementType::ChartTitle
            | LayoutElementType::FigureTableChartTitle
    )
}

/// Horizontal alignment of two successive crops in a stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeAlign {
    Left,
    Right,
    Center,
}

#[derive(Debug, Clone)]
struct MergeGroup {
    indices: Vec<usize>,
    aligns: Vec<MergeAlign>,
}

fn merge_images_vertically(images: &[RgbImage], aligns: &[MergeAlign]) -> RgbImage {
    if images.is_empty() {
        return RgbImage::new(0, 0);
    }
    if images.len() == 1 {
        return images[0].clone();
    }

    // Resolve each tile's final canvas coordinates in O(N) integer math so the
    // output buffer is allocated once and every tile is copied once.
    let mut xs = vec![0i64; images.len()];
    let mut ys = vec![0i64; images.len()];
    let mut cur_w = images[0].width();
    let mut cur_h = images[0].height();
    for (i, img) in images.iter().enumerate().skip(1) {
        let align = aligns.get(i - 1).copied().unwrap_or(MergeAlign::Center);
        let next_w = cur_w.max(img.width());
        let (shift_prev, x_cur) = match align {
            MergeAlign::Center => (
                ((next_w - cur_w) / 2) as i64,
                ((next_w - img.width()) / 2) as i64,
            ),
            MergeAlign::Right => ((next_w - cur_w) as i64, (next_w - img.width()) as i64),
            MergeAlign::Left => (0, 0),
        };
        if shift_prev != 0 {
            for x in &mut xs[..i] {
                *x += shift_prev;
            }
        }
        xs[i] = x_cur;
        ys[i] = cur_h as i64;
        cur_w = next_w;
        cur_h += img.height();
    }

    let mut merged = RgbImage::from_pixel(cur_w, cur_h, Rgb([255, 255, 255]));
    for (img, (x, y)) in images.iter().zip(xs.into_iter().zip(ys)) {
        imageops::overlay(&mut merged, img, x, y);
    }
    merged
}

fn compute_adjacent_text_merge_groups_with_profile(
    elements: &[LayoutElement],
    profile: &DocParserProfile,
) -> Vec<MergeGroup> {
    // Keep semantic regions in the sequence and apply the configured merge labels.
    const NON_MERGE_LABELS: [&str; 6] = [
        "image",
        "header_image",
        "footer_image",
        "seal",
        "table",
        "chart",
    ];

    let candidates = elements.iter().enumerate().filter_map(|(idx, element)| {
        let label = element.label.as_deref().unwrap_or("");
        let blocked = profile.merge_blocker_labels.as_ref().map_or_else(
            || NON_MERGE_LABELS.contains(&label),
            |labels| labels.iter().any(|v| v == label),
        );
        (!blocked).then_some(idx)
    });

    let alignment = |prev_idx: usize, idx: usize| {
        let prev = &elements[prev_idx];
        let curr = &elements[idx];
        let label = curr.label.as_deref().unwrap_or("");
        if prev.label.as_deref().unwrap_or("") != label
            || !profile.merge_labels.iter().any(|v| v == label)
        {
            return None;
        }
        let (a, b) = (&prev.bbox, &curr.bbox);
        let (ax, ay, ar, ab) = (a.x_min(), a.y_min(), a.x_max(), a.y_max());
        let (bx, by, br, bb) = (b.x_min(), b.y_min(), b.x_max(), b.y_max());
        let overlap = calculate_projection_overlap_ratio(b, a, "horizontal", "union");
        if overlap == 0.0 && bx > ar && by < ab && bx - ar < (ar - ax).max(br - bx).max(0.0) * 0.3 {
            return Some(MergeAlign::Center);
        }
        let left = (bx - ax).abs() <= 5.0;
        let right = (br - ar).abs() <= 5.0;
        let vertical =
            overlap > 0.0 && bb >= ay && (by - ab).abs() < (ab - ay).max(bb - by).max(0.0) * 0.5;
        if !vertical || left == right {
            return None;
        }
        let bounds = BoundingBox::from_coords(ax.min(bx), ay.min(by), ar.max(br), ab.max(bb));
        let intersects_other = elements.iter().enumerate().any(|(i, other)| {
            let label = other
                .label
                .as_deref()
                .unwrap_or(other.element_type.as_str());
            i != prev_idx
                && i != idx
                && profile
                    .merge_blocker_labels
                    .as_ref()
                    .is_none_or(|labels| labels.iter().any(|v| v == label))
                && calculate_overlap_ratio(&bounds, &other.bbox, "union") > 0.0
        });
        intersects_other.then_some(if left {
            MergeAlign::Left
        } else {
            MergeAlign::Right
        })
    };

    let mut groups: Vec<MergeGroup> = Vec::new();
    let mut previous = None;
    for idx in candidates {
        if let Some(prev) = previous
            && let Some(align) = alignment(prev, idx)
        {
            match groups.last_mut() {
                Some(group) if group.indices.last() == Some(&prev) => {
                    group.indices.push(idx);
                    group.aligns.push(align);
                }
                _ => groups.push(MergeGroup {
                    indices: vec![prev, idx],
                    aligns: vec![align],
                }),
            }
        }
        previous = Some(idx);
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::recognition::BackendCapabilities;
    use crate::layout::{LayoutDetectionElement, StaticLayout};
    use std::cell::{Cell, RefCell};

    #[derive(Default)]
    struct MockBackend {
        crops: RefCell<Vec<RgbImage>>,
        batch_sizes: RefCell<Vec<usize>>,
        keys_seen: Cell<usize>,
        first_flush_at: Cell<Option<usize>>,
        native_batch: bool,
        fail_batch: bool,
        table_echo: bool,
        no_chart: bool,
    }

    impl RecognitionBackend for MockBackend {
        fn recognition_task_for_label(
            &self,
            label: &str,
            suggested: Option<RecognitionTask>,
        ) -> Option<RecognitionTask> {
            if self.table_echo && label == "seal" {
                Some(RecognitionTask::Ocr)
            } else {
                suggested
            }
        }

        fn recognize(
            &self,
            image: RgbImage,
            task: RecognitionTask,
            _max_tokens: usize,
        ) -> Result<String, Error> {
            assert!(
                !self.native_batch && !self.fail_batch,
                "native batch hook expected"
            );
            if self.no_chart {
                assert_ne!(task, RecognitionTask::Chart, "chart must be skipped");
                return Ok(format!("recognized {task:?}"));
            }
            let mut crops = self.crops.borrow_mut();
            crops.push(image);
            if self.table_echo {
                Ok(if task == RecognitionTask::Table {
                    format!(
                        "<table>\n{}</table>",
                        "<tr><td>[F2] [F3]</td><td>[F404]</td></tr>\n".repeat(12)
                    )
                } else {
                    "plain text\n".repeat(12)
                })
            } else {
                Ok(format!("region {}", crops.len()))
            }
        }

        fn recognize_batch(
            &self,
            images: Vec<RgbImage>,
            tasks: &[RecognitionTask],
            max_tokens: usize,
        ) -> crate::error::BatchResult<String> {
            if self.fail_batch {
                return Err(Error::Config {
                    message: "native batch failed".into(),
                });
            }
            if !self.native_batch {
                return Ok(images
                    .into_iter()
                    .zip(tasks)
                    .map(|(img, &task)| self.recognize(img, task, max_tokens))
                    .collect());
            }
            assert_eq!(images.len(), tasks.len());
            self.batch_sizes.borrow_mut().push(images.len());
            if self.first_flush_at.get().is_none() {
                self.first_flush_at.set(Some(self.keys_seen.get()));
            }
            Ok(images
                .into_iter()
                .map(|_| Ok("batched region".into()))
                .collect())
        }

        fn recognition_batch_key(&self, image: &RgbImage, _task: RecognitionTask) -> u64 {
            self.keys_seen.set(self.keys_seen.get() + 1);
            image.width() as u64
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                truncate_repetitive_output: self.table_echo,
                supports_chart: !self.no_chart,
                ..BackendCapabilities::default()
            }
        }
    }

    fn element(label: &str, x1: f32, y1: f32, x2: f32, y2: f32) -> LayoutDetectionElement {
        LayoutDetectionElement {
            bbox: BoundingBox::from_coords(x1, y1, x2, y2),
            element_type: label.to_string(),
            score: 0.9,
        }
    }

    #[test]
    fn backend_order_and_native_formatting_preserve_regions_and_code() {
        struct NativeBackend {
            invalid: bool,
            inference_error: bool,
        }
        impl RecognitionBackend for NativeBackend {
            fn recognize(
                &self,
                image: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                assert!(
                    image.pixels().any(|p| p.0 == [0; 3])
                        && image.pixels().any(|p| p.0 == [255; 3])
                );
                Ok("```\n    a_____b....c\n```".into())
            }
            fn predict_reading_order(
                &self,
                _: &RgbImage,
                _: &[LayoutElement],
                _: usize,
            ) -> Result<Option<Vec<usize>>, Error> {
                if self.inference_error {
                    return Err(Error::Inference {
                        model_name: "test".into(),
                        context: "reading-order inference failed".into(),
                        source: Box::new(std::io::Error::other("device failure")),
                    });
                }
                Ok(Some(if self.invalid { vec![0, 0] } else { vec![1, 0] }))
            }
            fn doc_parser_profile(&self) -> DocParserProfile {
                DocParserProfile::default()
                    .with_layout(Some(crate::LayoutPostprocessOptions::default()))
                    .with_crop(
                        crate::pipeline::crop::CropOptions::default()
                            .with_shape_mode(crate::pipeline::layout::LayoutShapeMode::Poly),
                    )
            }
            fn merge_adjacent_text_regions(&self) -> bool {
                false
            }
            fn postprocess_region_output(
                &self,
                _: &str,
                _: RecognitionTask,
                raw: &str,
            ) -> Option<String> {
                Some(raw.to_string())
            }
        }
        struct PolygonLayout(StaticLayout);
        impl LayoutSource for PolygonLayout {
            fn detect(&self, image: &RgbImage) -> Result<crate::LayoutDetections, Error> {
                self.0.detect(image)
            }
            fn detect_with_options(
                &self,
                image: &RgbImage,
                _: &crate::LayoutPostprocessOptions,
            ) -> Result<crate::LayoutPrediction, Error> {
                Ok(crate::LayoutPrediction {
                    detections: self.detect(image)?,
                    polygons: vec![
                        Some(BoundingBox::from_coords(20., 10., 180., 90.)),
                        Some(BoundingBox::from_coords(20., 100., 180., 180.)),
                    ],
                    raw_output: Some("layout trace".into()),
                    ..Default::default()
                })
            }
        }
        let layout = PolygonLayout(StaticLayout::new(vec![
            element("text", 10., 10., 190., 90.),
            element("code", 10., 100., 190., 180.),
        ]));
        for invalid in [false, true] {
            let backend = NativeBackend {
                invalid,
                inference_error: false,
            };
            let ParsedPage {
                structure: output,
                diagnostics,
                raw_output,
                ..
            } = DocParser::new(&backend)
                .parse_image(&layout, &RgbImage::new(200, 200))
                .unwrap();
            assert_eq!(raw_output.as_deref(), Some("layout trace"));
            assert_eq!(
                output.layout_elements[0].label.as_deref(),
                Some(if invalid { "text" } else { "code" })
            );
            assert_eq!(
                output.layout_elements[0].text.as_deref(),
                Some("```\n    a_____b....c\n```")
            );
            assert_eq!(diagnostics.len(), usize::from(invalid));
            if invalid {
                assert_eq!(diagnostics[0].stage, "reading_order");
            }
        }
        let backend = NativeBackend {
            invalid: false,
            inference_error: true,
        };
        assert!(matches!(
            DocParser::new(&backend)
                .parse_image(&layout, &RgbImage::new(200, 200))
                .unwrap_err(),
            Error::Inference { .. }
        ));
        let formula = LayoutElement::new(
            BoundingBox::from_coords(0., 0., 100., 30.),
            LayoutElementType::Formula,
            1.,
        )
        .with_label("display_formula")
        .with_text("$$\nx=1\n$$");
        let number = LayoutElement::new(
            BoundingBox::from_coords(100., 0., 120., 30.),
            LayoutElementType::FormulaNumber,
            1.,
        )
        .with_label("formula_number")
        .with_text("(3)");
        let r1 = StructureResult::new("<memory>", 0)
            .with_layout_elements(vec![number.clone(), formula.clone()]);
        let parser = DocParser::new(&backend).with_options(
            DocParserOptions::default().with_formula_numbers(FormulaNumberComposition::AdjacentTag),
        );
        assert_eq!(parser.render_markdown(&r1), "$$\nx=1 \\tag{3}\n$$");
        assert_eq!(r1.layout_elements[1].text.as_deref(), Some("$$\nx=1\n$$"));
        let r2 = StructureResult::new("<memory>", 0).with_layout_elements(vec![formula, number]);
        assert_eq!(
            parser
                .with_options(
                    DocParserOptions::default()
                        .with_formula_numbers(FormulaNumberComposition::FollowingStarTag)
                )
                .render_markdown(&r2),
            "$$\nx=1\n \\tag*{(3)}$$"
        );
        assert_eq!(
            DocParser::new(&backend)
                .with_options(
                    DocParserOptions::default()
                        .with_formula_numbers(FormulaNumberComposition::SeparateParagraph)
                        .with_markdown_ignore_labels(Vec::new()),
                )
                .render_markdown(&r2),
            "$$\nx=1\n$$\n\n(3)"
        );
    }

    #[test]
    fn borrowed_backends_receive_native_region_labels_and_can_enable_seals() {
        struct LabeledBackend;
        impl RecognitionBackend for LabeledBackend {
            fn recognize(
                &self,
                _: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                panic!("labeled dispatch expected");
            }
            fn recognition_task_for_label(
                &self,
                label: &str,
                suggested: Option<RecognitionTask>,
            ) -> Option<RecognitionTask> {
                if matches!(label, "seal" | "inline_formula") {
                    Some(RecognitionTask::Ocr)
                } else {
                    suggested
                }
            }
            fn recognize_labeled_batch_with_options(
                &self,
                images: Vec<RgbImage>,
                tasks: &[RecognitionTask],
                labels: &[&str],
                _: &GenerationOptions,
            ) -> crate::BatchResult<String> {
                assert_eq!(images.len(), labels.len());
                assert!(tasks.iter().all(|t| *t == RecognitionTask::Ocr));
                Ok(labels
                    .iter()
                    .map(|l| Ok(format!("recognized {l}")))
                    .collect())
            }
        }
        let layout = StaticLayout::new(vec![
            element("seal", 10., 10., 190., 90.),
            element("inline_formula", 10., 100., 190., 180.),
        ]);
        let out = DocParser::new(&LabeledBackend)
            .parse(&layout, RgbImage::new(200, 200))
            .unwrap();
        assert_eq!(
            out.layout_elements[0].text.as_deref(),
            Some("recognized seal")
        );
        assert_eq!(
            out.layout_elements[1].text.as_deref(),
            Some("recognized inline_formula")
        );
    }

    #[test]
    fn charts_repetition_truncation_and_table_figure_tokens() {
        assert!(BackendCapabilities::default().supports_chart);
        let no_chart = MockBackend {
            no_chart: true,
            ..Default::default()
        };
        let res = DocParser::new(&no_chart)
            .parse(
                &StaticLayout::new(vec![
                    element("chart", 10., 10., 190., 100.),
                    element("text", 10., 110., 190., 210.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        assert_eq!(res.layout_elements[0].text, None);
        assert_eq!(
            res.layout_elements[1].text.as_deref(),
            Some("recognized Ocr")
        );

        let backend = MockBackend {
            table_echo: true,
            ..Default::default()
        };
        let res = DocParser::new(&backend)
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("text", 10., 110., 190., 210.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        assert_eq!(
            res.layout_elements[0]
                .text
                .as_deref()
                .unwrap()
                .matches("<tr>")
                .count(),
            12
        );
        assert!(
            !res.layout_elements[1]
                .text
                .as_deref()
                .unwrap()
                .contains("plain text\nplain text")
        );

        let profile = DocParserProfile::default()
            .with_table_figure_tokens(true)
            .with_layout(Some(
                crate::pipeline::layout::LayoutPostprocessOptions::default()
                    .with_visual_labels(vec!["image".into(), "seal".into()])
                    .with_min_size(6.),
            ))
            .with_render_style(
                crate::render::markdown::RenderStyle::default()
                    .with_image_template(Some("FIGURE-{index}".into())),
            );
        let parser = DocParser::new(&backend)
            .with_options(DocParserOptions::default().with_profile(profile));
        let res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("image", 30., 30., 70., 70.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        let html = res.layout_elements[0].text.as_deref().unwrap();
        assert!(
            html.contains("<img src=\"image_2.png\" alt=\"Image\" />")
                && html.contains("[F404]")
                && !html.contains("[F2]")
        );
        assert_eq!(res.tables[0].html_structure.as_deref(), Some(html));
        assert!(!parser.render_markdown(&res).contains("FIGURE-"));
        {
            let crops = backend.crops.borrow();
            let crop = crops.last().unwrap();
            assert_eq!(
                (crop.get_pixel(20, 20).0, crop.get_pixel(10, 10).0),
                ([255; 3], [0; 3])
            );
        }
        let tiny_res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("image", 30., 30., 40., 40.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        assert!(
            tiny_res.layout_elements[0]
                .text
                .as_deref()
                .unwrap()
                .contains("[F2]")
        );
        assert!(
            backend
                .crops
                .borrow()
                .last()
                .unwrap()
                .pixels()
                .all(|p| p.0 == [0; 3])
        );
        parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10.8, 10.8, 190.8, 100.8),
                    element("image", 30.8, 30.8, 70.8, 70.8),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        {
            let crops = backend.crops.borrow();
            let crop = crops.last().unwrap();
            assert_eq!(
                (crop.get_pixel(19, 19).0, crop.get_pixel(18, 19).0),
                ([255; 3], [0; 3])
            );
        }
        let seal_res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("seal", 30., 30., 70., 70.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        let seal_html = seal_res.layout_elements[0].text.as_deref().unwrap();
        assert!(seal_html.contains("image_2.png") && seal_html.contains("plain text"));
        let disc_res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("image", 30., 30., 70., 70.),
                    element("image", 195., 30., 199., 34.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        let disc_html = disc_res.layout_elements[0].text.as_deref().unwrap();
        assert!(
            disc_html.contains("image_2.png")
                && !disc_html.contains("[F3]")
                && disc_html.contains("[F2]")
        );
        let hdr_res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("table", 10., 10., 190., 100.),
                    element("header_image", 30., 30., 70., 70.),
                ]),
                RgbImage::new(200, 210),
            )
            .unwrap();
        assert!(
            hdr_res.layout_elements[0]
                .text
                .as_deref()
                .unwrap()
                .contains("[F2]")
        );
    }

    #[test]
    fn static_layout_deformation_empty_fallback_and_markdown_parity() {
        struct TurnedPage;
        impl LayoutSource for TurnedPage {
            fn detect(&self, _: &RgbImage) -> Result<crate::LayoutDetections, Error> {
                Ok(crate::LayoutDetections::new(vec![element(
                    "text", 10., 10., 50., 30.,
                )]))
            }
            fn detect_with_options(
                &self,
                image: &RgbImage,
                _: &crate::LayoutPostprocessOptions,
            ) -> Result<crate::LayoutPrediction, Error> {
                let mut pred = crate::LayoutPrediction::from(self.detect(image)?);
                pred.page_deformation = Some(crate::PageDeformation::new(90., 0.99, 0., 0., 0.));
                Ok(pred)
            }
        }
        for (enabled, expected) in [(false, (40, 20)), (true, (20, 40))] {
            let backend = MockBackend::default();
            DocParser::new(&backend)
                .with_options(DocParserOptions::default().with_layout_deform(
                    crate::LayoutDeformOptions::default().with_enabled(enabled),
                ))
                .parse(&TurnedPage, RgbImage::new(100, 100))
                .unwrap();
            assert_eq!(backend.crops.borrow()[0].dimensions(), expected);
        }

        let backend = MockBackend::default();
        let empty = DocParser::new(&backend)
            .parse(&StaticLayout::new(Vec::new()), RgbImage::new(120, 80))
            .unwrap();
        assert_eq!(empty.layout_elements.len(), 1);
        assert_eq!(backend.crops.borrow()[0].dimensions(), (120, 80));

        let parser = DocParser::with_config(
            &backend,
            DocParserConfig {
                skip_auxiliary_regions: false,
                ..DocParserConfig::default()
            },
        );
        let res = parser
            .parse(
                &StaticLayout::new(vec![
                    element("header", 10., 5., 190., 20.),
                    element("text", 10., 60., 190., 140.),
                ]),
                RgbImage::new(200, 200),
            )
            .unwrap();
        assert!(
            res.layout_elements
                .iter()
                .any(|e| e.element_type == LayoutElementType::Header)
        );
        assert_eq!(
            res.to_markdown(),
            crate::render::markdown::to_markdown(
                &res.layout_elements,
                &parser.config().markdown_ignore_labels,
                parser.config().markdown_pretty,
            )
        );
    }

    #[test]
    fn mixed_tasks_share_the_queue_but_preserve_labels_and_reading_order() {
        struct Mixed;
        impl RecognitionBackend for Mixed {
            fn recognize(
                &self,
                _: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                unreachable!("mixed batch expected")
            }
            fn mixed_task_batch_limit(&self, slots: usize) -> Option<usize> {
                Some(slots * 8)
            }
            fn recognize_labeled_batch_with_options(
                &self,
                images: Vec<RgbImage>,
                tasks: &[RecognitionTask],
                labels: &[&str],
                options: &GenerationOptions,
            ) -> crate::BatchResult<String> {
                assert_eq!(options.region_batch_size, Some(2));
                assert_eq!(images.len(), 4);
                assert_eq!(
                    tasks,
                    &[
                        RecognitionTask::Table,
                        RecognitionTask::Ocr,
                        RecognitionTask::Ocr,
                        RecognitionTask::Ocr
                    ]
                );
                assert_eq!(labels[0], "table");
                Ok(labels
                    .iter()
                    .map(|label| Ok(format!("read {label}")))
                    .collect())
            }
        }
        let regions = ["doc_title", "table", "abstract", "paragraph_title"];
        let layout = StaticLayout::new(
            regions
                .iter()
                .enumerate()
                .map(|(i, label)| element(label, 0., i as f32 * 32., 140., i as f32 * 32. + 24.))
                .collect(),
        );
        let output = DocParser::new(&Mixed)
            .with_region_batch_size(2)
            .parse(&layout, RgbImage::new(140, 128))
            .unwrap();
        let items: Vec<_> = output
            .layout_elements
            .iter()
            .map(|e| e.text.as_deref().unwrap())
            .collect();
        assert_eq!(items, regions.map(|label| format!("read {label}")));
    }

    #[test]
    fn batching_keys_bounded_flush_and_error_propagation() {
        let same_key = MockBackend {
            native_batch: true,
            ..Default::default()
        };
        let res = DocParser::new(&same_key)
            .with_region_batch_size(2)
            .parse(
                &StaticLayout::new(vec![
                    element("doc_title", 10., 0., 190., 20.),
                    element("paragraph_title", 10., 30., 190., 50.),
                    element("content", 10., 60., 190., 80.),
                    element("abstract", 10., 90., 190., 110.),
                    element("list", 10., 120., 190., 140.),
                ]),
                RgbImage::new(200, 160),
            )
            .unwrap();
        assert_eq!(*same_key.batch_sizes.borrow(), vec![2, 2, 1]);
        assert!(
            res.layout_elements
                .iter()
                .all(|e| e.text.as_deref() == Some("batched region"))
        );

        let split_key = MockBackend {
            native_batch: true,
            ..Default::default()
        };
        DocParser::new(&split_key)
            .with_region_batch_size(2)
            .parse(
                &StaticLayout::new(vec![
                    element("doc_title", 0., 0., 100., 20.),
                    element("paragraph_title", 0., 30., 120., 50.),
                    element("content", 0., 60., 100., 80.),
                    element("abstract", 0., 90., 120., 110.),
                ]),
                RgbImage::new(140, 120),
            )
            .unwrap();
        assert_eq!(*split_key.batch_sizes.borrow(), vec![2, 2]);

        let sparse = MockBackend {
            native_batch: true,
            ..Default::default()
        };
        let layout = StaticLayout::new(
            (0..20)
                .map(|i| {
                    element(
                        "content",
                        0.,
                        i as f32 * 3.,
                        20. + i as f32,
                        i as f32 * 3. + 2.,
                    )
                })
                .collect(),
        );
        let res = DocParser::new(&sparse)
            .with_region_batch_size(2)
            .parse(&layout, RgbImage::new(64, 64))
            .unwrap();
        assert_eq!(res.layout_elements.len(), 20);
        assert_eq!(sparse.first_flush_at.get(), Some(16));

        let failing = MockBackend {
            fail_batch: true,
            ..Default::default()
        };
        let err = DocParser::new(&failing)
            .with_region_batch_size(2)
            .parse(
                &StaticLayout::new(vec![
                    element("text", 0., 0., 50., 20.),
                    element("text", 0., 30., 50., 50.),
                ]),
                RgbImage::new(64, 64),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Config { message } if message == "native batch failed"));
    }
}
