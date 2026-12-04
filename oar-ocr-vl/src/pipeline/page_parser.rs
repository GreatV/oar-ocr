//! Complete-page adapter for the external-layout document pipeline.

use crate::api::error::Error;
use crate::api::page_parser::PageParser;
use crate::api::recognition::RecognitionBackend;
use crate::document::page::PageDocument;
use crate::document::structure::StructureResult;
use crate::pipeline::doc_parser::{DocParser, DocParserConfig, DocParserOptions};
use crate::pipeline::layout::LayoutSource;
use image::RgbImage;

/// Per-page overrides for an external-layout parser.
///
/// Defaults retain the parser's configuration and a region batch size of one,
/// unless changed with the parser's builder. The config override replaces the
/// whole configuration for this call without changing subsequent calls.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LayoutPageParserOptions {
    /// Override crop padding, token limit, region filtering, and Markdown settings.
    pub config: Option<DocParserConfig>,
    /// Override the maximum same-task region batch size. Zero is treated as one.
    pub region_batch_size: Option<usize>,
    /// Document overrides applied after the profile and chosen config.
    pub doc_parser: DocParserOptions,
}

impl LayoutPageParserOptions {
    /// Set document overrides for this call.
    pub fn with_doc_parser_options(mut self, options: DocParserOptions) -> Self {
        self.doc_parser = options;
        self
    }

    /// Override the document settings for this page.
    pub fn with_config(mut self, config: DocParserConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Override the same-task region batch size. Zero is treated as one.
    pub fn with_region_batch_size(mut self, size: usize) -> Self {
        self.region_batch_size = Some(size.max(1));
        self
    }
}

/// A complete-page parser composed from a layout source and region recognizer.
///
/// The components are held by value, so an owned parser has no model lifetime.
/// References also implement the component traits, allowing the same parser to
/// borrow existing models. Each call reuses the [`DocParser`] pipeline.
pub struct LayoutPageParser<L: LayoutSource, B: RecognitionBackend> {
    layout: L,
    backend: B,
    config: DocParserConfig,
    config_override: Option<DocParserConfig>,
    options: DocParserOptions,
    region_batch_size: usize,
    page_preprocessor:
        Option<std::panic::AssertUnwindSafe<std::sync::Arc<dyn crate::PagePreprocessor>>>,
}

impl<L: LayoutSource, B: RecognitionBackend> LayoutPageParser<L, B> {
    /// Compose a layout source and backend with default document settings.
    pub fn new(layout: L, backend: B) -> Self {
        let config = DocParser::new(&backend).config().clone();
        Self {
            layout,
            region_batch_size: backend.recommended_region_batch_size().max(1),
            backend,
            config,
            config_override: None,
            options: DocParserOptions::default(),
            page_preprocessor: None,
        }
    }

    /// Compose a layout source and backend with custom document settings.
    pub fn with_config(layout: L, backend: B, config: DocParserConfig) -> Self {
        Self {
            layout,
            region_batch_size: backend.recommended_region_batch_size().max(1),
            backend,
            config: config.clone(),
            config_override: Some(config),
            options: DocParserOptions::default(),
            page_preprocessor: None,
        }
    }

    /// Apply document overrides above the profile and explicit configuration.
    pub fn with_options(mut self, options: DocParserOptions) -> Self {
        self.options = self.options.merge(&options);
        self.config = self
            .doc_parser(&LayoutPageParserOptions::default())
            .config()
            .clone();
        self
    }

    /// Set an owned page transform applied before layout detection.
    pub fn with_page_preprocessor(
        mut self,
        preprocessor: std::sync::Arc<dyn crate::PagePreprocessor>,
    ) -> Self {
        self.page_preprocessor = Some(std::panic::AssertUnwindSafe(preprocessor));
        self
    }

    /// Set the default same-task region batch size. Zero is treated as one.
    pub fn with_region_batch_size(mut self, size: usize) -> Self {
        self.region_batch_size = size.max(1);
        self
    }

    pub(crate) fn into_layout<T: LayoutSource>(self) -> LayoutPageParser<T, B>
    where
        L: Into<T>,
    {
        LayoutPageParser {
            layout: self.layout.into(),
            backend: self.backend,
            config: self.config,
            config_override: self.config_override,
            options: self.options,
            region_batch_size: self.region_batch_size,
            page_preprocessor: self.page_preprocessor,
        }
    }

    /// Returns the layout source.
    pub fn layout(&self) -> &L {
        &self.layout
    }

    /// Returns the recognition backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns the default document settings.
    pub fn config(&self) -> &DocParserConfig {
        &self.config
    }

    /// Returns the default region batch size.
    pub fn region_batch_size(&self) -> usize {
        self.region_batch_size
    }

    /// Parse a page into the original layout-first structure representation.
    ///
    /// Retains pixel coordinates, confidence, reading order, source metadata,
    /// tables, and formulas. Crop diagnostics are exposed by
    /// [`parse_page`](PageParser::parse_page).
    pub fn parse_structure(
        &self,
        image: &RgbImage,
        options: &LayoutPageParserOptions,
    ) -> Result<StructureResult, Error> {
        self.doc_parser(options)
            .parse_image(&self.layout, image)
            .map(|parsed| parsed.structure)
    }

    fn doc_parser(&self, options: &LayoutPageParserOptions) -> DocParser<'_, B> {
        let config = options.config.as_ref().or(self.config_override.as_ref());
        let parser = match config {
            Some(config) => DocParser::with_config(&self.backend, config.clone()),
            None => DocParser::new(&self.backend),
        };
        let parser = match &self.page_preprocessor {
            Some(preprocessor) => parser.with_page_preprocessor(preprocessor.0.as_ref()),
            None => parser,
        };
        parser
            .with_options(self.options.clone().merge(&options.doc_parser))
            .with_region_batch_size(options.region_batch_size.unwrap_or(self.region_batch_size))
    }
}

impl<L: LayoutSource, B: RecognitionBackend> PageParser for LayoutPageParser<L, B> {
    type Options = LayoutPageParserOptions;

    fn parse_page(&self, image: &RgbImage, options: &Self::Options) -> Result<PageDocument, Error> {
        let parser = self.doc_parser(options);
        let parsed = parser.parse_image(&self.layout, image)?;
        let markdown = parser.render_markdown(&parsed.structure);
        let mut page = PageDocument::from_structure_with_markdown(
            parsed.structure,
            parsed.width,
            parsed.height,
            markdown,
        );
        page.diagnostics = parsed.diagnostics;
        page.raw_output = parsed.raw_output;
        Ok(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DocParserProfile;
    use crate::api::error::BatchResult;
    use crate::api::generation::GenerationOptions;
    use crate::api::recognition::{
        BackendCapabilities, EmptyLayoutBehavior, RecognitionTask, RegionErrorBehavior,
    };
    use crate::document::geometry::BoundingBox;
    use crate::pipeline::layout::{LayoutDetectionElement, LayoutDetections};
    use std::cell::{Cell, RefCell};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct MockLayout {
        elements: Vec<LayoutDetectionElement>,
        calls: Cell<usize>,
        fail: bool,
    }

    impl LayoutSource for MockLayout {
        fn detect(&self, _image: &RgbImage) -> Result<LayoutDetections, Error> {
            self.calls.set(self.calls.get() + 1);
            if self.fail {
                return Err(Error::invalid_input("layout failure"));
            }
            Ok(LayoutDetections::new(self.elements.clone()))
        }
    }

    #[derive(Debug, PartialEq)]
    struct BatchCall {
        tasks: Vec<RecognitionTask>,
        dimensions: Vec<(u32, u32)>,
        max_tokens: usize,
    }

    #[derive(Default)]
    struct MockBackend {
        batches: RefCell<Vec<BatchCall>>,
        keys: Cell<usize>,
        full_image_calls: Cell<usize>,
        fail: bool,
        profile: DocParserProfile,
        label_budgets: bool,
        preprocessor: Option<Arc<dyn crate::PagePreprocessor>>,
    }

    impl RecognitionBackend for MockBackend {
        fn page_preprocessor(&self) -> Option<&dyn crate::PagePreprocessor> {
            self.preprocessor.as_deref()
        }
        fn doc_parser_profile(&self) -> DocParserProfile {
            self.profile.clone()
        }
        fn region_token_budget(&self, label: &str, task: RecognitionTask) -> Option<usize> {
            self.label_budgets.then_some(match (task, label) {
                (RecognitionTask::Table, _) => 8192,
                (_, "doc_title") => 512,
                _ => 4096,
            })
        }
        fn recognize(&self, _: RgbImage, _: RecognitionTask, _: usize) -> Result<String, Error> {
            panic!("options-aware methods must be forwarded");
        }
        fn recognize_with_options(
            &self,
            image: RgbImage,
            task: RecognitionTask,
            options: &GenerationOptions,
        ) -> Result<String, Error> {
            assert_eq!(
                (task, image.dimensions(), options.max_new_tokens),
                (RecognitionTask::Ocr, (100, 100), 4096)
            );
            self.full_image_calls.set(self.full_image_calls.get() + 1);
            Ok("whole page".into())
        }
        fn recognize_batch_with_options(
            &self,
            images: Vec<RgbImage>,
            tasks: &[RecognitionTask],
            options: &GenerationOptions,
        ) -> BatchResult<String> {
            self.batches.borrow_mut().push(BatchCall {
                tasks: tasks.to_vec(),
                dimensions: images.iter().map(RgbImage::dimensions).collect(),
                max_tokens: options.max_new_tokens,
            });
            Ok(tasks
                .iter()
                .map(|task| {
                    if self.fail {
                        return Err(Error::invalid_input("recognition failure"));
                    }
                    Ok(match task {
                        RecognitionTask::Table => "<table><tr><td>cell</td></tr></table>",
                        RecognitionTask::Formula => "x^2",
                        _ => "recognized text",
                    }
                    .into())
                })
                .collect())
        }
        fn recognition_batch_key(&self, _: &RgbImage, _: RecognitionTask) -> u64 {
            self.keys.set(self.keys.get() + 1);
            7
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                supports_chart: false,
                ..Default::default()
            }
        }
    }

    fn region(label: &str, bbox: [f32; 4]) -> LayoutDetectionElement {
        LayoutDetectionElement {
            bbox: BoundingBox::from_coords(bbox[0], bbox[1], bbox[2], bbox[3]),
            element_type: label.into(),
            score: 0.9,
        }
    }

    fn layout() -> MockLayout {
        MockLayout {
            elements: vec![
                region("doc_title", [10., 10., 40., 20.]),
                region("table", [50., 10., 90., 30.]),
                region("table", [50., 40., 90., 60.]),
                region("chart", [10., 70., 40., 90.]),
                region("header", [10., 0., 40., 5.]),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn owned_parser_bullets_preprocessing_legacy_parity_and_budgets() {
        struct BulletBackend;
        impl RecognitionBackend for BulletBackend {
            fn doc_parser_profile(&self) -> DocParserProfile {
                DocParserProfile::default()
                    .with_merge_labels(Vec::new())
                    .with_crop(
                        crate::pipeline::crop::CropOptions::default()
                            .with_coordinate_grid(Some(1000)),
                    )
                    .with_render_style(
                        crate::render::markdown::RenderStyle::default()
                            .with_normalize_bullets(true),
                    )
            }
            fn recognize(
                &self,
                image: RgbImage,
                _: RecognitionTask,
                _: usize,
            ) -> Result<String, Error> {
                Ok(if image.width() == 60 {
                    "- item"
                } else {
                    "middle"
                }
                .into())
            }
        }
        fn thread_safe<T: Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        thread_safe::<DocParser<'_, BulletBackend>>();
        thread_safe::<LayoutPageParser<crate::StaticLayout, BulletBackend>>();

        let bullets = crate::StaticLayout::new(vec![
            region("text", [100., 0., 160., 30.]),
            region("text", [119., 40., 180., 70.]),
            region("text", [100., 80., 160., 110.]),
        ]);
        let page = LayoutPageParser::new(bullets, BulletBackend)
            .parse_page(&RgbImage::new(2000, 150), &Default::default())
            .unwrap();
        assert_eq!(
            page.markdown.as_deref(),
            Some("- item\n\n- middle\n\n- item")
        );

        struct Prepare(Arc<AtomicUsize>);
        impl crate::PagePreprocessor for Prepare {
            fn preprocess(&self, image: &RgbImage) -> Result<RgbImage, Error> {
                assert_eq!(image.dimensions(), (100, 100));
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(RgbImage::new(200, 100))
            }
        }
        struct PreparedLayout(MockLayout);
        impl LayoutSource for PreparedLayout {
            fn detect(&self, image: &RgbImage) -> Result<LayoutDetections, Error> {
                assert_eq!(image.dimensions(), (200, 100));
                self.0.detect(image)
            }
        }
        let count = Arc::new(AtomicUsize::new(0));
        let prep = Arc::new(Prepare(count.clone()));
        let backend = MockBackend {
            preprocessor: Some(prep.clone()),
            ..Default::default()
        };
        let prepared = LayoutPageParser::new(PreparedLayout(layout()), &backend);
        let page = prepared
            .parse_page(&RgbImage::new(100, 100), &Default::default())
            .unwrap();
        assert_eq!(
            (count.load(Ordering::SeqCst), page.blocks[0].bbox),
            (1, [0.05, 0.1, 0.2, 0.2])
        );
        prepared
            .with_page_preprocessor(prep)
            .parse_page(&RgbImage::new(100, 100), &Default::default())
            .unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 2);

        let image = RgbImage::new(100, 100);
        let parser =
            LayoutPageParser::new(layout(), MockBackend::default()).with_region_batch_size(2);
        let page = parser.parse_page(&image, &Default::default()).unwrap();
        let legacy = DocParser::with_config(parser.backend(), parser.config().clone())
            .with_region_batch_size(2)
            .parse(parser.layout(), image.clone())
            .unwrap();
        assert_eq!(page.markdown.unwrap(), legacy.to_markdown());
        assert_eq!(
            (
                page.blocks.len(),
                page.blocks[0].block_type.as_str(),
                page.blocks[1].bbox,
                page.blocks[3].content.as_deref()
            ),
            (4, "doc_title", [0.5, 0.1, 0.9, 0.3], None)
        );
        let structure = parser.parse_structure(&image, &Default::default()).unwrap();
        assert_eq!(
            serde_json::to_value(&structure).unwrap(),
            serde_json::to_value(&legacy).unwrap()
        );
        assert_eq!(
            (
                structure.tables.len(),
                structure.layout_elements[0].order_index,
                parser.layout().calls.get()
            ),
            (2, Some(1), 3)
        );
        assert!(
            parser
                .backend()
                .batches
                .borrow()
                .iter()
                .any(|b| b.tasks.len() == 2)
        );

        let native = LayoutPageParser::new(
            layout(),
            MockBackend {
                profile: DocParserProfile::default().with_max_tokens(8192),
                label_budgets: true,
                ..Default::default()
            },
        )
        .with_region_batch_size(2);
        native.parse_page(&image, &Default::default()).unwrap();
        assert!(native.backend().batches.borrow().iter().any(|b| b.tasks
            == [RecognitionTask::Table, RecognitionTask::Table]
            && b.max_tokens == 8192));
        assert!(
            native
                .backend()
                .batches
                .borrow()
                .iter()
                .any(|b| b.tasks == [RecognitionTask::Ocr] && b.max_tokens == 512)
        );

        let explicit = LayoutPageParser::with_config(
            layout(),
            MockBackend {
                profile: DocParserProfile::default().with_max_tokens(8192),
                label_budgets: true,
                ..Default::default()
            },
            DocParserConfig::default(),
        );
        explicit.parse_page(&image, &Default::default()).unwrap();
        assert!(
            explicit
                .backend()
                .batches
                .borrow()
                .iter()
                .filter(|b| b.tasks == [RecognitionTask::Table])
                .all(|b| b.max_tokens == 4096)
        );
        let explicit = explicit.with_options(DocParserOptions::default().with_max_tokens(777));
        explicit.backend().batches.borrow_mut().clear();
        explicit
            .parse_page(
                &image,
                &LayoutPageParserOptions::default().with_config(DocParserConfig {
                    max_tokens: 1024,
                    ..Default::default()
                }),
            )
            .unwrap();
        assert!(
            explicit
                .backend()
                .batches
                .borrow()
                .iter()
                .filter(|b| b.tasks == [RecognitionTask::Table])
                .all(|b| b.max_tokens == 777)
        );
        explicit.backend().batches.borrow_mut().clear();
        explicit
            .parse_page(
                &image,
                &LayoutPageParserOptions::default()
                    .with_doc_parser_options(DocParserOptions::default().with_max_tokens(333)),
            )
            .unwrap();
        assert!(
            explicit
                .backend()
                .batches
                .borrow()
                .iter()
                .all(|b| b.max_tokens == 333)
        );
    }

    #[test]
    fn borrowed_overrides_empty_policies_invalid_crops_and_errors() {
        let (layout_src, backend, image) =
            (layout(), MockBackend::default(), RgbImage::new(100, 100));
        let parser = LayoutPageParser::new(
            &layout_src as &dyn LayoutSource,
            &backend as &dyn RecognitionBackend,
        );
        let opts = LayoutPageParserOptions::default()
            .with_config(DocParserConfig {
                max_tokens: 123,
                crop_pad_ratio: 0.1,
                skip_auxiliary_regions: false,
                skip_region_blocks: false,
                markdown_ignore_labels: vec!["doc_title".into()],
                markdown_pretty: false,
            })
            .with_region_batch_size(2);
        let page = parser.parse_page(&image, &opts).unwrap();
        let legacy = DocParser::with_config(&backend, opts.config.clone().unwrap())
            .with_region_batch_size(2)
            .parse_to_markdown(&layout_src, image.clone())
            .unwrap();
        assert_eq!(page.markdown.as_deref(), Some(legacy.as_str()));
        assert!(
            !page.markdown.unwrap().contains("# recognized text")
                && page.blocks.len() == 5
                && backend.keys.get() == 8
        );
        assert!(backend.batches.borrow().iter().all(|b| b.max_tokens == 123));
        assert!(backend.batches.borrow().iter().any(|b| b.tasks
            == [RecognitionTask::Table, RecognitionTask::Table]
            && b.dimensions == [(48, 24), (48, 24)]));
        backend.batches.borrow_mut().clear();
        let structure = parser.parse_structure(&image, &opts).unwrap();
        assert_eq!(
            (
                structure.layout_elements.len(),
                &structure.layout_elements[0].bbox
            ),
            (5, &BoundingBox::from_coords(10., 10., 40., 20.))
        );
        backend.batches.borrow_mut().clear();
        let default_page = parser.parse_page(&image, &Default::default()).unwrap();
        assert_eq!(
            (
                default_page.blocks.len(),
                parser.region_batch_size(),
                parser.config().max_tokens
            ),
            (4, 1, 4096)
        );
        assert!(
            backend
                .batches
                .borrow()
                .iter()
                .all(|b| b.max_tokens == 4096 && b.tasks.len() == 1)
        );

        // Empty-layout full-image vs empty policies
        let empty_layout = MockLayout::default();
        let empty_backend = MockBackend::default();
        let page = LayoutPageParser::new(&empty_layout, &empty_backend)
            .parse_page(&image, &Default::default())
            .unwrap();
        assert_eq!(
            (
                page.blocks[0].bbox,
                page.blocks[0].content.as_deref(),
                empty_backend.full_image_calls.get()
            ),
            ([0., 0., 1., 1.], Some("whole page"), 1)
        );
        let skip_empty = MockBackend {
            profile: DocParserProfile::default().with_empty_layout(EmptyLayoutBehavior::Empty),
            ..Default::default()
        };
        assert!(
            LayoutPageParser::new(&empty_layout, &skip_empty)
                .parse_page(&image, &Default::default())
                .unwrap()
                .blocks
                .is_empty()
        );
        assert_eq!(skip_empty.full_image_calls.get(), 0);

        // Invalid crop reports diagnostic and preserves block
        let bad_crop = LayoutPageParser::new(
            MockLayout {
                elements: vec![region("table", [10., 10., 10., 20.])],
                ..Default::default()
            },
            MockBackend::default(),
        );
        let page = bad_crop.parse_page(&image, &Default::default()).unwrap();
        assert!(page.blocks.len() == 1 && page.blocks[0].content.is_none());
        assert_eq!(
            (
                page.diagnostics[0].block_index,
                page.diagnostics[0].stage.as_str()
            ),
            (Some(0), "crop")
        );
        assert_eq!(
            serde_json::to_value(
                bad_crop
                    .parse_structure(&image, &Default::default())
                    .unwrap()
            )
            .unwrap(),
            serde_json::to_value(
                DocParser::new(bad_crop.backend())
                    .parse(bad_crop.layout(), image.clone())
                    .unwrap()
            )
            .unwrap()
        );

        // Layout and recognition error propagation + KeepRegion policy
        assert!(
            LayoutPageParser::new(
                MockLayout {
                    fail: true,
                    ..Default::default()
                },
                MockBackend::default()
            )
            .parse_page(&image, &Default::default())
            .unwrap_err()
            .to_string()
            .contains("layout failure")
        );
        let failing = LayoutPageParser::new(
            layout(),
            MockBackend {
                fail: true,
                ..Default::default()
            },
        );
        assert!(
            failing
                .parse_page(&image, &Default::default())
                .unwrap_err()
                .to_string()
                .contains("recognition failure")
        );
        let kept = failing
            .with_options(
                DocParserOptions::default().with_region_errors(RegionErrorBehavior::KeepRegion),
            )
            .parse_page(&image, &Default::default())
            .unwrap();
        assert_eq!((kept.blocks.len(), kept.diagnostics.len()), (4, 3));
    }
}
