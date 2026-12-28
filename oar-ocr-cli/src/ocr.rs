//! Assemble a classic OCR pipeline, loading only the selected stages.
use crate::{
    Document, Input,
    args::{Ocr, OcrDetector, OcrFormat, OcrPreset, OcrRecognizer},
    ocria, openthai, ort_device,
};
use anyhow::{Context, Result, bail, ensure};
use oar_ocr::oarocr::{DetectionTiling, OAROCR, OAROCRBuilder, OAROCRPageWithRows};
use oar_ocr_vl::{
    OpenOcrV2, OpenOcrV2Recognizer,
    openocrv2::{Detector, LineRecognizer},
};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pipeline {
    Classic,
    OpenOcrV2(OpenOcrV2Recognizer),
    OpenDetector,
    OpenRecognizer(OpenOcrV2Recognizer),
}

pub(crate) fn select(args: &Ocr) -> Result<Pipeline> {
    let open_detector =
        args.preset == Some(OcrPreset::OpenOcrV2) || args.detector == Some(OcrDetector::OpenOcrV2);
    ensure!(
        args.preset.is_none()
            || args.recognizer.is_none()
            || (open_detector && args.recognizer != Some(OcrRecognizer::PpOcrV6)),
        "use --detector to mix pipelines. Only --preset openocrv2 accepts --recognizer ctc or ar"
    );
    ensure!(
        !open_detector || !args.tile_detection,
        "--tile-detection requires the PP-OCRv6 detector"
    );
    let pipeline = match (open_detector, args.recognizer) {
        (true, Some(OcrRecognizer::PpOcrV6)) => Pipeline::OpenDetector,
        (true, Some(OcrRecognizer::Ar)) => Pipeline::OpenOcrV2(OpenOcrV2Recognizer::Ar),
        (true, _) => Pipeline::OpenOcrV2(OpenOcrV2Recognizer::Ctc),
        (false, Some(OcrRecognizer::Ar)) => Pipeline::OpenRecognizer(OpenOcrV2Recognizer::Ar),
        (false, Some(OcrRecognizer::Ctc)) => Pipeline::OpenRecognizer(OpenOcrV2Recognizer::Ctc),
        (false, _) => Pipeline::Classic,
    };
    ensure!(
        args.model_dir.is_none() || args.preset.is_some() || pipeline != Pipeline::Classic,
        "--model-dir requires a preset or an OpenOCRv2 component"
    );
    ensure!(
        args.size.is_none() || !matches!(pipeline, Pipeline::OpenOcrV2(_)),
        "--size requires a PP-OCRv6 detector or recognizer"
    );
    Ok(pipeline)
}

/// Initialize Candle up front, but defer the weights until a worker needs them.
pub(crate) fn prepare_reader(
    variant: OpenOcrV2Recognizer,
    dir: Option<&Path>,
    device: &str,
) -> Result<impl Fn() -> Result<LineRecognizer>> {
    crate::validate_candle_inputs(device, dir)?;
    let candle =
        oar_ocr_vl::utils::parse_device(device).context("could not initialize OpenOCRv2 device")?;
    Ok(move || match dir {
        Some(dir) => Ok(LineRecognizer::from_dir(dir, candle.clone(), variant)?),
        #[cfg(feature = "auto-download")]
        None => Ok(LineRecognizer::from_pretrained(candle.clone(), variant)?),
        #[cfg(not(feature = "auto-download"))]
        None => bail!("provide --model-dir for OpenOCRv2 or enable auto-download"),
    })
}

pub(crate) fn load(args: &Ocr, pipeline: Pipeline, device: &str, verbose: bool) -> Result<OAROCR> {
    let dir = args.model_dir.as_deref();
    let pp = || OAROCRBuilder::pp_ocrv6(args.size.unwrap_or_default().into());
    if matches!(pipeline, Pipeline::OpenOcrV2(_) | Pipeline::OpenDetector) {
        crate::validate_candle_inputs(device, dir)?;
    }
    let candle =
        || oar_ocr_vl::utils::parse_device(device).context("could not initialize OpenOCRv2 device");
    let builder = match pipeline {
        Pipeline::OpenOcrV2(variant) => {
            let model = match dir {
                Some(dir) => OpenOcrV2::from_dir_with_recognizer(dir, candle()?, variant)?,
                #[cfg(feature = "auto-download")]
                None => OpenOcrV2::from_pretrained(candle()?, variant)?,
                #[cfg(not(feature = "auto-download"))]
                None => bail!("provide --model-dir for OpenOCRv2 or enable auto-download"),
            };
            let (detector, recognizer) = model.into_components();
            return Ok(OAROCRBuilder::from_components(detector, recognizer).build()?);
        }
        Pipeline::OpenDetector => pp().with_line_detector(match dir {
            Some(dir) => Detector::from_dir(dir, candle()?)?,
            #[cfg(feature = "auto-download")]
            None => Detector::from_pretrained(candle()?)?,
            #[cfg(not(feature = "auto-download"))]
            None => bail!("provide --model-dir for OpenOCRv2 or enable auto-download"),
        }),
        Pipeline::OpenRecognizer(variant) => {
            let load = prepare_reader(variant, dir, device)?;
            pp().with_line_recognizer(load()?)
        }
        Pipeline::Classic => match (&args.models.det, &args.models.rec, &args.models.dict) {
            (Some(det), Some(rec), Some(dict)) => OAROCRBuilder::new(det, rec, dict),
            (None, None, None) => match (args.preset, dir) {
                (Some(OcrPreset::Openthai), Some(dir)) => OAROCRBuilder::openthai_from_dir(dir),
                (Some(OcrPreset::Openthai), None) => OAROCRBuilder::openthai(),
                (Some(OcrPreset::Openthai22), dir) => {
                    OAROCRBuilder::openthai_2_2_from_dir(openthai::model_dir(dir)?)
                }
                (Some(OcrPreset::OcriaNano), dir) => {
                    OAROCRBuilder::ocria_nano_from_dir(ocria::model_dir(dir)?)
                }
                (None, _) => pp(),
                _ => unreachable!("OpenOCRv2 is selected separately"),
            },
            _ => bail!("custom OCR models require --det, --rec, and --dict together"),
        },
    };
    let builder = if args.tile_detection {
        builder.detection_tiling(DetectionTiling::default())
    } else {
        builder
    };
    builder
        .ort_session(ort_device(device, verbose)?)
        .build()
        .context("could not load OCR models. Check the network or provide local weights")
}

pub(crate) fn document(
    prediction: OAROCRPageWithRows,
    input: &Input,
    index: usize,
    format: OcrFormat,
) -> Result<Document> {
    let mut page = prediction.page;
    if format == OcrFormat::Text {
        return Ok(Document::Text(page.text_by_rows(&prediction.row_ids)?));
    }
    page.input_path = input.path.to_string_lossy().into_owned().into();
    page.index = index;
    let mut json = serde_json::to_value(page)?;
    if let Some(regions) = json["text_regions"].as_array_mut() {
        for (region, score) in regions.iter_mut().zip(prediction.detection_scores) {
            if let Some(score) = score {
                region["detection_score"] = score.into();
            }
        }
    }
    Ok(Document::Json(json))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{Cli, Command};
    use clap::Parser;

    #[test]
    fn openocr_validates_the_device_and_directory_before_loading_weights() {
        let cli = Cli::try_parse_from([
            "oar",
            "ocr",
            "page.png",
            "--recognizer",
            "ar",
            "--model-dir",
            "Cargo.toml",
        ])
        .unwrap();
        let Command::Ocr(args) = cli.command else {
            unreachable!()
        };
        let pipeline = select(&args).unwrap();
        let message = |device| {
            load(&args, pipeline, device, false)
                .unwrap_err()
                .to_string()
        };
        assert!(message("cpu").contains("model directory Cargo.toml"));
        #[cfg(not(feature = "cuda"))]
        assert!(message("cuda:0").contains("--features cuda"));
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        assert!(message("metal").contains("--features metal"));
    }

    #[test]
    fn component_selection_preserves_the_classic_default_and_rejects_ignored_settings() {
        let plan = |flags: &[&str]| {
            let cli = Cli::try_parse_from(
                ["oar", "ocr", "page.png"]
                    .into_iter()
                    .chain(flags.iter().copied()),
            )?;
            let Command::Ocr(args) = cli.command else {
                unreachable!()
            };
            select(&args)
        };
        use OpenOcrV2Recognizer::{Ar, Ctc};
        assert_eq!(plan(&[]).unwrap(), Pipeline::Classic);
        assert_eq!(
            plan(&["--preset", "openocrv2"]).unwrap(),
            Pipeline::OpenOcrV2(Ctc)
        );
        assert_eq!(
            plan(&["--model", "Yesianrohn/OpenOCRv2", "--recognizer", "ar"]).unwrap(),
            Pipeline::OpenOcrV2(Ar)
        );
        assert_eq!(
            plan(&[
                "--detector",
                "pp-ocrv6",
                "--tile-detection",
                "--recognizer",
                "ar"
            ])
            .unwrap(),
            Pipeline::OpenRecognizer(Ar)
        );
        assert_eq!(
            plan(&["--detector", "openocrv2", "--recognizer", "pp-ocrv6"]).unwrap(),
            Pipeline::OpenDetector
        );
        assert!(plan(&["--preset", "openthai", "--recognizer", "ar"]).is_err());
        assert!(plan(&["--detector", "openocrv2", "--tile-detection"]).is_err());
        assert!(plan(&["--model-dir", "unused"]).is_err());
    }
}
