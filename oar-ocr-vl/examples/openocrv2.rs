//! Read a page or pre-cropped text lines with OpenOCRv2.
use clap::Parser;
use oar_ocr_vl::openocrv2::LineRecognizer;
use oar_ocr_vl::utils::{image::load_image, parse_device};
use oar_ocr_vl::{OpenOcrV2, OpenOcrV2Recognizer};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Repository root. Line mode only needs rec_ctc/ or rec_ar/.
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    /// Select the autoregressive recognizer.
    #[arg(long)]
    ar: bool,
    /// Treat inputs as pre-cropped RGB lines and skip detection.
    #[arg(long)]
    lines: bool,
    #[arg(required = true)]
    images: Vec<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let recognizer = if args.ar {
        OpenOcrV2Recognizer::Ar
    } else {
        OpenOcrV2Recognizer::Ctc
    };
    let device = parse_device(&args.device)?;
    if args.lines {
        let model = LineRecognizer::from_dir(args.model_dir, device, recognizer)?;
        let crops = args
            .images
            .iter()
            .map(load_image)
            .collect::<Result<Vec<_>, _>>()?;
        for (path, (text, score)) in args.images.iter().zip(model.recognize(&crops)?) {
            println!(
                "{}",
                serde_json::json!({"image":path,"text":text,"score":score})
            );
        }
    } else {
        let model = OpenOcrV2::from_dir_with_recognizer(args.model_dir, device, recognizer)?;
        for path in args.images {
            let image = load_image(&path)?;
            let lines = model.read(&image, &Default::default())?;
            let regions: Vec<_> = lines
                .iter()
                .map(|line| {
                    serde_json::json!({
                        "text":line.text,"rec_score":line.score,"det_score":line.detection.score,
                        "polygon":line.detection.polygon.points,"quad":line.detection.quad
                    })
                })
                .collect();
            println!("{}", serde_json::json!({"image":path,"regions":regions}));
        }
    }
    Ok(())
}
