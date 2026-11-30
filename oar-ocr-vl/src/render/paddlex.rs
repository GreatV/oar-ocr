//! Region output post-processing of the PaddleX 3.6 `paddleocr_vl` pipeline (Apache-2.0), shared by PaddleOCR-VL
//! and the VenusOCR SDK, which vendors it: repetition truncation, `\(..\)` and `\[..\]` math to `$` delimiters,
//! and OTSL tables to HTML.

use crate::api::recognition::RecognitionTask;
use crate::render::table::{CellMarkup, OtslOptions};

/// OTSL-to-HTML options of PaddleX's `convert_otsl_to_html`.
pub(crate) fn table_options() -> OtslOptions {
    OtslOptions {
        cell_markup: CellMarkup::EscapeAll,
        emit_unowned_cells: true,
        ..Default::default()
    }
}

/// One recognized region before Markdown rendering. Chart output is cleaned but not formatted.
pub(crate) fn region_output(label: &str, task: RecognitionTask, raw: &str) -> String {
    let text = crate::render::text::clean_repetition(
        raw,
        task == RecognitionTask::Table,
        &crate::render::text::RepetitionOptions {
            minimum_chars: 50,
            table_minimum_chars: Some(5000),
            ..Default::default()
        },
    );
    let paired_math = crate::render::text::has_bracket_math(&text);
    let mut text = crate::render::text::normalize_math_delimiters(
        &text,
        &crate::render::text::DelimiterOptions {
            matching: crate::render::text::BracketMatching::AnyPair,
            inline: (" $ ", " $"),
            remove_dollars: true,
            collapse_brackets: true,
            ..Default::default()
        },
    );
    if paired_math && label == "formula_number" {
        text = text.replace('$', "");
    }
    if task == RecognitionTask::Table && crate::render::table::looks_like_table_tokens(&text) {
        let html = crate::render::table::convert_otsl_to_html_with_options(&text, &table_options());
        if !html.is_empty() {
            text = html;
        }
    }
    text
}
