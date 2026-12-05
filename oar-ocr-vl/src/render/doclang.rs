//! DocLang XML serialization for VL page documents, backed by `oar-ocr-core`.

use crate::document::{
    page::{PageDocument, canonical_alias},
    structure::LayoutElementType,
};
pub use oar_ocr_core::domain::doclang::{
    escape, from_markdown, join_pages, page_body, page_fragment, push_block, xml,
};

/// Prefer the native document, then layout blocks, then structured Markdown.
pub fn serialize(page: &PageDocument) -> String {
    if let Some(raw) = &page.raw_output
        && page_body(raw).is_some()
    {
        return raw.clone();
    }
    if page.blocks.is_empty() {
        return from_markdown(page.markdown.as_deref().unwrap_or(""));
    }
    let mut xml = String::from("<doclang>");
    for block in &page.blocks {
        let label = canonical_alias(&block.block_type);
        let kind = LayoutElementType::from_label(label);
        push_block(
            &mut xml,
            if kind == LayoutElementType::Other {
                label
            } else {
                kind.as_str()
            },
            block.bbox,
            block.content.as_deref().unwrap_or(""),
        );
    }
    xml.push_str("</doclang>");
    xml
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_only_page_and_native_xml_join() {
        let markdown = "### Head\n\n```rust\nlet s = \"<table>&\";\n```\n\n$$\nx < y\n$$\n\n1. one\n2. two\n\n| A | B |\n|---|---|\n| a\\|b | |\n\nNext.";
        let page = PageDocument {
            markdown: Some(markdown.into()),
            ..Default::default()
        };
        let xml = page.to_doclang();
        for part in [
            "<heading level=\"3\">Head</heading>",
            "<code><label value=\"Rust\"/>",
            "&lt;table&gt;&amp;",
            "<formula>x &lt; y</formula>",
            "<list class=\"ordered\"><ldiv><marker>1.</marker></ldiv>one",
            "<ched/>A<ched/>B<nl/><fcel/>a|b<ecel/><nl/>",
            "<text>Next.</text>",
        ] {
            assert!(xml.contains(part), "{xml}");
        }
        let native = r#"<?xml version="1.0"?><doclang version="0.9"><!--keep--><text><![CDATA[</doclang>]]></text></doclang>"#;
        let doc = join_pages([native.to_string(), xml.clone()]);
        assert_eq!(
            page_body(&doc).unwrap(),
            format!(
                "<!--keep--><text><![CDATA[</doclang>]]></text><page_break/>{}",
                page_body(&xml).unwrap()
            )
        );
        assert!(page_body("<doclang><text>x</doclang>").is_none());
    }
}
