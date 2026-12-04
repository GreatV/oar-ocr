//! HTML and Markdown table cells mapped into a rectangular OTSL grid.
use super::escape;
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

#[derive(Default)]
struct Cell {
    text: String,
    header: bool,
    row_header: bool,
    rows: usize,
    cols: usize,
}

static TAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<!--.*?-->|<(/?)([a-z][a-z0-9:-]*)\b((?:[^>"']|"[^"]*"|'[^']*')*)>"#)
        .unwrap()
});
static ATTR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>/]+))"#).unwrap()
});

fn html_rows(input: &str) -> Vec<Vec<Cell>> {
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let mut depth = 0usize;
    let mut in_cell = false;
    let mut end = 0;
    for m in TAG.captures_iter(input) {
        let tag = m.get(0).unwrap();
        if in_cell && let Some(cell) = rows.last_mut().and_then(|r| r.last_mut()) {
            cell.text.push_str(&input[end..tag.start()]);
        }
        end = tag.end();
        let Some(name) = m.get(2) else { continue };
        let close = &m[1] == "/";
        match name.as_str().to_ascii_lowercase().as_str() {
            "table" => {
                if close {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                } else {
                    depth += 1;
                }
            }
            "tr" if depth == 1 => {
                in_cell = false;
                if !close {
                    rows.push(Vec::new());
                }
            }
            "td" | "th" if depth == 1 => {
                in_cell = !close;
                if !close {
                    if rows.is_empty() {
                        rows.push(Vec::new());
                    }
                    let mut cell = Cell {
                        header: name.as_str().eq_ignore_ascii_case("th"),
                        cols: 1,
                        rows: 1,
                        ..Default::default()
                    };
                    for a in ATTR.captures_iter(&m[3]) {
                        let value = a.get(2).or(a.get(3)).or(a.get(4)).unwrap().as_str();
                        match a[1].to_ascii_lowercase().as_str() {
                            "rowspan" => cell.rows = value.parse().unwrap_or(1),
                            "colspan" => {
                                cell.cols = value.parse::<usize>().unwrap_or(1).clamp(1, 1000)
                            }
                            "scope" => {
                                cell.row_header = value.eq_ignore_ascii_case("row")
                                    || value.eq_ignore_ascii_case("rowgroup")
                            }
                            _ => {}
                        }
                    }
                    rows.last_mut().unwrap().push(cell);
                }
            }
            "br" if in_cell => rows.last_mut().unwrap().last_mut().unwrap().text.push('\n'),
            _ => {}
        }
    }
    for cell in rows.iter_mut().flatten() {
        cell.text = decode_html(&cell.text);
    }
    rows
}

fn decode_html(input: &str) -> String {
    static ENTITY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"&(#x[\da-fA-F]+|#\d+|[A-Za-z]+);").unwrap());
    ENTITY
        .replace_all(input, |m: &regex::Captures<'_>| {
            let ch = match &m[1] {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                s => s
                    .strip_prefix("#x")
                    .and_then(|s| u32::from_str_radix(s, 16).ok())
                    .or_else(|| s.strip_prefix('#')?.parse().ok())
                    .and_then(char::from_u32),
            };
            ch.map_or_else(|| m[0].to_owned(), |c| c.to_string())
        })
        .into_owned()
}

fn pipe_cells(line: &str) -> Vec<String> {
    let s = line.trim().strip_prefix('|').unwrap_or(line.trim());
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            chars.next();
            cell.push('|');
        } else if c == '|' {
            cells.push(cell.trim().to_owned());
            cell.clear();
        } else {
            cell.push(c);
        }
    }
    if !cell.is_empty() || !s.ends_with('|') {
        cells.push(cell.trim().to_owned());
    }
    cells
}
pub(super) fn divider(line: &str) -> bool {
    let cells = pipe_cells(line);
    line.contains('|')
        && !cells.is_empty()
        && cells.iter().all(|s| {
            let d = s.trim_matches(':');
            !d.is_empty() && d.bytes().all(|b| b == b'-')
        })
}

pub(super) fn to_otsl(input: &str) -> String {
    let lines: Vec<_> = input.trim().lines().collect();
    let rows = if lines.get(1).is_some_and(|s| divider(s)) {
        lines
            .iter()
            .enumerate()
            .filter(|(r, _)| *r != 1)
            .map(|(r, s)| {
                pipe_cells(s)
                    .into_iter()
                    .map(|text| Cell {
                        text,
                        header: r == 0,
                        rows: 1,
                        cols: 1,
                        ..Default::default()
                    })
                    .collect()
            })
            .collect()
    } else {
        html_rows(input)
    };
    if rows.is_empty() {
        return if input.trim().is_empty() {
            String::new()
        } else {
            format!("<fcel/>{}<nl/>", escape(input))
        };
    }
    let n = rows.len();
    let mut grid = vec![Vec::<Cow<'_, str>>::new(); n];
    for (r, row) in rows.into_iter().enumerate() {
        let mut col = 0;
        for cell in row {
            while grid[r].get(col).is_some_and(|s| !s.is_empty()) {
                col += 1;
            }
            let end = if cell.rows == 0 {
                n
            } else {
                n.min(r.saturating_add(cell.rows))
            };
            let tag = if cell.header && cell.row_header {
                "rhed"
            } else if cell.header {
                "ched"
            } else if cell.text.trim().is_empty() {
                "ecel"
            } else {
                "fcel"
            };
            for (dy, line) in grid[r..end].iter_mut().enumerate() {
                if line.len() < col + cell.cols {
                    line.resize(col + cell.cols, Cow::Borrowed(""));
                }
                for dx in 0..cell.cols {
                    line[col + dx] = match (dy, dx) {
                        (0, 0) => format!("<{tag}/>{}", escape(cell.text.trim())).into(),
                        (0, _) => "<lcel/>".into(),
                        (_, 0) => "<ucel/>".into(),
                        _ => "<xcel/>".into(),
                    };
                }
            }
            col += cell.cols;
        }
    }
    let mut out = String::new();
    let width = grid.iter().map(Vec::len).max().unwrap_or(0);
    for row in grid {
        for col in 0..width {
            out.push_str(
                row.get(col)
                    .filter(|s| !s.is_empty())
                    .map_or("<ecel/>", AsRef::as_ref),
            );
        }
        out.push_str("<nl/>");
    }
    out
}
