//! `hermes-pdfc` — zero-external-dependency Rust backend for Hermes Agent's PDF skill.
//!
//! Powered by `pdfc` and `pdfc-view` (Apache-2.0, zero third-party dependencies).
//! Each subcommand mirrors the JSON stdout contract and exit codes of the corresponding
//! `skills/productivity/pdf/scripts/pdf_*.py` helper.

mod forms;
mod json;
mod ops;
mod pages;
mod read;
mod render;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::json::JsonValue;
use crate::ops::{MetaMode, StampArgs};
use crate::pages::CliError;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(Output::Pretty(val)) => {
            println!("{}", val.to_pretty_string());
            ExitCode::SUCCESS
        }
        Ok(Output::Compact(val)) => {
            println!("{}", val.to_compact_string());
            ExitCode::SUCCESS
        }
        Ok(Output::Plain(text)) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", err.message);
            let code = u8::try_from(err.code.clamp(1, 255)).unwrap_or(1);
            ExitCode::from(code)
        }
    }
}

enum Output {
    Pretty(JsonValue),
    Compact(JsonValue),
    Plain(String),
}

fn dispatch(args: &[String]) -> Result<Output, CliError> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(CliError::new(
            2,
            "Usage: hermes-pdfc <read-text|read-meta|read-fields|merge|split|meta|secure|watermark|stamp|fill-form|render|--version> [args...]",
        ));
    };
    let rest = &args[1..];
    match cmd {
        "--version" | "-V" => Ok(Output::Plain(format!(
            "hermes-pdfc {}",
            env!("CARGO_PKG_VERSION")
        ))),
        "read-text" => run_read_text(rest),
        "read-meta" => run_read_meta(rest),
        "read-fields" => run_read_fields(rest),
        "merge" => run_merge(rest),
        "split" => run_split(rest),
        "meta" => run_meta(rest),
        "secure" => run_secure(rest),
        "watermark" => run_watermark(rest),
        "stamp" => run_stamp(rest),
        "fill-form" => run_fill_form(rest),
        "render" => run_render(rest),
        other => Err(CliError::new(2, format!("Unknown subcommand: {other}"))),
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, CliError> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| CliError::new(2, format!("Missing value for {flag}")))
}

fn run_read_text(args: &[String]) -> Result<Output, CliError> {
    let (pdf, password) = parse_pdf_and_password(args)?;
    read::cmd_read_text(&pdf, password.as_deref()).map(Output::Pretty)
}

fn run_read_meta(args: &[String]) -> Result<Output, CliError> {
    let (pdf, password) = parse_pdf_and_password(args)?;
    read::cmd_read_meta(&pdf, password.as_deref()).map(Output::Pretty)
}

fn run_read_fields(args: &[String]) -> Result<Output, CliError> {
    let (pdf, password) = parse_pdf_and_password(args)?;
    read::cmd_read_fields(&pdf, password.as_deref()).map(Output::Pretty)
}

fn parse_pdf_and_password(args: &[String]) -> Result<(PathBuf, Option<String>), CliError> {
    let mut pdf: Option<PathBuf> = None;
    let mut password: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with("--") => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => {
                if pdf.is_some() {
                    return Err(CliError::new(2, format!("Unexpected argument: {pos}")));
                }
                pdf = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }
    let pdf = pdf.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    Ok((pdf, password))
}

fn run_merge(args: &[String]) -> Result<Output, CliError> {
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut bookmarks = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--bookmarks" => bookmarks = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => inputs.push(PathBuf::from(pos)),
        }
        i += 1;
    }
    let output = output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?;
    ops::cmd_merge(&inputs, &output, bookmarks).map(Output::Compact)
}

fn run_split(args: &[String]) -> Result<Output, CliError> {
    let mut pdf: Option<PathBuf> = None;
    let mut pages_spec: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut rotate: i32 = 0;
    let mut compress = false;
    let mut password: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pages" => pages_spec = Some(next_val(args, &mut i, "--pages")?.to_owned()),
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--rotate" => {
                let raw = next_val(args, &mut i, "--rotate")?;
                rotate = raw
                    .parse::<i32>()
                    .map_err(|_| CliError::new(2, format!("Invalid --rotate value: {raw}")))?;
            }
            "--compress" => compress = true,
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => pdf = Some(PathBuf::from(pos)),
        }
        i += 1;
    }
    let pdf = pdf.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let pages_spec = pages_spec.ok_or_else(|| CliError::new(2, "Missing --pages"))?;
    let output = output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?;
    ops::cmd_split(
        &pdf,
        &pages_spec,
        &output,
        rotate,
        compress,
        password.as_deref(),
    )
    .map(Output::Compact)
}

fn run_meta(args: &[String]) -> Result<Output, CliError> {
    let mut pdf: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut set_meta = false;
    let mut clear_meta = false;
    let mut attach: Option<PathBuf> = None;
    let mut list_att = false;
    let mut extract_att: Option<PathBuf> = None;
    let mut title: Option<String> = None;
    let mut author: Option<String> = None;
    let mut subject: Option<String> = None;
    let mut keywords: Option<String> = None;
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--set-meta" => set_meta = true,
            "--clear-meta" => clear_meta = true,
            "--attach" => attach = Some(PathBuf::from(next_val(args, &mut i, "--attach")?)),
            "--list-attachments" => list_att = true,
            "--extract-attachments" => {
                extract_att = Some(PathBuf::from(next_val(
                    args,
                    &mut i,
                    "--extract-attachments",
                )?));
            }
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--title" => title = Some(next_val(args, &mut i, "--title")?.to_owned()),
            "--author" => author = Some(next_val(args, &mut i, "--author")?.to_owned()),
            "--subject" => subject = Some(next_val(args, &mut i, "--subject")?.to_owned()),
            "--keywords" => keywords = Some(next_val(args, &mut i, "--keywords")?.to_owned()),
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => pdf = Some(PathBuf::from(pos)),
        }
        i += 1;
    }

    let pdf = pdf.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let mode = if set_meta {
        MetaMode::SetMeta {
            title,
            author,
            subject,
            keywords,
        }
    } else if clear_meta {
        MetaMode::ClearMeta
    } else if let Some(path) = attach {
        MetaMode::Attach(path)
    } else if list_att {
        MetaMode::ListAttachments
    } else if let Some(dir) = extract_att {
        MetaMode::ExtractAttachments(dir)
    } else {
        return Err(CliError::new(2, "Missing meta mode flag"));
    };

    let (val, pretty) = ops::cmd_meta(&pdf, mode, output.as_deref(), password.as_deref())?;
    Ok(if pretty {
        Output::Pretty(val)
    } else {
        Output::Compact(val)
    })
}

fn run_secure(args: &[String]) -> Result<Output, CliError> {
    let mut pdf: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut encrypt = false;
    let mut decrypt = false;
    let mut user_password: Option<String> = None;
    let mut owner_password: Option<String> = None;
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--encrypt" => encrypt = true,
            "--decrypt" => decrypt = true,
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--user-password" => {
                user_password = Some(next_val(args, &mut i, "--user-password")?.to_owned());
            }
            "--owner-password" => {
                owner_password = Some(next_val(args, &mut i, "--owner-password")?.to_owned());
            }
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => pdf = Some(PathBuf::from(pos)),
        }
        i += 1;
    }
    if encrypt == decrypt {
        return Err(CliError::new(
            2,
            "Specify exactly one of --encrypt or --decrypt",
        ));
    }
    let pdf = pdf.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let output = output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?;
    ops::cmd_secure(
        &pdf,
        &output,
        encrypt,
        user_password.as_deref(),
        owner_password.as_deref(),
        password.as_deref(),
    )
    .map(Output::Compact)
}

fn run_watermark(args: &[String]) -> Result<Output, CliError> {
    let mut pdf: Option<PathBuf> = None;
    let mut stamp: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut under = false;
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stamp" => stamp = Some(PathBuf::from(next_val(args, &mut i, "--stamp")?)),
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--under" => under = true,
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => pdf = Some(PathBuf::from(pos)),
        }
        i += 1;
    }
    let pdf = pdf.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let stamp = stamp.ok_or_else(|| CliError::new(2, "Missing --stamp"))?;
    let output = output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?;
    ops::cmd_watermark(&pdf, &stamp, &output, under, password.as_deref()).map(Output::Compact)
}

fn parse_f64_arg(args: &[String], i: &mut usize, flag: &str) -> Result<f64, CliError> {
    let raw = next_val(args, i, flag)?;
    raw.parse::<f64>()
        .map_err(|_| CliError::new(2, format!("Invalid float for {flag}: {raw}")))
}

fn run_stamp(args: &[String]) -> Result<Output, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut text: Option<String> = None;
    let mut image: Option<PathBuf> = None;
    let mut x: Option<f64> = None;
    let mut y: Option<f64> = None;
    let mut pages = "1-".to_owned();
    let mut font = "Helvetica".to_owned();
    let mut font_size = 24.0;
    let mut color = "#000000".to_owned();
    let mut rotation = 0.0;
    let mut opacity = 1.0;
    let mut width: Option<f64> = None;
    let mut height: Option<f64> = None;
    let mut under = false;
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--text" => text = Some(next_val(args, &mut i, "--text")?.to_owned()),
            "--image" => image = Some(PathBuf::from(next_val(args, &mut i, "--image")?)),
            "--x" => x = Some(parse_f64_arg(args, &mut i, "--x")?),
            "--y" => y = Some(parse_f64_arg(args, &mut i, "--y")?),
            "--pages" => pages = next_val(args, &mut i, "--pages")?.to_owned(),
            "--font" => font = next_val(args, &mut i, "--font")?.to_owned(),
            "--font-size" => font_size = parse_f64_arg(args, &mut i, "--font-size")?,
            "--color" => color = next_val(args, &mut i, "--color")?.to_owned(),
            "--rotation" => rotation = parse_f64_arg(args, &mut i, "--rotation")?,
            "--opacity" => opacity = parse_f64_arg(args, &mut i, "--opacity")?,
            "--width" => width = Some(parse_f64_arg(args, &mut i, "--width")?),
            "--height" => height = Some(parse_f64_arg(args, &mut i, "--height")?),
            "--under" => under = true,
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => input = Some(PathBuf::from(pos)),
        }
        i += 1;
    }

    let stamp_args = StampArgs {
        input: input.ok_or_else(|| CliError::new(2, "Missing PDF path"))?,
        output: output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?,
        text,
        image,
        x: x.ok_or_else(|| CliError::new(2, "Missing --x"))?,
        y: y.ok_or_else(|| CliError::new(2, "Missing --y"))?,
        pages,
        font,
        font_size,
        color,
        rotation,
        opacity,
        width,
        height,
        under,
        password,
    };
    ops::cmd_stamp(&stamp_args).map(Output::Compact)
}

fn run_fill_form(args: &[String]) -> Result<Output, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut fields_json: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut flatten = false;
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fields-json" => {
                fields_json = Some(PathBuf::from(next_val(args, &mut i, "--fields-json")?));
            }
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--flatten" => flatten = true,
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => input = Some(PathBuf::from(pos)),
        }
        i += 1;
    }
    let input = input.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let fields_json = fields_json.ok_or_else(|| CliError::new(2, "Missing --fields-json"))?;
    let output = output.ok_or_else(|| CliError::new(2, "Missing -o/--output"))?;
    forms::cmd_fill_form(&input, &fields_json, &output, flatten, password.as_deref())
        .map(Output::Compact)
}

fn run_render(args: &[String]) -> Result<Output, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut pages = "1-".to_owned();
    let mut dpi: u32 = 150;
    let mut out_dir: Option<PathBuf> = None;
    let mut prefix = "page".to_owned();
    let mut password: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pages" => pages = next_val(args, &mut i, "--pages")?.to_owned(),
            "--dpi" => {
                let raw = next_val(args, &mut i, "--dpi")?;
                dpi = raw
                    .parse::<u32>()
                    .map_err(|_| CliError::new(2, format!("Invalid --dpi value: {raw}")))?;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_val(args, &mut i, "--out-dir")?));
            }
            "--prefix" => prefix = next_val(args, &mut i, "--prefix")?.to_owned(),
            "--password" => password = Some(next_val(args, &mut i, "--password")?.to_owned()),
            flag if flag.starts_with('-') => {
                return Err(CliError::new(2, format!("Unknown option: {flag}")));
            }
            pos => input = Some(PathBuf::from(pos)),
        }
        i += 1;
    }
    let input = input.ok_or_else(|| CliError::new(2, "Missing PDF path"))?;
    let out_dir = out_dir.ok_or_else(|| CliError::new(2, "Missing --out-dir"))?;
    render::cmd_render(&input, &pages, dpi, &out_dir, &prefix, password.as_deref())
        .map(Output::Pretty)
}
