//! One-shot speech recognition: 16 kHz mono s16le PCM on stdin, one JSON object on stdout.
//!
//! A process per clip keeps a crash in native code out of the caller and leaves no model resident.
use std::io::{Read, Write};
use std::process::exit;

use tinyasr::{DEFAULT_BEAM, Models, Transcription, lid};

#[cfg(target_env = "musl")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const USAGE: &str = "usage:
  hermes-asr --version
  hermes-asr detect --lid FILE --vad FILE [--candidates en,ru,...] [--threads N] < pcm_s16le_16k_mono
  hermes-asr transcribe --model FILE --vad FILE --language CODE [--beam N] [--context TEXT] [--threads N] < pcm";

const RATE: usize = tinyasr::SAMPLE_RATE as usize;
/// Quiet lead-in: the voice detector needs a moment of silence before the first word to open on it.
const LEAD: usize = RATE / 2;
/// Language detection reads at most this much audio.
const DETECT: usize = RATE * 30;

fn fail(message: &str) -> ! {
    eprintln!("hermes-asr: {message}");
    exit(2)
}

struct Args(Vec<(String, String)>);

impl Args {
    fn parse(raw: &[String], known: &[&str]) -> Args {
        let mut out = Vec::new();
        let mut it = raw.iter();
        while let Some(flag) = it.next() {
            let name = flag.strip_prefix("--").filter(|n| known.contains(n)).unwrap_or_else(|| fail(&format!("unknown option {flag}\n{USAGE}")));
            let value = it.next().unwrap_or_else(|| fail(&format!("{flag} needs a value")));
            out.push((name.to_string(), value.clone()));
        }
        Args(out)
    }
    fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }
    fn need(&self, name: &str) -> &str {
        self.get(name).unwrap_or_else(|| fail(&format!("--{name} is required\n{USAGE}")))
    }
    fn number(&self, name: &str, default: usize) -> usize {
        self.get(name).map_or(default, |v| v.parse().ok().filter(|n| (1..=64).contains(n)).unwrap_or_else(|| fail(&format!("--{name} must be 1-64"))))
    }
    fn bytes(&self, name: &str) -> Vec<u8> {
        let path = self.need(name);
        std::fs::read(path).unwrap_or_else(|e| fail(&format!("cannot read {path}: {e}")))
    }
}

/// Up to `samples` samples from stdin; empty at the end of the audio.
fn read_pcm(input: &mut impl Read, samples: usize) -> Vec<f32> {
    let mut raw = Vec::with_capacity(samples * 2);
    input.take(samples as u64 * 2).read_to_end(&mut raw).unwrap_or_else(|e| fail(&format!("cannot read audio: {e}")));
    raw.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
}

fn json(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn detect(args: &Args) -> String {
    let mut model = lid::Model::from_bytes(&args.bytes("lid")).unwrap_or_else(|e| fail(&format!("bad --lid file: {e:?}")));
    model.set_vad(&args.bytes("vad")).unwrap_or_else(|e| fail(&format!("bad --vad file: {e:?}")));
    model.set_threads(args.number("threads", 4));
    let pcm = read_pcm(&mut std::io::stdin().lock(), DETECT);
    let candidates: Vec<&str> = args.get("candidates").unwrap_or("").split(',').filter(|c| !c.is_empty()).collect();
    // Seconds of speech, not of recording: a caller trusts a guess from two words less than one from ten.
    let speech = model.speech_ranges(&pcm).map_or(0, |r| r.iter().map(|(a, b)| b - a).sum::<usize>()) as f64 / RATE as f64;
    let (language, p) = model.detect(&pcm, &candidates).map_or(("null".into(), 0.0), |(l, p)| (json(&l), p));
    format!("{{\"language\":{language},\"p\":{p:.4},\"speech\":{speech:.2}}}")
}

fn transcribe(args: &Args) -> String {
    let (asr, vad) = (args.bytes("model"), args.bytes("vad"));
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap_or_else(|e| fail(&format!("bad model: {e}")));
    drop((asr, vad));
    models.set_threads(args.number("threads", 4));
    let mut t = Transcription::new(&models, args.need("language"), args.number("beam", DEFAULT_BEAM)).unwrap_or_else(|e| fail(&e));
    if let Some(context) = args.get("context") {
        t.set_context(&[(context, 1.0)], 0.0);
    }
    let mut stdin = std::io::stdin().lock();
    let (mut text, mut heard) = (String::new(), 0usize);
    t.push(&vec![0.0; LEAD]);
    loop {
        // Ten seconds at a time: a long recording never sits in memory whole.
        let pcm = read_pcm(&mut stdin, RATE * 10);
        heard += pcm.len();
        let end = pcm.is_empty();
        if end { t.finish() } else { t.push(&pcm) }
        for words in t.by_ref() {
            for w in words {
                if !text.is_empty() && !w.join {
                    text.push(' ');
                }
                text.push_str(&w.text);
            }
        }
        if end {
            break;
        }
    }
    format!("{{\"text\":{},\"duration\":{:.2}}}", json(&text), heard as f64 / RATE as f64)
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let out = match raw.first().map(String::as_str) {
        Some("--version") => format!("hermes-asr {} (tinyasr API {})", env!("CARGO_PKG_VERSION"), tinyasr::version()),
        Some("detect") => detect(&Args::parse(&raw[1..], &["lid", "vad", "candidates", "threads"])),
        Some("transcribe") => transcribe(&Args::parse(&raw[1..], &["model", "vad", "language", "beam", "context", "threads"])),
        _ => fail(USAGE),
    };
    if writeln!(std::io::stdout(), "{out}").is_err() {
        exit(1)
    }
}
