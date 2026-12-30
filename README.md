# hermes-asr

The speech-to-text program [Hermes Agent](https://github.com/NousResearch/hermes-agent) runs on your machine. It is a
small command-line wrapper around [tinyasr](https://github.com/dkaraush/tinyasr) by Telegram, with three fixes for
words it dropped. One static program of about 1 MB, nothing to install, for Windows, macOS and Linux on Intel and ARM.

```sh
# which language is it? (first 30 seconds)
hermes-asr detect --lid tinylid.bin --vad silero_vad.onnx < audio.pcm
{"language":"en","p":0.9991,"speech":1.18}

# transcribe it
hermes-asr transcribe --model en-ru-uk.tzf --vad silero_vad.onnx --language en < audio.pcm
{"text":"Hello there.","duration":1.42}
```

Audio is 16 kHz mono signed 16-bit little-endian PCM on standard input, for example from
`ffmpeg -i note.ogg -ac 1 -ar 16000 -f s16le -`. Models come from
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and must be gunzipped; `models.json`
lists the revision, checksums and languages this version is tested with. Errors go to standard error with a non-zero
exit status.

## The patches

| Patch | What was lost without it | From |
|---|---|---|
| `01-keep-first-word` | The first word, when speech starts right after silence | [tinyasr#84](https://github.com/dkaraush/tinyasr/pull/84) by @Timotty |
| `02-keep-tail-after-pause` | Speech after a pause near the end of a recording | [tinyasr#109](https://github.com/dkaraush/tinyasr/pull/109) by @umeshtharukaofficial |
| `03-beam-never-drops-phrases` | Whole phrases in long sentences (58 of 80 words in one test) | Extends [tinyasr#92](https://github.com/dkaraush/tinyasr/pull/92) by @kessenma to every model |

## Taking a newer tinyasr

1. Put the new commit in `UPSTREAM`, delete the patches it already includes, run `./vendor.sh`.
2. Update `models.json` if the model files changed.
3. Raise the version in `Cargo.toml`, push, and check that every platform is green.
4. Push a tag `vX.Y.Z`. The workflow builds, tests and publishes the release with checksums and build provenance.

`python3 tests/run.py path/to/hermes-asr` runs the tests against any build.
