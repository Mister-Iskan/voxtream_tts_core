# VoXtream3 TTS Core

[Русская версия](README.ru.md)

The local speech synthesis engine for the [VoXtream3 TTS plugin for Obsidian](https://github.com/Mister-Iskan/voxtream_tts_obsidian). The plugin sends the entire selection as a single JSONL command over `stdin`. The core uses local model weights and streams PCM audio packets and other events over `stdout` as it generates speech.

## License

The core code is licensed under [MIT](LICENSE). Dependencies and model weights have their own licenses. The [VoXtream3 model weights](https://huggingface.co/herimor/voxtream3) are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Running the core from Obsidian

To use an external Python environment, select its Python interpreter in the plugin settings. The plugin runs `python -P -u -m tts_core` and reuses the loaded model across requests. The core exits when `stdin` closes. The plugin manages the idle timeout.

The built-in voices are `male` and `female`. To use a custom voice, pass the name of an MP3 file in `~/.tts-core/voices`, or start the core with `--voices-dir /path/to/voices`. Only the host can set this directory at startup. JSONL commands cannot change it. Voice files are not included in the package.

If the first request is in Russian, the core verifies and loads RUAccent in parallel with the model. Otherwise, it waits until the first Russian request to load the stress dictionary.

When constructing the transformers, VoXtream 0.3.0 immediately replaces the standard Llama token embedding tables with `Identity`. The core therefore allocates only one row for each table. This does not change the phoneme vocabulary or the model weights. Recheck `prepare_transformer` when upgrading VoXtream.

## JSONL protocol

By default the core uses v1. With `params.streamVersion: 2` it sends `ready` after model initialization and before audio, with `streamVersion: 2` and `windowPackets: 20`. Each packet is at most 240 ms. Send one `consumed` per played or discarded packet. Older cores can send audio without `ready`; use a three-packet window in that case.

Send one UTF-8 JSON object per line. Each line contains a single command or event. Diagnostics go to `stderr`. Here is a request the Obsidian plugin can send:

```json
{"action":"speak","id":"read-1","params":{"text":"The man was sitting high above the ground.","language":"en","voice":"male","cleanup":false,"audioMode":"pcm","speakingRate":4}}
```

- **Language and text.** `language` specifies one of the [80 supported languages](tts_core/languages.json) for the entire request. VoXtream3 handles numbers and word stress. It preserves manually marked stress in Russian text. Set `cleanup: true` to strip Markdown formatting and rejoin words split across a single line break. Use `cleanup: false` for plain text.
- **Audio.** The core returns Base64-encoded mono `s16le` packets with a `sampleRate`. Set `audioMode` to `"pcm"` or omit it. Clients that previously used WAV must switch to PCM. Sending `audioMode: "wav"` makes the CLI exit with code 2. The optional `speakingRate` ranges from 2 to 6 syllables per second and defaults to 4.
- **Text groups.** For `speak`, the core splits text into groups of up to 720 characters. It prefers the last suitable punctuation mark in the second half of a group. Otherwise, it uses the nearest space before the limit. The `sentenceIndex` field identifies the group.
- **Events.** In v1 the usual sequence is `started` → `audio` → `completed`. An `error` can arrive before `started`. Every event includes the request `id`. The `completed` event marks the end of synthesis, not the end of playback.
- **Acknowledgments.** After playing or discarding each packet, send `{"action":"consumed","id":"read-1"}`. In v1 the core pauses after three unacknowledged packets. To load the model silently, send a short phrase in the selected language and voice. Acknowledge each packet immediately instead of sending it to the player.
- **Cancellation and skipping.** Send `{"action":"cancel","id":"read-1"}` to cancel the request. A canceled request may not emit `completed`. Ignore late events with its old `id`. A new `speak` request replaces the previous one. The `skip` command uses `sentenceIndex` to skip a group, which may contain more than one sentence.
- **Limits.** Each input line can contain up to 192 KiB. The text limit is 24,000 characters and the `id` limit is 96 characters. An invalid command makes the CLI exit with code 2. Keep `stdin` open while waiting for results.

JSONL over `stdin` and `stdout` is the only supported synthesis interface. The Python classes are internal.

## Architecture

```text
stdin → Bridge.dispatch() → CommandQueue → SpeechRuntime.main()
                                          command.execute(api)
                                                  ↓
                   VoXtreamWrapper ← VoXtreamAPI worker thread
                          ↓
                    PCM → audio.py → Bridge.emit() → stdout
```

- `Bridge` reads JSONL on a separate thread. `Bridge.parse_command()` validates each line and returns an immutable Pydantic command. The queue never stores raw strings.
- `CommandQueue()` holds one pending command. `get()` removes and returns it. At EOF, the queue delivers the last pending command. If the connection breaks, it wakes waiting threads and discards any pending command.
- `SpeechRuntime.main()` calls `execute(api)`. If execution fails, the core emits an `error` with the request ID, logs the error type, and continues the loop. Invalid JSONL is rejected before it reaches the queue, with exit code 2.
- `VoXtreamAPI` manages sessions. Synthesis runs on a worker thread, so the main loop can accept commands while the model generates audio or waits for acknowledgments.
- `VoXtreamWrapper` loads the model, caches the voice encoding, and produces PCM frames. `SpeechSession` tracks cancellation, the skip position, and the number of free buffer slots.

| JSONL action | Command | Method call |
|---|---|---|
| `speak` | `SpeakCommand` | `api.speak(request_id, params)` |
| `cancel` | `CancelCommand` | `api.cancel(request_id)` |
| `skip` | `SkipCommand` | `api.skip(request_id, group_index)` |
| `consumed` | `ConsumedCommand` | `api.consumed(request_id)` |

## Model weights

[VoXtream3](https://huggingface.co/herimor/voxtream3) is a model by Nikita Torgashov, Gustav Eje Henter, and Gabriel Skantze. The weights are downloaded separately from the official source. Do not clone someone else’s voice without their consent.

## Plugin compatibility

The core supports JSONL v1 and v2. With `streamVersion: 2`, the core sends `ready` before audio. The player acknowledges each played or discarded packet with `consumed`.

### Streaming and cancellation

The core preserves the group indices expected by the plugin. For dense text, the adapter may split a group into several model utterances. All packets from the group keep the same index.

In v2 the model streams the current group while preparing the next text. Synthesis can run up to five groups ahead, with at most 16 MiB of unsent PCM. The separate delivery window stays at 20 packets. Playback waits are excluded from CPU tuning.

On Windows and macOS the GGUF backend measures frame generation during ordinary playback and adjusts PyTorch and llama.cpp independently. A fast default skips the trials. When `VOXTREAM_PROMPT_CACHE` is set, the core remembers its choice and loads the voice encoders only on a voice cache miss.

If the model reaches its limit before finishing an utterance, the core emits an `error` even if it has already streamed some audio. Do not replay the portion already received. Cancellation does not require a final event. For an existing request, you can send `skip` even before `started`.

The model loads only when the core reaches the first group that has not been skipped. If the buffer is full, cancellation and skipping wake the worker immediately without polling. If the connection breaks, the plugin must start a new process.

### Model resources

Preparation runs in a separate process. [`tts_core/synthesis/assets.json`](tts_core/synthesis/assets.json) lists pinned revisions and SHA-256 checksums for VoXtream3, GGUF, Mimi, and RUAccent, including the `koziev` code in the snapshot. The core checks the ReDimNet2 encoder against a separately pinned SHA-256 checksum.

Normal startup verifies local resources. Missing or corrupt files cause an error. If a file is corrupt, restore it from the verified revision and repeat preparation. Russian and English use eSpeak. Importing the optional `g2p_en` frontend does not download NLTK dictionaries.

### Custom voices

The core checks the metadata of the open MP3 file. On a cache miss, it makes a temporary copy in a private directory. It compares the decoded frame count with the MP3 header to detect truncated files. Validation and encoding use the same copy.

The temporary directory is removed when the operation finishes, including on exceptions. Forcibly terminating the process may leave files in the system’s temporary directory. The last encoding stays in memory. An absolute `VOXTREAM_PROMPT_CACHE` directory enables local safetensors caching keyed by model and voice content. Treat these files as private voice data.
