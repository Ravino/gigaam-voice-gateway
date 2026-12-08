# WebSocket protocol

The gateway exposes one streaming endpoint and one health endpoint. The
default bind address is `127.0.0.1:8788`; the server is not designed to be
exposed to a network.

## Health check

```http
GET /health
```

The response is JSON:

- `ok` — true when a model is loaded;
- `backend` — configured backend name;
- `model` — model description when loaded, otherwise null;
- `model_loaded` — boolean;
- `model_error` — load error text, or null.

A failed model load does not stop the process. The health endpoint then
reports `ok: false`, and voice connections receive an error followed by an
endpoint.

## Voice stream

```text
WS /api/ws/speech_to_text/voice_stream?language=ru
```

The endpoint requires a WebSocket upgrade; a plain HTTP request receives
status 426. The optional `language` query value is normalized to a supported
code. The GigaAM RNNT model is Russian; the value is used by the Whisper
fallback and recorded in the log.

### Audio

Send binary WebSocket messages containing raw PCM:

- sample rate: 16000 Hz;
- channels: 1;
- sample format: signed 16-bit little-endian;
- no WAV header.

The server buffers arbitrary chunk sizes and processes the stream in 100 ms
packets by default. Sending 100 ms chunks is recommended, but smaller chunks
work. Audio is kept in memory only; it is not written to disk and its content
is not logged.

### Client messages

Text frames are JSON objects:

- `{"type": "CloseStream"}` — end the utterance and finalize;
- `{"type": "Finalize"}` — the same as `CloseStream`;
- `{"type": "KeepAlive"}` — ignored.

Other JSON message types are ignored. Malformed JSON is ignored. The server
keeps the connection open after finalization until the client closes it.

### Server messages

Text frames are JSON objects with a `type` field:

- `{"type": "TranscriptInterim", "data": "..."}` — cumulative draft. Replace
  the current draft with `data`; do not append it. An empty `data` clears the
  draft.
- `{"type": "TranscriptText", "data": "..."}` — final text for the utterance.
  It may be omitted when it is identical to the last draft.
- `{"type": "TranscriptEndpoint"}` — the utterance is complete. This message
  is always sent after finalization, including for silence and errors.
- `{"type": "TranscriptError", "error_code": "...", "description": "..."}` —
  the stream could not be started or the model is unavailable. An endpoint
  follows.

The RNNT path sends an empty interim before the final text so the client can
clear a draft whose last word was still being held back. The final text is
then sent only if it differs from that draft.

Drafts end on a word boundary. The last word is withheld until a space
arrives, or until it has been stable for `VOICE_STT_INTERIM_HOLD` seconds
(0.3 by default). This avoids repeated rewrites of a partially recognized
word, which is important for screen readers.

## Limits and concurrency

- WebSocket message size limit: 4 MiB.
- The default model concurrency limit is 2 (`VOICE_STT_MAX_CONCURRENCY`).
- Each connection has its own encoder and decoder state. One loaded model is
  shared by all connections.
- There is no authentication. Keep the listener on loopback or put an
  authenticated proxy in front of it.
