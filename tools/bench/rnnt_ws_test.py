#!/usr/bin/env python3
"""Send a WAV to the local RNNT gateway over its voice WebSocket."""
import argparse
import asyncio
import json
import time
import wave

import aiohttp


async def run(args):
    with wave.open(args.wav, "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        pcm = handle.readframes(handle.getnframes())

    frame_bytes = int(16000 * args.frame_ms / 1000) * 2
    started = time.monotonic()
    messages = []
    done = asyncio.Event()

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(args.url) as ws:

            async def receiver():
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        try:
                            payload = json.loads(message.data)
                        except ValueError:
                            continue
                        elapsed = time.monotonic() - started
                        kind = payload.get("type")
                        data = payload.get("data", "")
                        messages.append((elapsed, kind, data))
                        if kind == "TranscriptInterim":
                            print(
                                f"{elapsed:7.3f} interim {len(data):4d} "
                                f"{data[:100]!r} ... {data[-60:]!r}",
                                flush=True,
                            )
                        else:
                            print(
                                f"{elapsed:7.3f} {kind} {len(data):4d} "
                                f"{data[:160]!r}",
                                flush=True,
                            )
                        if kind == "TranscriptEndpoint":
                            done.set()
                    elif message.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        done.set()
                        break

            receive_task = asyncio.create_task(receiver())

            for offset in range(0, len(pcm), frame_bytes):
                if done.is_set():
                    break
                await ws.send_bytes(pcm[offset : offset + frame_bytes])
                if not args.fast:
                    target = started + (offset + frame_bytes) / 32000.0
                    delay = target - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)

            if not done.is_set():
                await ws.send_str(json.dumps({"type": "CloseStream"}))
            try:
                await asyncio.wait_for(done.wait(), timeout=args.timeout)
            except asyncio.TimeoutError:
                print("TIMEOUT waiting for endpoint", flush=True)

            receive_task.cancel()
            try:
                await receive_task
            except asyncio.CancelledError:
                pass

    return messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument(
        "--url",
        default=(
            "ws://127.0.0.1:8788/api/ws/speech_to_text/voice_stream"
            "?language=ru"
        ),
    )
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--frame-ms", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out")
    args = parser.parse_args()
    messages = asyncio.run(run(args))
    finals = [data for _, kind, data in messages if kind == "TranscriptText" and data.strip()]
    interims = [data for _, kind, data in messages if kind == "TranscriptInterim" and data.strip()]
    print("---")
    print("non-empty interims:", len(interims))
    final = finals[-1] if finals else (interims[-1] if interims else "")
    print("final:", final)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(final)


if __name__ == "__main__":
    main()
