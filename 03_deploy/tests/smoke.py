"""Check a running service from the outside, with the standard library only. Usage: python smoke.py URL"""
import io
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import wave


def wait_until_healthy(url: str, seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                print("health:", r.read().decode())
                return
        except (urllib.error.URLError, OSError) as e:
            if time.monotonic() > deadline:
                sys.exit(f"not healthy after {seconds:.0f} s: {e}")
            time.sleep(1)


def two_second_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 200 * i / 16_000)))
                               for i in range(32_000)))
    return buffer.getvalue()


def main(url: str) -> None:
    wait_until_healthy(url)
    body = (b'--smoke\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            + two_second_wav() + b"\r\n--smoke--\r\n")
    request = urllib.request.Request(f"{url}/predict", body, {"Content-Type": "multipart/form-data; boundary=smoke"})
    with urllib.request.urlopen(request, timeout=60) as r:
        result = json.load(r)
    print("predict:", result)
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-3
    with urllib.request.urlopen(f"{url}/metrics", timeout=5) as r:
        assert 'ser_requests_total{status="200"} 1.0' in r.read().decode()
    print("smoke test passed")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
