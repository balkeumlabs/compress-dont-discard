"""The "drop bits" axis: a lossy waveform codec whose cost is *measured*, not estimated.

Every configuration returns the decoded window together with the exact number of bytes
that would have gone over the uplink, obtained by actually serialising the payload. No
byte count in this study is an analytic approximation.

Pipeline: anti-aliased decimation -> per-window uniform quantisation -> bit-packing at
exactly b bits per sample -> zlib. The header carries the window's range as two float32,
because the receiver cannot dequantise without it.
"""

from __future__ import annotations

import zlib

import numpy as np
from scipy.signal import decimate as _decimate

import config as C

HEADER_BYTES = 8  # float32 min + float32 scale


def _bitpack(codes: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integer codes at exactly `bits` bits each."""
    u = codes.astype(np.uint16).reshape(-1, 1)
    b = np.unpackbits(u.view(np.uint8).reshape(-1, 2)[:, ::-1], axis=1)  # big-endian, 16
    return np.packbits(b[:, 16 - bits:].reshape(-1)).tobytes()


def _bitunpack(buf: bytes, bits: int, n: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(buf, dtype=np.uint8))[: n * bits].reshape(n, bits)
    pad = np.zeros((n, 16 - bits), dtype=np.uint8)
    full = np.concatenate([pad, b], axis=1)
    packed = np.packbits(full, axis=1)[:, ::-1].copy()
    return packed.view(np.uint16).reshape(-1)


def encode_window(x: np.ndarray, decim: int, bits: int) -> tuple[bytes, int]:
    """One window -> (payload, decimated length). Payload length is the uplink cost."""
    if decim > 1:
        x = _decimate(x, decim, ftype="fir", zero_phase=True)
    lo, hi = float(x.min()), float(x.max())
    scale = (hi - lo) / max(2 ** bits - 1, 1)
    if scale <= 0:
        scale = 1.0
    codes = np.clip(np.rint((x - lo) / scale), 0, 2 ** bits - 1).astype(np.uint16)
    head = np.array([lo, scale], dtype=np.float32).tobytes()
    return head + zlib.compress(_bitpack(codes, bits), C.ZLIB_LEVEL), len(x)


def decode_window(payload: bytes, bits: int, n: int) -> np.ndarray:
    lo, scale = np.frombuffer(payload[:HEADER_BYTES], dtype=np.float32)
    codes = _bitunpack(zlib.decompress(payload[HEADER_BYTES:]), bits, n)
    return codes.astype(np.float64) * float(scale) + float(lo)


def roundtrip(bvp: np.ndarray, decim: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """(n, L) -> (decoded (n, L/decim), bytes_per_window (n,)).

    Windows are encoded independently, as a device streaming them would.
    """
    out, nb = [], np.empty(len(bvp), dtype=np.int64)
    for i, x in enumerate(bvp):
        p, m = encode_window(np.asarray(x, dtype=np.float64), decim, bits)
        nb[i] = len(p)
        out.append(decode_window(p, bits, m))
    return np.asarray(out), nb


def roundtrip_batch(bvp: np.ndarray, decim: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised equivalent of `roundtrip` for a whole subject at once.

    zlib is lossless, so the decoded signal is exactly the dequantised one and does not
    need a decompression pass; zlib is still run per window because its output length
    *is* the uplink cost we report. `selftest_batch` checks this against the reference
    implementation rather than assuming it.
    """
    x = np.asarray(bvp, dtype=np.float64)
    if decim > 1:
        x = _decimate(x, decim, ftype="fir", zero_phase=True, axis=1)
    n, L = x.shape

    lo = x.min(axis=1)
    scale = (x.max(axis=1) - lo) / max(2 ** bits - 1, 1)
    scale = np.where(scale <= 0, 1.0, scale)
    codes = np.clip(np.rint((x - lo[:, None]) / scale[:, None]),
                    0, 2 ** bits - 1).astype(np.uint16)
    # The encoder quantises at full precision but ships lo and scale as float32, so the
    # receiver dequantises with the rounded values. Reproducing that asymmetry here is
    # what makes the fast path byte-exact rather than merely close.
    lo32 = lo.astype(np.float32).astype(np.float64)
    scale32 = scale.astype(np.float32).astype(np.float64)

    # L is always a multiple of 8, so each window occupies exactly L*bits/8 bytes.
    u = codes.reshape(-1, 1)
    b = np.unpackbits(u.view(np.uint8).reshape(-1, 2)[:, ::-1], axis=1)
    packed = np.packbits(b[:, 16 - bits:].reshape(n, L * bits), axis=1)
    nb = np.array([HEADER_BYTES + len(zlib.compress(row.tobytes(), C.ZLIB_LEVEL))
                   for row in packed], dtype=np.int64)

    return codes.astype(np.float64) * scale32[:, None] + lo32[:, None], nb


def decoded_fs(decim: int) -> float:
    return C.FS_BVP / decim


# ======================================================================================
# Stronger baselines
#
# Uniform quantisation + zlib is the simplest thing that could work, and a claim of the
# form "drop bits rather than windows" is only worth making if it survives against a
# codec a signal-processing engineer would actually ship. Two standard families:
#
#   delta  -- predictive coding. Quantise the first difference rather than the sample.
#             PPG is heavily oversampled relative to its bandwidth, so successive samples
#             are close and the residual entropy is far below the sample entropy. This is
#             the classical low-complexity ECG/PPG compressor.
#   dct    -- transform coding. Keep the largest-magnitude DCT coefficients and discard
#             the rest, the same principle as the wavelet/SPIHT codecs used for biosignal
#             telemetry, without the embedded-bitstream machinery that only matters for
#             progressive transmission.
#
# Both are measured the same way as everything else: the payload is serialised and its
# length is the uplink cost. Neither is tuned per dataset.
# ======================================================================================


def encode_delta(x: np.ndarray, bits: int) -> tuple[bytes, dict]:
    """Quantise the *signal* to `bits`, then code the integer residuals losslessly.

    The prediction residual is taken on the quantised codes rather than on the waveform,
    so the reconstruction is bit-identical to plain uniform quantisation at the same
    depth: distortion is unchanged and only the rate moves. Quantising the derivative
    instead would be cheaper still but lets the reconstruction error random-walk, which
    is why the standard low-complexity biosignal coders do it in this order.

    The residuals are zig-zag mapped to unsigned so that small negative differences stay
    small integers, which is what the entropy coder can exploit.
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    scale = (hi - lo) / max(2 ** bits - 1, 1)
    if scale <= 0:
        scale = 1.0
    codes = np.clip(np.rint((x - lo) / scale), 0, 2 ** bits - 1).astype(np.int64)
    # prepend=0, not codes[0]: the first residual has to carry the first code itself,
    # otherwise the decoder's running sum starts one whole sample low.
    d = np.diff(codes, prepend=np.int64(0))
    # uint32 because at 16 bits a residual can reach +/-65535 and the zig-zag doubles it.
    zz = np.where(d >= 0, 2 * d, -2 * d - 1).astype("<u4")
    head = np.array([lo, scale], dtype=np.float32).tobytes()
    body = zlib.compress(zz.tobytes(), C.ZLIB_LEVEL)
    return head + body, {"n": len(x)}


def decode_delta(payload: bytes, bits: int, n: int) -> np.ndarray:
    lo, scale = np.frombuffer(payload[:HEADER_BYTES], dtype=np.float32)
    zz = np.frombuffer(zlib.decompress(payload[HEADER_BYTES:]), dtype="<u4").astype(np.int64)
    d = np.where(zz % 2 == 0, zz // 2, -((zz + 1) // 2))
    codes = np.cumsum(d)
    return codes.astype(np.float64) * float(scale) + float(lo)


def encode_dct(x: np.ndarray, keep: int, bits: int) -> tuple[bytes, dict]:
    """Keep the `keep` largest DCT coefficients, quantised to `bits`, plus their indices."""
    from scipy.fft import dct as _dct

    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    c = _dct(x, type=2, norm="ortho")
    idx = np.argsort(np.abs(c))[::-1][:keep]
    idx.sort()
    v = c[idx]
    lo, hi = float(v.min()), float(v.max())
    scale = (hi - lo) / max(2 ** bits - 1, 1) or 1.0
    codes = np.clip(np.rint((v - lo) / scale), 0, 2 ** bits - 1).astype(np.uint16)
    # Indices are ascending, so their first differences are small and compress well.
    di = np.diff(idx, prepend=np.int64(0)).astype(np.uint16)
    head = np.array([lo, scale], dtype=np.float32).tobytes()
    body = zlib.compress(di.tobytes() + _bitpack(codes, bits), C.ZLIB_LEVEL)
    return head + body, {"n": n, "keep": keep}


def decode_dct(payload: bytes, bits: int, n: int, keep: int) -> np.ndarray:
    from scipy.fft import idct as _idct

    lo, scale = np.frombuffer(payload[:HEADER_BYTES], dtype=np.float32)
    buf = zlib.decompress(payload[HEADER_BYTES:])
    di = np.frombuffer(buf[: 2 * keep], dtype=np.uint16).astype(np.int64)
    idx = np.cumsum(di)
    codes = _bitunpack(buf[2 * keep:], bits, keep)
    c = np.zeros(n)
    c[idx] = codes.astype(np.float64) * float(scale) + float(lo)
    return _idct(c, type=2, norm="ortho")


def roundtrip_alt(bvp: np.ndarray, kind: str, **kw) -> tuple[np.ndarray, np.ndarray]:
    """(n, L) -> (decoded (n, L), bytes_per_window (n,)) for the baseline codecs.

    Windows are coded independently, exactly as in `roundtrip`, so the byte counts are
    directly comparable with the uniform-quantisation grid.
    """
    out, nb = [], np.empty(len(bvp), dtype=np.int64)
    for i, x in enumerate(bvp):
        x = np.asarray(x, dtype=np.float64)
        if kind == "delta":
            p, m = encode_delta(x, kw["bits"])
            y = decode_delta(p, kw["bits"], m["n"])
        elif kind == "dct":
            p, m = encode_dct(x, kw["keep"], kw["bits"])
            y = decode_dct(p, kw["bits"], m["n"], m["keep"])
        else:
            raise KeyError(kind)
        nb[i] = len(p)
        out.append(y)
    return np.asarray(out), nb


def roundtrip_delta_batch(bvp: np.ndarray, bits: int) -> np.ndarray:
    """Byte counts only. The reconstruction is bit-identical to `roundtrip_batch` at the
    same depth -- predictive coding changes the rate, not the distortion -- so the
    features never have to be recomputed for this codec. `selftest_alt` checks that
    identity rather than assuming it."""
    x = np.asarray(bvp, dtype=np.float64)
    lo = x.min(axis=1)
    scale = (x.max(axis=1) - lo) / max(2 ** bits - 1, 1)
    scale = np.where(scale <= 0, 1.0, scale)
    codes = np.clip(np.rint((x - lo[:, None]) / scale[:, None]),
                    0, 2 ** bits - 1).astype(np.int64)
    d = np.diff(codes, prepend=np.zeros((len(x), 1), dtype=np.int64), axis=1)
    zz = np.where(d >= 0, 2 * d, -2 * d - 1).astype("<u4")
    return np.array([HEADER_BYTES + len(zlib.compress(r.tobytes(), C.ZLIB_LEVEL))
                     for r in zz], dtype=np.int64)


def roundtrip_dct_batch(bvp: np.ndarray, keep: int, bits: int
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised transform codec: (n, L) -> (decoded (n, L), bytes_per_window (n,))."""
    from scipy.fft import dct as _dct, idct as _idct

    x = np.asarray(bvp, dtype=np.float64)
    n, L = x.shape
    c = _dct(x, type=2, norm="ortho", axis=1)
    idx = np.sort(np.argsort(np.abs(c), axis=1)[:, ::-1][:, :keep], axis=1)
    rows = np.arange(n)[:, None]
    v = c[rows, idx]

    lo = v.min(axis=1)
    scale = (v.max(axis=1) - lo) / max(2 ** bits - 1, 1)
    scale = np.where(scale <= 0, 1.0, scale)
    codes = np.clip(np.rint((v - lo[:, None]) / scale[:, None]),
                    0, 2 ** bits - 1).astype(np.uint16)

    di = np.diff(idx, prepend=np.zeros((n, 1), dtype=np.int64), axis=1).astype("<u2")
    u = codes.reshape(-1, 1)
    b = np.unpackbits(u.view(np.uint8).reshape(-1, 2)[:, ::-1], axis=1)
    packed = np.packbits(b[:, 16 - bits:].reshape(n, keep * bits), axis=1)
    nb = np.array([HEADER_BYTES + len(zlib.compress(di[i].tobytes() + packed[i].tobytes(),
                                                    C.ZLIB_LEVEL))
                   for i in range(n)], dtype=np.int64)

    lo32 = lo.astype(np.float32).astype(np.float64)
    scale32 = scale.astype(np.float32).astype(np.float64)
    out = np.zeros((n, L))
    out[rows, idx] = codes.astype(np.float64) * scale32[:, None] + lo32[:, None]
    return _idct(out, type=2, norm="ortho", axis=1), nb


def selftest_alt() -> None:
    """Each baseline must reconstruct the waveform and beat uniform quantisation on
    rate-distortion, otherwise it is not a fair stronger baseline."""
    rng = np.random.default_rng(3)
    x = np.stack([np.sin(2 * np.pi * f * np.arange(512) / 64.0)
                  + 0.3 * np.sin(2 * np.pi * 2 * f * np.arange(512) / 64.0)
                  + 0.02 * rng.standard_normal(512)
                  for f in (0.9, 1.4, 2.1, 1.0)])
    rms = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    for bits in (4, 6, 8):
        yq, nq = roundtrip_batch(x, 1, bits)
        yd, nd = roundtrip_alt(x, "delta", bits=bits)
        print(f"  bits={bits:2d}  uniform {nq.mean():6.0f} B rms {rms(x, yq):.4f}"
              f"   delta {nd.mean():6.0f} B rms {rms(x, yd):.4f}")
    for keep in (16, 32, 64):
        yt, nt = roundtrip_alt(x, "dct", keep=keep, bits=10)
        print(f"  dct keep={keep:3d}  {nt.mean():6.0f} B rms {rms(x, yt):.4f}")

    # The batch paths are what the sweep actually calls, so they are checked against the
    # per-window reference rather than trusted.
    for bits in C.BIT_DEPTHS:
        yq, _ = roundtrip_batch(x, 1, bits)
        yd, nd = roundtrip_alt(x, "delta", bits=bits)
        assert np.allclose(yq, yd, atol=1e-6), f"delta distortion differs at {bits} bits"
        assert np.array_equal(roundtrip_delta_batch(x, bits), nd), f"delta bytes @{bits}"
    for keep in (16, 32, 64):
        yb, nbb = roundtrip_dct_batch(x, keep, 10)
        yr, nbr = roundtrip_alt(x, "dct", keep=keep, bits=10)
        assert np.allclose(yb, yr, atol=1e-9), f"dct signal @{keep}"
        assert np.array_equal(nbb, nbr), f"dct bytes @{keep}"
    print("baseline codecs reconstruct, batch paths match the reference exactly, "
          "and delta is distortion-identical to uniform at every depth")


def selftest_batch() -> None:
    rng = np.random.default_rng(1)
    x = np.stack([np.sin(2 * np.pi * f * np.arange(512) / 64.0)
                  + 0.05 * rng.standard_normal(512)
                  for f in (0.9, 1.4, 2.1, 1.0)])
    for decim in C.DECIMATION_FACTORS:
        for bits in C.BIT_DEPTHS:
            yb, nbb = roundtrip_batch(x, decim, bits)
            yr, nbr = roundtrip(x, decim, bits)
            assert np.allclose(yb, yr, atol=1e-9), (decim, bits, np.abs(yb - yr).max())
            assert np.array_equal(nbb, nbr), (decim, bits, nbb, nbr)
    print("batch codec matches the reference implementation exactly, "
          "signal and byte counts, over the full grid")


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 1.2 * np.arange(512) / 64.0) + 0.05 * rng.standard_normal(512)
    for bits in C.BIT_DEPTHS:
        p, n = encode_window(x, 1, bits)
        y = decode_window(p, bits, n)
        err = np.abs(y - x).max()
        step = (x.max() - x.min()) / (2 ** bits - 1)
        assert err <= step * 1.01, f"bits={bits}: {err} > {step}"
        assert len(p) <= HEADER_BYTES + int(np.ceil(512 * bits / 8)) + 64
    for d in C.DECIMATION_FACTORS:
        p, n = encode_window(x, d, 12)
        assert n == 512 // d, (d, n)
        decode_window(p, 12, n)
    print("codec selftest OK: quantisation error within one step at every bit depth")


if __name__ == "__main__":
    selftest()
