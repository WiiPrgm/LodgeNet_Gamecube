#!/usr/bin/env python3
# =============================================================================
# ng3crypt4.py -- LodgeNet/SONIFI NG3 GameCube bank tool (fast version)
#
# Same cipher and output as ng3crypt3.py, byte for byte:
#   8-byte block i of payload:   C = DES-ECB_K( P ^ T(i) )
#       K = 92 07 2A 6B 1C 6B E3 73
#   T = per-sector tweak stream: 28-bit LFSR, s = 0x08247984 ^ sectorIndex,
#       poly x^28+x^12+1, scrambled 64-bit view per 8-byte block.
#   Preamble (0x8000 bytes) uses sector base 3,000,000.
#   0x832 = CRC-16/XMODEM of the decrypted payload (big-endian); flag 01 @ 0x844.
#
# Why it's faster:
#   * The tweak is linear over GF(2) in the LFSR state, so for a chunk of 2^k
#     sectors starting at an aligned sector c:
#         tweak(c + i) = tweak(i) XOR F(c)       (F = seedless tweak, one sector)
#     The tweak for sectors 0..2^k-1 is built once; each chunk then needs only
#     one 512-byte F(c), repeated, instead of 64 LFSR steps per sector.
#   * XORs are done as Python big-int XORs (C speed) instead of per-byte zip.
#   * Chunks are spread across CPU cores; output order is preserved.
#   * Encrypt streams the ISO (no 1.4 GB read into RAM) and back-fills the
#     header CRC at the end, so it's a single pass.
#
# Commands:
#   decrypt <bank.bin> <out.iso>     bank -> ISO (prefix checksum verified)
#   encrypt <game.iso> <out.bin>     ISO -> bank (zero blob; CRC computed)
#   dump-prefix <bank.bin>           show decrypted preamble fields
#   crc <game.iso>                   CRC-16/XMODEM of an image
# Options (after the command's arguments):
#   -j N    worker processes (default: all cores)
# =============================================================================
import sys
import os
import binascii
import time
from collections import deque
from multiprocessing import Pool
from Crypto.Cipher import DES

KEY = bytes.fromhex("92072A6B1C6BE373")
HDR = 0x8000
SEED = 0x08247984
PREAMBLE_BASE = 3000000
K = 11                      # chunk = 2^11 sectors = 1 MiB
CHUNK_SECT = 1 << K
CHUNK = CHUNK_SECT * 512


def _rev8(x):
    x = ((x & 0x55) << 1) | ((x >> 1) & 0x55)
    x = ((x & 0x33) << 2) | ((x >> 2) & 0x33)
    return ((x << 4) | (x >> 4)) & 0xFF


def _stream(state):
    """512 tweak bytes starting from a raw 28-bit LFSR state."""
    s = state & 0x0FFFFFFF
    out = bytearray()
    for _ in range(64):
        o0 = (s >> 7) & 0xFF
        out += bytes((
            o0,
            _rev8((s >> 6) & 0x7F) | ((s >> 11) & 1),
            (s >> 3) & 0xFF,
            (((s & 7) << 5) | (s >> 23)) & 0xFF,
            ((((s >> 19) & 0xF) << 4) | (_rev8((s >> 20) & 0xF) >> 4)) & 0xFF,
            (s >> 15) & 0xFF,
            o0,
            (((s & 0x7F) << 1) | (s >> 27)) & 0xFF,
        ))
        s = (s >> 1) | (((s ^ (s >> 16)) & 1) << 27)
    return bytes(out)


def sector_tweak(sector_index):
    """Reference (slow) tweak for one sector; same as ng3crypt2/3."""
    return _stream(SEED ^ sector_index)


# ---- fast tweak via linearity ----------------------------------------------
_BASIS = [int.from_bytes(_stream(1 << j), "little") for j in range(28)]
_T0 = None   # tweak for sectors 0..CHUNK_SECT-1, as a big int


def _init_worker():
    global _T0, _DES
    _T0 = int.from_bytes(b"".join(sector_tweak(i) for i in range(CHUNK_SECT)),
                         "little")
    _DES = DES.new(KEY, DES.MODE_ECB)


def _chunk_tweak_int(first_sector, nbytes):
    """Tweak for nbytes starting at sector first_sector (multiple of CHUNK_SECT)."""
    f = 0
    c = first_sector & 0x0FFFFFFF
    j = 0
    while c:
        if c & 1:
            f ^= _BASIS[j]
        c >>= 1
        j += 1
    if f:
        rep = int.from_bytes(f.to_bytes(512, "little") * CHUNK_SECT, "little")
        t = _T0 ^ rep
    else:
        t = _T0
    if nbytes < CHUNK:
        t &= (1 << (8 * nbytes)) - 1
    return t


def _xor_tweak(data, first_sector):
    n = len(data)
    v = int.from_bytes(data, "little") ^ _chunk_tweak_int(first_sector, n)
    return v.to_bytes(n, "little")


def _enc_job(args):
    first_sector, data = args
    return _DES.encrypt(_xor_tweak(data, first_sector))


def _dec_job(args):
    first_sector, data = args
    return _xor_tweak(_DES.decrypt(data), first_sector)


# ---- preamble -----------------------------------------------------------------
def _preamble_tweak():
    return b"".join(sector_tweak(s) for s in range(PREAMBLE_BASE, PREAMBLE_BASE + 64))


def _xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b))


def build_preamble(crc):
    ph = bytearray(HDR)
    ph[0] = ph[1] = 0xFF
    ph[0x82E] = 0xE0; ph[0x82F] = 0x06
    ph[0x832] = crc >> 8; ph[0x833] = crc & 0xFF
    ph[0x844] = 0x01
    return DES.new(KEY, DES.MODE_ECB).encrypt(_xor(ph, _preamble_tweak()))


def read_preamble(bank_path):
    hdr = open(bank_path, "rb").read(HDR)
    return _xor(DES.new(KEY, DES.MODE_ECB).decrypt(hdr), _preamble_tweak())


# ---- drivers -------------------------------------------------------------------
def _chunks(f, total):
    off = 0
    while True:
        d = f.read(CHUNK)
        if not d:
            return
        if len(d) % 8:
            sys.exit("input length is not a multiple of 8 bytes")
        yield (off // 512, d)
        off += len(d)


def _progress(done, total, t0):
    el = time.time() - t0
    print("\r%6.1f%%  %6.1f MB/s" % (100 * done / total, done / max(el, 1e-9) / 1e6),
          end="", flush=True)


def _pipeline(pool, func, items, jobs):
    """Run func over items on the pool, yielding results in order while keeping
    at most 2*jobs chunks in flight (bounded memory)."""
    window = deque()
    for item in items:
        window.append(pool.apply_async(func, (item,)))
        if len(window) >= 2 * jobs:
            yield window.popleft().get()
    while window:
        yield window.popleft().get()


def encrypt(iso_path, out_path, jobs):
    total = os.path.getsize(iso_path)
    t0 = time.time()
    crc = 0
    done = 0
    with open(iso_path, "rb") as fi, open(out_path, "wb") as fo, \
            Pool(jobs, initializer=_init_worker) as pool:
        fo.write(b"\0" * HDR)                       # header back-filled below

        def feed():
            nonlocal crc
            for item in _chunks(fi, total):
                crc = binascii.crc_hqx(item[1], crc)
                yield item
        for c in _pipeline(pool, _enc_job, feed(), jobs):
            fo.write(c)
            done += len(c)
            _progress(done, total, t0)
        fo.seek(0)
        fo.write(build_preamble(crc))
    print("\nwrote %s (CRC %04X) in %.1fs" % (out_path, crc, time.time() - t0))


def decrypt(bank_path, out_path, jobs):
    total = os.path.getsize(bank_path) - HDR
    t0 = time.time()
    crc = 0
    done = 0
    with open(bank_path, "rb") as fb, open(out_path, "wb") as fo, \
            Pool(jobs, initializer=_init_worker) as pool:
        fb.seek(HDR)
        for p in _pipeline(pool, _dec_job, _chunks(fb, total), jobs):
            crc = binascii.crc_hqx(p, crc)
            fo.write(p)
            done += len(p)
            _progress(done, total, t0)
    ph = read_preamble(bank_path)
    stored = (ph[0x832] << 8) | ph[0x833]
    print("\npayload CRC %04X, prefix stores %04X -> %s  (%.1fs)" %
          (crc, stored, "OK" if crc == stored else "MISMATCH", time.time() - t0))


def dump_prefix(bank_path):
    ph = read_preamble(bank_path)
    print("marker    : %02x %02x" % (ph[0], ph[1]))
    print("blob64    : %s" % ("absent (zeros)" if not any(ph[0x60:0xA0])
          else ph[0x60:0xA0].hex()))
    print("0x82E     : %02x %02x" % (ph[0x82E], ph[0x82F]))
    print("crc16     : %04X (big-endian)" % ((ph[0x832] << 8) | ph[0x833]))
    print("flag 0x844: %02x" % ph[0x844])


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        for d in iter(lambda: f.read(1 << 24), b""):
            crc = binascii.crc_hqx(d, crc)
    print("%04X" % crc)


if __name__ == "__main__":
    args = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "-j" in args:
        i = args.index("-j")
        jobs = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    cmd = args[0]
    if cmd == "decrypt" and len(args) == 3:     decrypt(args[1], args[2], jobs)
    elif cmd == "encrypt" and len(args) == 3:   encrypt(args[1], args[2], jobs)
    elif cmd == "dump-prefix":                  dump_prefix(args[1])
    elif cmd == "crc":                          crc_file(args[1])
    else:
        sys.exit("usage: ng3crypt4.py decrypt|encrypt|dump-prefix|crc ... [-j N]")
