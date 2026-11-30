#!/usr/bin/env python3
"""
Streaming downloader and parser for MAWI Traffic Archive (.pcap.gz / .pcap).
Extracts 5-tuple and/or Src-IP 64-bit flow keys into binary uint64 streams
without decompressing multi-GB archives to disk.
"""

import argparse
import gzip
import hashlib
import json
import os
import socket
import struct
import sys
import urllib.request
import zlib
from collections import Counter
from typing import BinaryIO, Dict, Iterator, Optional, Tuple

import numpy as np


def _force_ipv4() -> None:
    orig_getaddrinfo = socket.getaddrinfo

    def ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = ipv4_only


def open_byte_stream(url: Optional[str], input_path: Optional[str], chunk_size: int = 262144) -> Iterator[bytes]:
    """Yield decompressed bytes incrementally from HTTP .pcap.gz or local file."""
    if url:
        _force_ipv4()
        req = urllib.request.Request(url, headers={"User-Agent": "SDN-CountSketch-Research/1.0"})
        resp = urllib.request.urlopen(req, timeout=30)
        is_gz = url.endswith(".gz") or resp.headers.get("Content-Encoding") == "gzip"
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gz else None
        try:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                if decomp is not None:
                    data = decomp.decompress(chunk)
                    if data:
                        yield data
                else:
                    yield chunk
            if decomp is not None:
                tail = decomp.flush()
                if tail:
                    yield tail
        finally:
            resp.close()
    elif input_path:
        if input_path.endswith(".gz"):
            with gzip.open(input_path, "rb") as f:
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        else:
            with open(input_path, "rb") as f:
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
    else:
        raise ValueError("Either --url or --input must be specified")


class ByteBufferReader:
    """Buffered stream reader over a chunk iterator."""

    def __init__(self, chunks: Iterator[bytes]):
        self._chunks = chunks
        self._buf = bytearray()
        self._pos = 0
        self._eof = False

    def read_exact(self, n: int) -> Optional[bytes]:
        while len(self._buf) - self._pos < n:
            if self._eof:
                return None
            try:
                nxt = next(self._chunks)
                if self._pos > 0:
                    del self._buf[: self._pos]
                    self._pos = 0
                self._buf.extend(nxt)
            except StopIteration:
                self._eof = True
                return None
        out = bytes(self._buf[self._pos : self._pos + n])
        self._pos += n
        if self._pos > 1048576:
            del self._buf[: self._pos]
            self._pos = 0
        return out


def parse_pcap_header(magic_bytes: bytes, rest20: bytes) -> Tuple[str, int]:
    magic_le = struct.unpack("<I", magic_bytes)[0]
    magic_be = struct.unpack(">I", magic_bytes)[0]
    if magic_le in (0xA1B2C3D4, 0xA1B23C4D):
        endian = "<"
    elif magic_be in (0xA1B2C3D4, 0xA1B23C4D):
        endian = ">"
    else:
        raise ValueError(f"Unrecognized PCAP magic: {magic_bytes.hex()}")
    _ver_maj, _ver_min, _tz, _sigfigs, _snaplen, network = struct.unpack(endian + "HHIIII", rest20)
    return endian, network


def extract_ip_keys(pkt: bytes, link_type: int) -> Optional[Tuple[bytes, bytes]]:
    """
    Extract (five_tuple_bytes, src_ip_bytes) from raw packet bytes.
    Returns None for non-IP or truncated packets.
    """
    offset = 0
    ethertype = None

    if link_type == 1:  # DLT_EN10MB
        if len(pkt) < 14:
            return None
        ethertype = struct.unpack("!H", pkt[12:14])[0]
        offset = 14
        while ethertype in (0x8100, 0x88A8, 0x9100):
            if len(pkt) < offset + 4:
                return None
            ethertype = struct.unpack("!H", pkt[offset + 2 : offset + 4])[0]
            offset += 4
    elif link_type in (101, 12):  # DLT_RAW
        if len(pkt) < 1:
            return None
        ver = pkt[0] >> 4
        ethertype = 0x0800 if ver == 4 else (0x86DD if ver == 6 else None)
    elif link_type == 113:  # DLT_LINUX_SLL
        if len(pkt) < 16:
            return None
        ethertype = struct.unpack("!H", pkt[14:16])[0]
        offset = 16
    elif link_type == 228:
        ethertype = 0x0800
    elif link_type == 229:
        ethertype = 0x86DD
    else:
        return None

    if ethertype == 0x0800:  # IPv4
        if len(pkt) < offset + 20:
            return None
        ihl = (pkt[offset] & 0x0F) * 4
        if ihl < 20 or len(pkt) < offset + ihl:
            return None
        proto = pkt[offset + 9]
        src_ip = pkt[offset + 12 : offset + 16]
        dst_ip = pkt[offset + 16 : offset + 20]
        sport_dport = b"\x00\x00\x00\x00"
        if proto in (6, 17) and len(pkt) >= offset + ihl + 4:
            sport_dport = pkt[offset + ihl : offset + ihl + 4]
        five_tuple = b"\x04" + src_ip + dst_ip + bytes([proto]) + sport_dport
        return five_tuple, b"\x04" + src_ip

    if ethertype == 0x86DD:  # IPv6
        if len(pkt) < offset + 40:
            return None
        proto = pkt[offset + 6]
        src_ip = pkt[offset + 8 : offset + 24]
        dst_ip = pkt[offset + 24 : offset + 40]
        sport_dport = b"\x00\x00\x00\x00"
        if proto in (6, 17) and len(pkt) >= offset + 44:
            sport_dport = pkt[offset + 40 : offset + 44]
        five_tuple = b"\x06" + src_ip + dst_ip + bytes([proto]) + sport_dport
        return five_tuple, b"\x06" + src_ip

    return None


def hash64(raw: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(raw, digest_size=8).digest())[0]


def fit_zipf_z(counts: Counter, max_rank: int = 5000) -> float:
    freqs = np.array(sorted(counts.values(), reverse=True)[:max_rank], dtype=np.float64)
    if len(freqs) < 10:
        return 0.0
    ranks = np.arange(1, len(freqs) + 1, dtype=np.float64)
    slope, _intercept = np.polyfit(np.log(ranks), np.log(freqs), 1)
    return float(-slope)


def compute_stats(counts: Counter, total: int) -> Dict[str, float]:
    sorted_vals = sorted(counts.values(), reverse=True)
    top10_sum = sum(sorted_vals[:10])
    top64_sum = sum(sorted_vals[:64])
    f2_total = sum(float(v) * float(v) for v in sorted_vals)
    f2_res64 = sum(float(v) * float(v) for v in sorted_vals[64:])
    return {
        "total_packets": total,
        "distinct_flows": len(counts),
        "top1_count": sorted_vals[0] if sorted_vals else 0,
        "top10_share": top10_sum / total if total else 0.0,
        "top64_share": top64_sum / total if total else 0.0,
        "f2_total": f2_total,
        "f2_residual_k64": f2_res64,
        "zipf_z_ols_top5000": fit_zipf_z(counts, 5000),
        "zipf_z_ols_top500": fit_zipf_z(counts, 500),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-parse MAWI .pcap.gz into binary uint64 stream")
    parser.add_argument("--url", type=str, default=None, help="HTTP(S) URL of MAWI .pcap.gz")
    parser.add_argument("--input", type=str, default=None, help="Local .pcap or .pcap.gz path")
    parser.add_argument("--output-5tuple", type=str, default="data/mawi_5tuple.bin")
    parser.add_argument("--output-srcip", type=str, default="data/mawi_srcip.bin")
    parser.add_argument("--stats-json", type=str, default="data/mawi_stats.json")
    parser.add_argument("--max-packets", type=int, default=5_000_000)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_5tuple) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_srcip) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.stats_json) or ".", exist_ok=True)

    reader = ByteBufferReader(open_byte_stream(args.url, args.input))
    magic = reader.read_exact(4)
    rest20 = reader.read_exact(20)
    if magic is None or rest20 is None:
        raise RuntimeError("Failed to read PCAP global header")
    endian, link_type = parse_pcap_header(magic, rest20)
    pkt_hdr_fmt = endian + "IIII"

    cnt_5tuple: Counter = Counter()
    cnt_srcip: Counter = Counter()
    total_raw = 0
    total_ip = 0

    buf_5t = bytearray()
    buf_src = bytearray()
    flush_thresh = 65536 * 8

    f5: BinaryIO = open(args.output_5tuple, "wb")
    fs: BinaryIO = open(args.output_srcip, "wb")
    try:
        while total_ip < args.max_packets:
            hdr = reader.read_exact(16)
            if hdr is None:
                break
            _ts_s, _ts_u, incl_len, _orig_len = struct.unpack(pkt_hdr_fmt, hdr)
            pkt = reader.read_exact(incl_len)
            if pkt is None:
                break
            total_raw += 1
            keys = extract_ip_keys(pkt, link_type)
            if keys is None:
                continue
            k5 = hash64(keys[0])
            ks = hash64(keys[1])
            buf_5t.extend(struct.pack("<Q", k5))
            buf_src.extend(struct.pack("<Q", ks))
            cnt_5tuple[k5] += 1
            cnt_srcip[ks] += 1
            total_ip += 1

            if len(buf_5t) >= flush_thresh:
                f5.write(buf_5t)
                fs.write(buf_src)
                buf_5t.clear()
                buf_src.clear()
            if total_ip % 500_000 == 0:
                print(f"[MAWI] Parsed {total_ip:,} IP packets ({total_raw:,} raw)...", file=sys.stderr)

        if buf_5t:
            f5.write(buf_5t)
            fs.write(buf_src)
    finally:
        f5.close()
        fs.close()

    stats = {
        "source": args.url or args.input,
        "link_type": link_type,
        "total_raw_packets": total_raw,
        "5tuple": compute_stats(cnt_5tuple, total_ip),
        "src_ip": compute_stats(cnt_srcip, total_ip),
    }
    with open(args.stats_json, "w") as jf:
        json.dump(stats, jf, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
