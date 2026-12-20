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
import math
import os
import socket
import struct
import sys
import urllib.request
import zlib
from collections import Counter
from typing import BinaryIO, Dict, Iterator, NamedTuple, Optional, Tuple

SDN_RECORD_STRUCT = struct.Struct("<QQIBBHHHI16s16s")
assert SDN_RECORD_STRUCT.size == 64

# IPv6 extension header protocol numbers (RFC 8200 / RFC 4302 / RFC 6275 / RFC 7401 / RFC 5533)
_IPV6_TLV_EXT_HDRS = frozenset({0, 43, 60, 135, 139, 140})
_IPV6_FRAG_HDR = 44
_IPV6_AH_HDR = 51
_IPV6_ESP_HDR = 50


class ParsedPacket(NamedTuple):
    five_tuple: bytes
    src_ip_key: bytes
    ip_version: int
    proto: int
    sport: int
    dport: int
    src_ip16: bytes
    dst_ip16: bytes
    flags: int  # bit 0: fragmented, bit 1: non-first fragment
    ip_len: int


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


def parse_pcap_header(magic_bytes: bytes, rest20: bytes) -> Tuple[str, int, bool]:
    magic_le = struct.unpack("<I", magic_bytes)[0]
    magic_be = struct.unpack(">I", magic_bytes)[0]
    if magic_le in (0xA1B2C3D4, 0xA1B23C4D):
        endian = "<"
        is_ns = magic_le == 0xA1B23C4D
    elif magic_be in (0xA1B2C3D4, 0xA1B23C4D):
        endian = ">"
        is_ns = magic_be == 0xA1B23C4D
    else:
        raise ValueError(f"Unrecognized PCAP magic: {magic_bytes.hex()}")
    _ver_maj, _ver_min, _tz, _sigfigs, _snaplen, network = struct.unpack(endian + "HHIIII", rest20)
    return endian, network, is_ns


def _parse_ipv6_transport(pkt: bytes, offset: int) -> Tuple[int, int, int, int]:
    """Walk IPv6 extension headers starting at offset+40.

    Returns (upper_proto, l4_offset, flags, is_first_frag).
    """
    next_hdr = pkt[offset + 6]
    cur = offset + 40
    is_frag = False
    is_first_frag = True
    for _ in range(16):
        if next_hdr in _IPV6_TLV_EXT_HDRS:
            if len(pkt) < cur + 8:
                break
            hdr_next = pkt[cur]
            hdr_len = (pkt[cur + 1] + 1) * 8
            if len(pkt) < cur + hdr_len:
                break
            next_hdr = hdr_next
            cur += hdr_len
        elif next_hdr == _IPV6_FRAG_HDR:
            if len(pkt) < cur + 8:
                break
            is_frag = True
            hdr_next = pkt[cur]
            frag_field = struct.unpack("!H", pkt[cur + 2 : cur + 4])[0]
            frag_offset = (frag_field >> 3) & 0x1FFF
            next_hdr = hdr_next
            cur += 8
            if frag_offset != 0:
                is_first_frag = False
                # Non-first IPv6 fragments carry raw payload bytes after the Fragment Header
                break
        elif next_hdr == _IPV6_AH_HDR:
            if len(pkt) < cur + 8:
                break
            hdr_next = pkt[cur]
            hdr_len = (pkt[cur + 1] + 2) * 4
            if len(pkt) < cur + hdr_len:
                break
            next_hdr = hdr_next
            cur += hdr_len
        else:
            break
    flags = (1 if is_frag else 0) | (2 if not is_first_frag else 0)
    return next_hdr, cur, flags, int(is_first_frag)


def extract_ip_packet_info(pkt: bytes, link_type: int) -> Optional[ParsedPacket]:
    """Extract canonical 5-tuple, L3/L4 fields, and fragmentation metadata."""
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
        ip_len = struct.unpack("!H", pkt[offset + 2 : offset + 4])[0]
        flags_frag = struct.unpack("!H", pkt[offset + 6 : offset + 8])[0]
        mf_flag = (flags_frag & 0x2000) != 0
        frag_offset = flags_frag & 0x1FFF
        is_first_frag = frag_offset == 0
        pkt_flags = (1 if (mf_flag or frag_offset != 0) else 0) | (2 if not is_first_frag else 0)
        proto = pkt[offset + 9]
        src_ip = pkt[offset + 12 : offset + 16]
        dst_ip = pkt[offset + 16 : offset + 20]
        sport_dport = b"\x00\x00\x00\x00"
        sport = 0
        dport = 0
        if is_first_frag and proto in (6, 17) and len(pkt) >= offset + ihl + 4:
            sport_dport = pkt[offset + ihl : offset + ihl + 4]
            sport, dport = struct.unpack("!HH", sport_dport)
        five_tuple = b"\x04" + src_ip + dst_ip + bytes([proto]) + sport_dport
        return ParsedPacket(
            five_tuple=five_tuple,
            src_ip_key=b"\x04" + src_ip,
            ip_version=4,
            proto=proto,
            sport=sport,
            dport=dport,
            src_ip16=src_ip + b"\x00" * 12,
            dst_ip16=dst_ip + b"\x00" * 12,
            flags=pkt_flags,
            ip_len=ip_len,
        )

    if ethertype == 0x86DD:  # IPv6
        if len(pkt) < offset + 40:
            return None
        payload_len = struct.unpack("!H", pkt[offset + 4 : offset + 6])[0]
        ip_len = 40 + payload_len
        src_ip = pkt[offset + 8 : offset + 24]
        dst_ip = pkt[offset + 24 : offset + 40]
        proto, l4_off, pkt_flags, is_first_frag = _parse_ipv6_transport(pkt, offset)
        sport_dport = b"\x00\x00\x00\x00"
        sport = 0
        dport = 0
        if is_first_frag and proto in (6, 17) and proto != _IPV6_ESP_HDR and len(pkt) >= l4_off + 4:
            sport_dport = pkt[l4_off : l4_off + 4]
            sport, dport = struct.unpack("!HH", sport_dport)
        five_tuple = b"\x06" + src_ip + dst_ip + bytes([proto]) + sport_dport
        return ParsedPacket(
            five_tuple=five_tuple,
            src_ip_key=b"\x06" + src_ip,
            ip_version=6,
            proto=proto,
            sport=sport,
            dport=dport,
            src_ip16=src_ip,
            dst_ip16=dst_ip,
            flags=pkt_flags,
            ip_len=ip_len,
        )

    return None


def extract_ip_keys(pkt: bytes, link_type: int) -> Optional[Tuple[bytes, bytes]]:
    """
    Extract (five_tuple_bytes, src_ip_bytes) from raw packet bytes.
    Returns None for non-IP or truncated packets.
    """
    info = extract_ip_packet_info(pkt, link_type)
    if info is None:
        return None
    return info.five_tuple, info.src_ip_key


def hash64(raw: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(raw, digest_size=8).digest())[0]


def fit_zipf_z(counts: Counter, max_rank: int = 5000) -> float:
    freqs = sorted(counts.values(), reverse=True)[:max_rank]
    n = len(freqs)
    if n < 10:
        return 0.0
    xs = [math.log(i) for i in range(1, n + 1)]
    ys = [math.log(max(1, v)) for v in freqs]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return float(-(num / den))


def compute_stats(counts: Counter, total: int, total_key: str = "total_packets") -> Dict[str, float]:
    sorted_vals = sorted(counts.values(), reverse=True)
    top10_sum = sum(sorted_vals[:10])
    top64_sum = sum(sorted_vals[:64])
    f2_total = sum(float(v) * float(v) for v in sorted_vals)
    f2_res64 = sum(float(v) * float(v) for v in sorted_vals[64:])
    return {
        total_key: total,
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
    parser.add_argument(
        "--output-sdn-records",
        type=str,
        default=None,
        help="Optional 64-byte SDNPacketRecord binary stream preserving 5-tuple, byte_len, and ts_us",
    )
    parser.add_argument("--stats-json", type=str, default="data/mawi_stats.json")
    parser.add_argument("--max-packets", type=int, default=5_000_000)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_5tuple) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_srcip) or ".", exist_ok=True)
    if args.output_sdn_records:
        os.makedirs(os.path.dirname(args.output_sdn_records) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.stats_json) or ".", exist_ok=True)

    reader = ByteBufferReader(open_byte_stream(args.url, args.input))
    magic = reader.read_exact(4)
    rest20 = reader.read_exact(20)
    if magic is None or rest20 is None:
        raise RuntimeError("Failed to read PCAP global header")
    endian, link_type, ts_is_ns = parse_pcap_header(magic, rest20)
    pkt_hdr_fmt = endian + "IIII"

    cnt_5tuple: Counter = Counter()
    cnt_srcip: Counter = Counter()
    cnt_5tuple_bytes: Counter = Counter()
    total_raw = 0
    total_ip = 0
    total_bytes = 0
    ipv4_non_first_frags = 0
    ipv6_non_first_frags = 0
    first_ts_us: Optional[int] = None
    last_ts_us: Optional[int] = None

    buf_5t = bytearray()
    buf_src = bytearray()
    buf_sdn = bytearray()
    flush_thresh = 65536 * 8

    f5: BinaryIO = open(args.output_5tuple, "wb")
    fs: BinaryIO = open(args.output_srcip, "wb")
    fsdn: Optional[BinaryIO] = open(args.output_sdn_records, "wb") if args.output_sdn_records else None
    try:
        while total_ip < args.max_packets:
            hdr = reader.read_exact(16)
            if hdr is None:
                break
            ts_s, ts_u, incl_len, orig_len = struct.unpack(pkt_hdr_fmt, hdr)
            pkt = reader.read_exact(incl_len)
            if pkt is None:
                break
            total_raw += 1
            info = extract_ip_packet_info(pkt, link_type)
            if info is None:
                continue

            ts_us = ts_s * 1_000_000 + (ts_u // 1000 if ts_is_ns else ts_u)
            if first_ts_us is None:
                first_ts_us = ts_us
            last_ts_us = ts_us

            byte_len = orig_len if orig_len > 0 else info.ip_len
            if info.flags & 2:
                if info.ip_version == 4:
                    ipv4_non_first_frags += 1
                else:
                    ipv6_non_first_frags += 1

            k5 = hash64(info.five_tuple)
            ks = hash64(info.src_ip_key)
            buf_5t.extend(struct.pack("<Q", k5))
            buf_src.extend(struct.pack("<Q", ks))
            if fsdn is not None:
                buf_sdn.extend(
                    SDN_RECORD_STRUCT.pack(
                        k5,
                        ts_us,
                        byte_len,
                        info.ip_version,
                        info.proto,
                        info.sport,
                        info.dport,
                        info.flags,
                        0,
                        info.src_ip16,
                        info.dst_ip16,
                    )
                )
            cnt_5tuple[k5] += 1
            cnt_srcip[ks] += 1
            cnt_5tuple_bytes[k5] += byte_len
            total_bytes += byte_len
            total_ip += 1

            if len(buf_5t) >= flush_thresh:
                f5.write(buf_5t)
                fs.write(buf_src)
                buf_5t.clear()
                buf_src.clear()
                if fsdn is not None and buf_sdn:
                    fsdn.write(buf_sdn)
                    buf_sdn.clear()
            if total_ip % 500_000 == 0:
                print(f"[MAWI] Parsed {total_ip:,} IP packets ({total_raw:,} raw)...", file=sys.stderr)

        if buf_5t:
            f5.write(buf_5t)
            fs.write(buf_src)
        if fsdn is not None and buf_sdn:
            fsdn.write(buf_sdn)
    finally:
        f5.close()
        fs.close()
        if fsdn is not None:
            fsdn.close()

    duration_sec = (
        (last_ts_us - first_ts_us) / 1e6
        if (first_ts_us is not None and last_ts_us is not None and last_ts_us >= first_ts_us)
        else 0.0
    )
    stats = {
        "source": args.url or args.input,
        "link_type": link_type,
        "total_raw_packets": total_raw,
        "total_bytes": total_bytes,
        "duration_sec": duration_sec,
        "ipv4_non_first_frags": ipv4_non_first_frags,
        "ipv6_non_first_frags": ipv6_non_first_frags,
        "5tuple": compute_stats(cnt_5tuple, total_ip, "total_packets"),
        "5tuple_bytes": compute_stats(cnt_5tuple_bytes, total_bytes, "total_bytes"),
        "src_ip": compute_stats(cnt_srcip, total_ip, "total_packets"),
    }
    with open(args.stats_json, "w") as jf:
        json.dump(stats, jf, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
