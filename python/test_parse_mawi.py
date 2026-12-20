#!/usr/bin/env python3
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_mawi as pm


def _build_ipv4_pkt(
    src=(192, 0, 2, 1),
    dst=(198, 51, 100, 1),
    proto=6,
    sport=12345,
    dport=443,
    flags_frag=0,
    ip_len=40,
) -> bytes:
    eth = b"\x00" * 12 + b"\x08\x00"
    ip = bytearray(20)
    ip[0] = 0x45
    struct.pack_into("!H", ip, 2, ip_len)
    struct.pack_into("!H", ip, 6, flags_frag)
    ip[9] = proto
    ip[12:16] = bytes(src)
    ip[16:20] = bytes(dst)
    l4 = struct.pack("!HH", sport, dport) + b"\x00" * 16
    return eth + bytes(ip) + l4


class TestParseMawi(unittest.TestCase):
    def test_ipv4_fragment_ports(self) -> None:
        first_frag = _build_ipv4_pkt(flags_frag=0x2000, sport=1111, dport=443)
        info1 = pm.extract_ip_packet_info(first_frag, 1)
        self.assertIsNotNone(info1)
        assert info1 is not None
        self.assertEqual((info1.sport, info1.dport, info1.flags), (1111, 443, 1))

        non_first = _build_ipv4_pkt(flags_frag=5, sport=1111, dport=443)
        info2 = pm.extract_ip_packet_info(non_first, 1)
        self.assertIsNotNone(info2)
        assert info2 is not None
        self.assertEqual((info2.sport, info2.dport, info2.flags), (0, 0, 3))

    def test_ipv6_ext_headers_and_non_first_frag(self) -> None:
        eth6 = b"\x00" * 12 + b"\x86\xdd"
        ip6 = bytearray(40)
        ip6[0] = 0x60
        struct.pack_into("!H", ip6, 4, 28)
        ip6[6] = 0  # Hop-by-Hop
        ip6[8:24] = b"\x20\x01" + b"\x00" * 14
        ip6[24:40] = b"\x20\x01" + b"\x00" * 13 + b"\x01"

        # First-fragment / unfragmented Hop-by-Hop -> TCP
        hbh_tcp = bytes([6, 0, 0, 0, 0, 0, 0, 0])
        tcp_hdr = struct.pack("!HH", 5555, 8443) + b"\x00" * 16
        info_tcp = pm.extract_ip_packet_info(eth6 + bytes(ip6) + hbh_tcp + tcp_hdr, 1)
        self.assertIsNotNone(info_tcp)
        assert info_tcp is not None
        self.assertEqual((info_tcp.proto, info_tcp.sport, info_tcp.dport, info_tcp.flags), (6, 5555, 8443, 0))

        # Non-first fragment: Hop-by-Hop -> Fragment (next=60 DestOpts, offset=1)
        # Payload bytes start with [17, 0, ...] which must NOT be parsed as DestOpts.
        hbh_frag = bytes([44, 0, 0, 0, 0, 0, 0, 0])
        frag = struct.pack("!BBHI", 60, 0, 1 << 3, 0x11223344)
        payload = bytes([17, 0, 0, 0, 0, 0, 0, 0]) + b"\xaa" * 8
        info_frag = pm.extract_ip_packet_info(eth6 + bytes(ip6) + hbh_frag + frag + payload, 1)
        self.assertIsNotNone(info_frag)
        assert info_frag is not None
        self.assertEqual((info_frag.proto, info_frag.sport, info_frag.dport, info_frag.flags), (60, 0, 0, 3))

    def test_end_to_end_sdn_records_and_ns_pcap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pcap_path = os.path.join(tmp, "ns.pcap")
            out_5t = os.path.join(tmp, "5t.bin")
            out_src = os.path.join(tmp, "src.bin")
            out_sdn = os.path.join(tmp, "sdn.bin")
            stats_path = os.path.join(tmp, "stats.json")

            pkt1 = _build_ipv4_pkt(src=(192, 0, 2, 1), dport=443)
            pkt2 = _build_ipv4_pkt(src=(192, 0, 2, 2), dport=80)
            with open(pcap_path, "wb") as f:
                # Nanosecond PCAP magic
                f.write(struct.pack("<IHHiIII", 0xA1B23C4D, 2, 4, 0, 0, 65535, 1))
                f.write(struct.pack("<IIII", 1000, 250_000_000, len(pkt1), 1500))
                f.write(pkt1)
                f.write(struct.pack("<IIII", 1002, 750_000_000, len(pkt2), 500))
                f.write(pkt2)

            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parse_mawi.py")
            subprocess.run(
                [
                    sys.executable,
                    script,
                    "--input",
                    pcap_path,
                    "--output-5tuple",
                    out_5t,
                    "--output-srcip",
                    out_src,
                    "--output-sdn-records",
                    out_sdn,
                    "--stats-json",
                    stats_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )

            with open(out_sdn, "rb") as f:
                raw = f.read()
            self.assertEqual(len(raw), 128)
            rec1 = pm.SDN_RECORD_STRUCT.unpack(raw[:64])
            rec2 = pm.SDN_RECORD_STRUCT.unpack(raw[64:])
            self.assertEqual(rec1[1], 1000 * 1_000_000 + 250_000)
            self.assertEqual(rec1[2], 1500)
            self.assertEqual(rec2[1], 1002 * 1_000_000 + 750_000)
            self.assertEqual(rec2[2], 500)

            with open(stats_path) as jf:
                stats = json.load(jf)
            self.assertAlmostEqual(stats["duration_sec"], 2.5, places=6)
            self.assertEqual(stats["total_bytes"], 2000)
            self.assertEqual(stats["5tuple_bytes"]["total_bytes"], 2000)


if __name__ == "__main__":
    unittest.main()
