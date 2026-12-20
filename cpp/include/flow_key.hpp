#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sketch {

/**
 * @brief Canonical L3/L4 5-tuple for SDN/NFV controller rule installation.
 */
struct FlowTuple {
    uint8_t ip_version = 4;
    uint8_t proto = 0;
    uint16_t sport = 0;
    uint16_t dport = 0;
    std::array<uint8_t, 16> src_ip{};
    std::array<uint8_t, 16> dst_ip{};

    static std::string format_ip(uint8_t ver, const std::array<uint8_t, 16>& ip) {
        char buf[64]{};
        if (ver == 4) {
            std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", ip[0], ip[1], ip[2], ip[3]);
            return std::string(buf);
        }
        std::snprintf(
            buf, sizeof(buf),
            "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
            ip[0], ip[1], ip[2], ip[3], ip[4], ip[5], ip[6], ip[7],
            ip[8], ip[9], ip[10], ip[11], ip[12], ip[13], ip[14], ip[15]);
        return std::string(buf);
    }

    std::string src_ip_str() const { return format_ip(ip_version, src_ip); }
    std::string dst_ip_str() const { return format_ip(ip_version, dst_ip); }

    std::string openflow_match() const {
        std::string match =
            (ip_version == 6 ? "ipv6" : "ip") +
            std::string(",nw_proto=") + std::to_string(proto) +
            (ip_version == 6 ? ",ipv6_src=" : ",nw_src=") + src_ip_str() +
            (ip_version == 6 ? ",ipv6_dst=" : ",nw_dst=") + dst_ip_str();
        if (proto == 6 || proto == 17 || proto == 132) {
            match += ",tp_src=" + std::to_string(sport) +
                     ",tp_dst=" + std::to_string(dport);
        }
        return match;
    }
};

/**
 * @brief 64-byte binary packet record exported by python/parse_mawi.py --output-sdn-records.
 */
struct SDNPacketRecord {
    uint64_t key;
    uint64_t ts_us;
    uint32_t byte_len;
    uint8_t ip_version;
    uint8_t proto;
    uint16_t sport;
    uint16_t dport;
    uint16_t flags;
    uint32_t reserved;
    std::array<uint8_t, 16> src_ip;
    std::array<uint8_t, 16> dst_ip;

    FlowTuple to_flow_tuple() const {
        FlowTuple ft;
        ft.ip_version = ip_version;
        ft.proto = proto;
        ft.sport = sport;
        ft.dport = dport;
        ft.src_ip = src_ip;
        ft.dst_ip = dst_ip;
        return ft;
    }
};
static_assert(sizeof(SDNPacketRecord) == 64, "SDNPacketRecord must be 64 bytes");

inline std::vector<SDNPacketRecord> load_sdn_record_stream(const std::string& path, size_t max_n = 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open SDN record stream: " + path);
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        throw std::runtime_error("Failed to determine size of SDN record stream: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    size_t total = static_cast<size_t>(sz) / sizeof(SDNPacketRecord);
    if (max_n > 0 && max_n < total) {
        total = max_n;
    }
    std::vector<SDNPacketRecord> records(total);
    if (total > 0) {
        ifs.read(reinterpret_cast<char*>(records.data()),
                 static_cast<std::streamsize>(total * sizeof(SDNPacketRecord)));
    }
    return records;
}

/**
 * @brief Control-plane reverse mapping from 64-bit flow key to canonical 5-tuple.
 */
class ControllerFlowTable {
public:
    void observe(uint64_t key, const FlowTuple& ft) {
        table_.try_emplace(key, ft);
    }

    void observe_record(const SDNPacketRecord& rec) {
        table_.try_emplace(rec.key, rec.to_flow_tuple());
    }

    const FlowTuple* lookup(uint64_t key) const {
        auto it = table_.find(key);
        return (it != table_.end()) ? &it->second : nullptr;
    }

    size_t size() const { return table_.size(); }

private:
    std::unordered_map<uint64_t, FlowTuple> table_;
};

} // namespace sketch
