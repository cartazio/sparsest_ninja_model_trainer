#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef LLAMA_COMMIT
#define LLAMA_COMMIT "unknown"
#endif

struct ScheduleGraph {
    size_t query_first;
    size_t query_count;
    size_t kv_end;
    ggml_tensor * mask;
    ggml_tensor * output;
    ggml_cgraph * graph;
};

static size_t checked_add(size_t left, size_t right, const char * what) {
    if (right > std::numeric_limits<size_t>::max() - left) {
        std::fprintf(stderr, "%s overflow\n", what);
        std::exit(2);
    }
    return left + right;
}

static size_t checked_mul(size_t left, size_t right, const char * what) {
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
        std::fprintf(stderr, "%s overflow\n", what);
        std::exit(2);
    }
    return left * right;
}

static size_t parse_size(const char * text, const char * name) {
    char * end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || value > std::numeric_limits<size_t>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", name, text);
        std::exit(2);
    }
    return static_cast<size_t>(value);
}

static std::vector<size_t> parse_chunks(const std::string & encoded) {
    if (encoded.empty()) {
        std::fprintf(stderr, "schedule chunk list is empty\n");
        std::exit(2);
    }
    std::vector<size_t> chunks;
    size_t first = 0;
    while (first < encoded.size()) {
        const size_t separator = encoded.find(',', first);
        const size_t end = separator == std::string::npos ? encoded.size() : separator;
        if (end == first) {
            std::fprintf(stderr, "schedule contains an empty chunk\n");
            std::exit(2);
        }
        const std::string field = encoded.substr(first, end - first);
        const size_t chunk = parse_size(field.c_str(), "schedule chunk");
        if (chunk == 0) {
            std::fprintf(stderr, "schedule chunks must be positive\n");
            std::exit(2);
        }
        chunks.push_back(chunk);
        if (separator == std::string::npos) {
            break;
        }
        first = separator + 1;
        if (first == encoded.size()) {
            std::fprintf(stderr, "schedule has a trailing separator\n");
            std::exit(2);
        }
    }
    return chunks;
}

static std::vector<uint8_t> read_bytes(const std::string & path, size_t expected) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    const std::streamoff raw_size = input.tellg();
    if (raw_size < 0 || static_cast<uint64_t>(raw_size) != expected) {
        std::fprintf(
            stderr,
            "%s has %lld bytes; expected %zu\n",
            path.c_str(),
            static_cast<long long>(raw_size),
            expected);
        std::exit(2);
    }
    input.seekg(0);
    std::vector<uint8_t> bytes(expected);
    input.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(expected));
    if (!input) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
    }
    return bytes;
}

static void write_bytes(const std::string & path, const void * data, size_t size) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::fprintf(stderr, "cannot create %s\n", path.c_str());
        std::exit(2);
    }
    output.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
    if (!output) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(2);
    }
}

static const char * environment_or(const char * name, const char * fallback) {
    const char * value = std::getenv(name);
    return value == nullptr ? fallback : value;
}

static std::string json_escape(const char * text) {
    std::string escaped;
    for (const unsigned char byte : std::string(text)) {
        switch (byte) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b"; break;
            case '\f': escaped += "\\f"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (byte < 0x20) {
                    char encoded[7];
                    std::snprintf(encoded, sizeof(encoded), "\\u%04x", byte);
                    escaped += encoded;
                } else {
                    escaped.push_back(static_cast<char>(byte));
                }
        }
    }
    return escaped;
}

int main(int argc, char ** argv) {
    if (argc != 9) {
        std::fprintf(
            stderr,
            "usage: %s FIXTURE_DIR TOKENS HEADS LANES THREADS WARMUP ITERATIONS CHUNKS_CSV\n",
            argv[0]);
        return 2;
    }

    const std::string fixture_dir = argv[1];
    const size_t tokens = parse_size(argv[2], "tokens");
    const size_t heads = parse_size(argv[3], "heads");
    const size_t lanes = parse_size(argv[4], "lanes");
    const size_t threads = parse_size(argv[5], "threads");
    const size_t warmup = parse_size(argv[6], "warmup");
    const size_t iterations = parse_size(argv[7], "iterations");
    const std::vector<size_t> chunks = parse_chunks(argv[8]);
    if (heads != 1 || tokens == 0 || lanes == 0 || threads == 0 || iterations == 0) {
        std::fprintf(stderr, "unsupported or inconsistent dimensions\n");
        return 2;
    }

    size_t covered_tokens = 0;
    for (const size_t chunk : chunks) {
        covered_tokens = checked_add(covered_tokens, chunk, "schedule token sum");
    }
    if (covered_tokens != tokens) {
        std::fprintf(
            stderr,
            "schedule covers %zu tokens; expected %zu\n",
            covered_tokens,
            tokens);
        return 2;
    }

    const size_t token_lanes = checked_mul(tokens, lanes, "token-lane count");
    const size_t qkv_elements = checked_mul(token_lanes, heads, "Q/K/V element count");
    const size_t qkv_bytes = checked_mul(qkv_elements, sizeof(float), "Q/K/V byte count");
    const size_t mask_elements = checked_mul(tokens, tokens, "fixture mask element count");
    const auto q_all = read_bytes(fixture_dir + "/q.f32le", qkv_bytes);
    const auto k_all = read_bytes(fixture_dir + "/k.f32le", qkv_bytes);
    const auto v_all = read_bytes(fixture_dir + "/v.f32le", qkv_bytes);
    const auto mask_all = read_bytes(fixture_dir + "/mask.u8", mask_elements);

    ggml_backend_load_all();
    ggml_backend_dev_t cpu_device = nullptr;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(index);
        if (ggml_backend_dev_type(candidate) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu_device = candidate;
            break;
        }
    }
    if (cpu_device == nullptr) {
        std::fprintf(stderr, "no ggml CPU backend\n");
        return 3;
    }
    ggml_backend_t backend = ggml_backend_dev_init(cpu_device, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "failed to initialize ggml CPU backend\n");
        return 3;
    }
    ggml_backend_reg_t registry = ggml_backend_dev_backend_reg(cpu_device);
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
    if (set_threads == nullptr) {
        std::fprintf(stderr, "CPU backend does not expose thread control\n");
        ggml_backend_free(backend);
        return 3;
    }
    set_threads(backend, static_cast<int>(threads));

    constexpr size_t graph_nodes = 16;
    const size_t tensor_count = checked_add(
        3,
        checked_mul(chunks.size(), 5, "schedule tensor metadata count"),
        "total tensor metadata count");
    size_t metadata_bytes = checked_mul(
        tensor_count,
        ggml_tensor_overhead(),
        "tensor metadata bytes");
    metadata_bytes = checked_add(
        metadata_bytes,
        checked_mul(
            chunks.size(),
            ggml_graph_overhead_custom(graph_nodes, false),
            "graph metadata bytes"),
        "context metadata bytes");
    metadata_bytes = checked_add(metadata_bytes, 64 * 1024, "context metadata reserve");
    ggml_init_params parameters = {
        metadata_bytes,
        nullptr,
        true,
    };
    ggml_context * context = ggml_init(parameters);
    if (context == nullptr) {
        std::fprintf(stderr, "ggml_init failed\n");
        ggml_backend_free(backend);
        return 3;
    }

    ggml_tensor * q_base = ggml_new_tensor_4d(context, GGML_TYPE_F32, lanes, tokens, heads, 1);
    ggml_tensor * k_base = ggml_new_tensor_4d(context, GGML_TYPE_F32, lanes, tokens, heads, 1);
    ggml_tensor * v_base = ggml_new_tensor_4d(context, GGML_TYPE_F32, lanes, tokens, heads, 1);
    std::vector<ScheduleGraph> schedule_graphs;
    schedule_graphs.reserve(chunks.size());
    size_t query_first = 0;
    for (const size_t query_count : chunks) {
        const size_t kv_end = checked_add(query_first, query_count, "schedule prefix end");
        const size_t q_offset = checked_mul(
            checked_mul(query_first, lanes, "Q view element offset"),
            sizeof(float),
            "Q view byte offset");
        ggml_tensor * q = ggml_view_4d(
            context,
            q_base,
            lanes,
            query_count,
            heads,
            1,
            q_base->nb[1],
            q_base->nb[2],
            q_base->nb[3],
            q_offset);
        ggml_tensor * k = ggml_view_4d(
            context,
            k_base,
            lanes,
            kv_end,
            heads,
            1,
            k_base->nb[1],
            k_base->nb[2],
            k_base->nb[3],
            0);
        ggml_tensor * v = ggml_view_4d(
            context,
            v_base,
            lanes,
            kv_end,
            heads,
            1,
            v_base->nb[1],
            v_base->nb[2],
            v_base->nb[3],
            0);
        ggml_tensor * mask = ggml_new_tensor_4d(
            context,
            GGML_TYPE_F16,
            kv_end,
            query_count,
            1,
            1);
        ggml_tensor * output = ggml_flash_attn_ext(
            context,
            q,
            k,
            v,
            mask,
            1.0f / std::sqrt(static_cast<float>(lanes)),
            0.0f,
            0.0f);
        ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
        ggml_cgraph * graph = ggml_new_graph_custom(context, graph_nodes, false);
        ggml_build_forward_expand(graph, output);
        schedule_graphs.push_back(
            {query_first, query_count, kv_end, mask, output, graph});
        query_first = kv_end;
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (buffer == nullptr) {
        std::fprintf(stderr, "ggml tensor allocation failed\n");
        ggml_free(context);
        ggml_backend_free(backend);
        return 3;
    }
    const size_t backend_buffer_bytes = ggml_backend_buffer_get_size(buffer);
    ggml_backend_tensor_set(q_base, q_all.data(), 0, q_all.size());
    ggml_backend_tensor_set(k_base, k_all.data(), 0, k_all.size());
    ggml_backend_tensor_set(v_base, v_all.data(), 0, v_all.size());
    for (const ScheduleGraph & entry : schedule_graphs) {
        const size_t entry_mask_elements =
            checked_mul(entry.query_count, entry.kv_end, "schedule mask element count");
        std::vector<ggml_fp16_t> mask_data(entry_mask_elements);
        for (size_t query = 0; query < entry.query_count; ++query) {
            const size_t target = entry.query_first + query;
            for (size_t source = 0; source < entry.kv_end; ++source) {
                const bool live = mask_all[target * tokens + source] != 0;
                mask_data[query * entry.kv_end + source] =
                    ggml_fp32_to_fp16(live ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(
            entry.mask,
            mask_data.data(),
            0,
            checked_mul(mask_data.size(), sizeof(ggml_fp16_t), "schedule mask bytes"));
    }

    const auto run_schedule = [&]() -> bool {
        for (const ScheduleGraph & entry : schedule_graphs) {
            if (ggml_backend_graph_compute(backend, entry.graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        return true;
    };

    // This full untimed replay both validates dispatch and grows ggml CPU's
    // reusable work buffer to the largest graph before any measured interval.
    if (!run_schedule()) {
        std::fprintf(stderr, "ggml allocation-preflight compute failed\n");
        return 4;
    }
    ggml_backend_synchronize(backend);

    const bool correctness_only = std::getenv("SPARSE_CORRECTNESS_ONLY") != nullptr;
    const size_t executed_warmup = correctness_only ? 0 : warmup;
    const size_t executed_iterations = correctness_only ? 0 : iterations;
    for (size_t index = 0; index < executed_warmup; ++index) {
        if (!run_schedule()) {
            std::fprintf(stderr, "ggml warmup schedule failed\n");
            return 4;
        }
    }
    ggml_backend_synchronize(backend);

    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
    if (!correctness_only) {
        start = std::chrono::steady_clock::now();
        for (size_t index = 0; index < executed_iterations; ++index) {
            if (!run_schedule()) {
                std::fprintf(stderr, "ggml measured schedule failed\n");
                return 4;
            }
        }
        ggml_backend_synchronize(backend);
        end = std::chrono::steady_clock::now();
    }

    // Output extraction and its anti-DCE checksum are explicitly outside the
    // measured interval.
    std::vector<float> output_data(token_lanes);
    for (const ScheduleGraph & entry : schedule_graphs) {
        const size_t output_elements =
            checked_mul(entry.query_count, lanes, "schedule output element count");
        ggml_backend_tensor_get(
            entry.output,
            output_data.data() + entry.query_first * lanes,
            0,
            checked_mul(output_elements, sizeof(float), "schedule output bytes"));
    }
    double checksum = 0.0;
    for (const float value : output_data) {
        checksum += value;
    }
    const char * output_path = std::getenv("SPARSE_OUTPUT_F32LE");
    if (output_path != nullptr) {
        write_bytes(
            output_path,
            output_data.data(),
            checked_mul(output_data.size(), sizeof(float), "full output bytes"));
    }

    const uint64_t token_count = static_cast<uint64_t>(tokens);
    uint64_t edge_left = token_count;
    uint64_t edge_right = token_count + 1;
    if ((edge_left & 1U) == 0) {
        edge_left /= 2;
    } else {
        edge_right /= 2;
    }
    if (edge_left != 0 && edge_right > std::numeric_limits<uint64_t>::max() / edge_left) {
        std::fprintf(stderr, "logical edge count overflow\n");
        return 2;
    }
    const uint64_t logical_edges = edge_left * edge_right;

    char ns_per_schedule[64];
    char ns_per_edge[64];
    if (correctness_only) {
        std::snprintf(ns_per_schedule, sizeof(ns_per_schedule), "null");
        std::snprintf(ns_per_edge, sizeof(ns_per_edge), "null");
    } else {
        const double total_ns =
            std::chrono::duration<double, std::nano>(end - start).count();
        const double schedule_ns = total_ns / static_cast<double>(executed_iterations);
        std::snprintf(ns_per_schedule, sizeof(ns_per_schedule), "%.9f", schedule_ns);
        std::snprintf(
            ns_per_edge,
            sizeof(ns_per_edge),
            "%.17g",
            schedule_ns / static_cast<double>(logical_edges));
    }

    const std::string affinity =
        json_escape(environment_or("SPARSE_CPU_AFFINITY", "unbound"));
    const std::string support_kind =
        json_escape(environment_or("SPARSE_SUPPORT_KIND", "unspecified"));
    const std::string schedule =
        json_escape(environment_or("SPARSE_SCHEDULE", "unspecified"));
    const std::string schedule_hash =
        json_escape(environment_or("SPARSE_SCHEDULE_SHA3_256", "unspecified"));
    const std::string comparison_key =
        json_escape(environment_or("SPARSE_COMPARISON_KEY_SHA3_256", "unspecified"));
    const std::string fixture_content =
        json_escape(environment_or("SPARSE_FIXTURE_CONTENT_SHA3_256", "unspecified"));
    const std::string escaped_output = json_escape(output_path == nullptr ? "" : output_path);
    std::printf(
        "{\"schema\":\"nightroad/llama-ggml-attention-result/v2\","
        "\"author\":\"Carter Schonwald\","
        "\"kind\":\"ggml_schedule_candidate\",\"backend\":\"ggml_cpu_flash_attn_ext\","
        "\"llama_commit\":\"%s\",\"admissible\":false,\"candidate_for_admission\":true,"
        "\"support_kind\":\"%s\",\"schedule\":\"%s\","
        "\"schedule_sha3_256\":\"%s\","
        "\"workload_comparison_key_sha3_256\":\"%s\","
        "\"fixture_content_sha3_256\":\"%s\","
        "\"mode\":\"%s\",\"phase\":\"compute_only\","
        "\"timing_unit\":\"ns_per_full_schedule_replay\","
        "\"timed_region\":\"full_schedule_kernel_dispatch_loop_only\","
        "\"schedule_process_count\":1,\"exact_schedule_replay\":true,"
        "\"setup_complete_before_timer\":true,\"allocation_preflight_schedules\":1,"
        "\"output_read_inside_timed_region\":false,"
        "\"correctness_check_inside_timed_region\":false,"
        "\"affinity\":\"%s\",\"pmu_counters\":null,"
        "\"pmu_reason\":\"perf_not_installed\","
        "\"tokens\":%zu,\"heads_external\":%zu,\"lanes\":%zu,"
        "\"threads\":%zu,\"warmup\":%zu,\"iterations\":%zu,"
        "\"chunk_count\":%zu,\"logical_edges\":%llu,"
        "\"backend_buffer_bytes\":%zu,"
        "\"q_dtype\":\"f32le\",\"k_dtype\":\"f32le\",\"v_dtype\":\"f32le\","
        "\"output_dtype\":\"f32le\",\"accumulator\":\"f32\","
        "\"ns_per_iteration\":%s,\"ns_per_full_schedule_replay\":%s,"
        "\"ns_per_logical_edge\":%s,\"checksum\":%.17g,"
        "\"output_f32le\":\"%s\"}\n",
        LLAMA_COMMIT,
        support_kind.c_str(),
        schedule.c_str(),
        schedule_hash.c_str(),
        comparison_key.c_str(),
        fixture_content.c_str(),
        correctness_only ? "correctness_only" : "measured",
        affinity.c_str(),
        tokens,
        heads,
        lanes,
        threads,
        executed_warmup,
        executed_iterations,
        chunks.size(),
        static_cast<unsigned long long>(logical_edges),
        backend_buffer_bytes,
        ns_per_schedule,
        ns_per_schedule,
        ns_per_edge,
        checksum,
        escaped_output.c_str());

    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return 0;
}
