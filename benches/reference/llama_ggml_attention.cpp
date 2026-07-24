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

static std::vector<uint8_t> read_bytes(const std::string & path, size_t expected) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    const size_t size = static_cast<size_t>(input.tellg());
    if (size != expected) {
        std::fprintf(stderr, "%s has %zu bytes; expected %zu\n", path.c_str(), size, expected);
        std::exit(2);
    }
    input.seekg(0);
    std::vector<uint8_t> bytes(size);
    input.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(size));
    return bytes;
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

int main(int argc, char ** argv) {
    if (argc != 11) {
        std::fprintf(
            stderr,
            "usage: %s FIXTURE_DIR TOKENS HEADS LANES QUERY_FIRST QUERY_COUNT KV_END THREADS WARMUP ITERATIONS\n",
            argv[0]);
        return 2;
    }
    const std::string fixture_dir = argv[1];
    const size_t tokens = parse_size(argv[2], "tokens");
    const size_t heads = parse_size(argv[3], "heads");
    const size_t lanes = parse_size(argv[4], "lanes");
    const size_t query_first = parse_size(argv[5], "query_first");
    const size_t query_count = parse_size(argv[6], "query_count");
    const size_t kv_end = parse_size(argv[7], "kv_end");
    const size_t threads = parse_size(argv[8], "threads");
    const size_t warmup = parse_size(argv[9], "warmup");
    const size_t iterations = parse_size(argv[10], "iterations");
    if (heads != 1 || tokens == 0 || lanes == 0 || query_count == 0 ||
        query_first + query_count > tokens || kv_end > tokens || threads == 0 ||
        iterations == 0) {
        std::fprintf(stderr, "unsupported or inconsistent dimensions\n");
        return 2;
    }

    const size_t qkv_elements = tokens * heads * lanes;
    const auto q_all = read_bytes(fixture_dir + "/q.f32le", qkv_elements * sizeof(float));
    const auto k_all = read_bytes(fixture_dir + "/k.f32le", qkv_elements * sizeof(float));
    const auto v_all = read_bytes(fixture_dir + "/v.f32le", qkv_elements * sizeof(float));
    const auto mask_all = read_bytes(fixture_dir + "/mask.u8", tokens * tokens);

    const float * q_source = reinterpret_cast<const float *>(q_all.data());
    const float * k_source = reinterpret_cast<const float *>(k_all.data());
    const float * v_source = reinterpret_cast<const float *>(v_all.data());
    std::vector<float> q_data(
        q_source + query_first * lanes,
        q_source + (query_first + query_count) * lanes);
    std::vector<float> k_data(k_source, k_source + kv_end * lanes);
    std::vector<float> v_data(v_source, v_source + kv_end * lanes);
    std::vector<ggml_fp16_t> mask_data(query_count * kv_end);
    for (size_t query = 0; query < query_count; ++query) {
        const size_t target = query_first + query;
        for (size_t source = 0; source < kv_end; ++source) {
            const bool live = mask_all[target * tokens + source] != 0;
            mask_data[query * kv_end + source] =
                ggml_fp32_to_fp16(live ? 0.0f : -INFINITY);
        }
    }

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

    const size_t graph_nodes = 16;
    ggml_init_params parameters = {
        ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(graph_nodes, false),
        nullptr,
        true,
    };
    ggml_context * context = ggml_init(parameters);
    if (context == nullptr) {
        std::fprintf(stderr, "ggml_init failed\n");
        ggml_backend_free(backend);
        return 3;
    }
    ggml_tensor * q = ggml_new_tensor_4d(
        context, GGML_TYPE_F32, lanes, query_count, heads, 1);
    ggml_tensor * k = ggml_new_tensor_4d(
        context, GGML_TYPE_F32, lanes, kv_end, heads, 1);
    ggml_tensor * v = ggml_new_tensor_4d(
        context, GGML_TYPE_F32, lanes, kv_end, heads, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(
        context, GGML_TYPE_F16, kv_end, query_count, 1, 1);
    ggml_tensor * output = ggml_flash_attn_ext(
        context, q, k, v, mask, 1.0f / std::sqrt(static_cast<float>(lanes)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
    ggml_cgraph * graph = ggml_new_graph_custom(context, graph_nodes, false);
    ggml_build_forward_expand(graph, output);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (buffer == nullptr) {
        std::fprintf(stderr, "ggml tensor allocation failed\n");
        ggml_free(context);
        ggml_backend_free(backend);
        return 3;
    }
    ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(k, k_data.data(), 0, k_data.size() * sizeof(float));
    ggml_backend_tensor_set(v, v_data.data(), 0, v_data.size() * sizeof(float));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    const bool correctness_only = std::getenv("SPARSE_CORRECTNESS_ONLY") != nullptr;
    const size_t executed_warmup = correctness_only ? 0 : warmup;
    const size_t executed_iterations = correctness_only ? 0 : iterations;
    for (size_t index = 0; index < executed_warmup; ++index) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "ggml warmup compute failed\n");
            return 4;
        }
    }
    ggml_backend_synchronize(backend);
    const auto start = correctness_only
        ? std::chrono::steady_clock::time_point {}
        : std::chrono::steady_clock::now();
    const size_t compute_calls = correctness_only ? 1 : executed_iterations;
    for (size_t index = 0; index < compute_calls; ++index) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(
                stderr,
                "%s compute failed\n",
                correctness_only ? "ggml correctness" : "ggml measured");
            return 4;
        }
    }
    ggml_backend_synchronize(backend);
    const auto end = correctness_only
        ? std::chrono::steady_clock::time_point {}
        : std::chrono::steady_clock::now();

    std::vector<float> output_data(ggml_nelements(output));
    ggml_backend_tensor_get(
        output, output_data.data(), 0, output_data.size() * sizeof(float));
    double checksum = 0.0;
    for (float value : output_data) {
        checksum += value;
    }
    const char * output_path = std::getenv("SPARSE_OUTPUT_F32LE");
    if (output_path != nullptr) {
        write_bytes(
            output_path,
            output_data.data(),
            output_data.size() * sizeof(float));
    }
    char timing[64];
    if (correctness_only) {
        std::snprintf(timing, sizeof(timing), "null");
    } else {
        const double total_ns =
            std::chrono::duration<double, std::nano>(end - start).count();
        std::snprintf(
            timing,
            sizeof(timing),
            "%.9f",
            total_ns / static_cast<double>(executed_iterations));
    }
    const char * affinity = std::getenv("SPARSE_CPU_AFFINITY");
    const char * support_kind = std::getenv("SPARSE_SUPPORT_KIND");
    const char * schedule = std::getenv("SPARSE_SCHEDULE");
    const bool admissible = std::getenv("SPARSE_RUN_ADMISSIBLE") != nullptr;
    std::printf(
        "{\"schema\":\"nightroad/llama-ggml-attention-result/v1\","
        "\"backend\":\"ggml_cpu_flash_attn_ext\",\"llama_commit\":\"%s\","
        "\"admissible\":%s,\"support_kind\":\"%s\",\"schedule\":\"%s\","
        "\"mode\":\"%s\","
        "\"affinity\":\"%s\",\"pmu_counters\":null,\"pmu_reason\":\"perf_not_installed\","
        "\"tokens\":%zu,\"heads_external\":%zu,"
        "\"lanes\":%zu,\"query_first\":%zu,\"query_count\":%zu,\"kv_end\":%zu,"
        "\"threads\":%zu,\"warmup\":%zu,\"iterations\":%zu,"
        "\"ns_per_iteration\":%s,\"checksum\":%.17g,\"output_f32le\":\"%s\"}\n",
        LLAMA_COMMIT, admissible ? "true" : "false",
        support_kind ? support_kind : "unspecified",
        schedule ? schedule : "unspecified",
        correctness_only ? "correctness_only" : "measured",
        affinity ? affinity : "unbound",
        tokens, heads, lanes, query_first, query_count, kv_end, threads,
        executed_warmup, executed_iterations, timing, checksum,
        output_path ? output_path : "");

    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return 0;
}
