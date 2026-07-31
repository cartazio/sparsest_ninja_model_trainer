#!/usr/bin/env fish

set -l expected_commit 54ce507b6fded72c1819d9ba6b092d35a7690c0e
set -l llama_root /mnt/c/tmp/thread-c-sources/llama.cpp
if set -q LLAMA_CPP_ROOT
    set llama_root $LLAMA_CPP_ROOT
end
set -l llama_build /mnt/c/tmp/thread-c-sources/llama-build-thread-c-20260724
if set -q LLAMA_CPP_BUILD
    set llama_build $LLAMA_CPP_BUILD
end
set -l output benches/reference/bin/llama_ggml_attention
set -l manifest "$output.build.json"
set -l temporary_output "$output.tmp.$fish_pid"
set -l temporary_manifest "$manifest.tmp.$fish_pid"

set -l actual_commit (git -C $llama_root rev-parse HEAD)
or exit $status
if test "$actual_commit" != "$expected_commit"
    echo "llama.cpp commit mismatch: expected $expected_commit, got $actual_commit" >&2
    exit 2
end
if not test -f $llama_build/bin/libggml.so
    echo "missing $llama_build/bin/libggml.so; build the pinned llama.cpp CPU backend first" >&2
    exit 2
end

set -l compile_arguments \
    -std=c++17 \
    -O3 \
    -DNDEBUG \
    -DLLAMA_COMMIT=\"$expected_commit\" \
    -I$llama_root/ggml/include \
    benches/reference/llama_ggml_attention.cpp \
    -L$llama_build/bin \
    -Wl,-rpath,$llama_build/bin \
    -lggml \
    -lggml-base \
    -lggml-cpu \
    -pthread \
    -o \
    $temporary_output

mkdir -p (dirname $output)
c++ $compile_arguments
if test $status -ne 0
    rm -f $temporary_output $temporary_manifest
    exit 1
end

set -l manifest_arguments
for argument in $compile_arguments
    set -a manifest_arguments --compile-argument=$argument
end
python3 benches/scripts/write_ggml_build_manifest.py \
    $temporary_output \
    benches/reference/llama_ggml_attention.cpp \
    $llama_root \
    $llama_build \
    $expected_commit \
    $temporary_manifest \
    --compiler c++ \
    --recorded-binary $output \
    $manifest_arguments >/dev/null
if test $status -ne 0
    rm -f $temporary_output $temporary_manifest
    exit 1
end

mv -f $temporary_output $output
or exit $status
mv -f $temporary_manifest $manifest
or exit $status

echo "built=$output"
echo "llama_commit=$actual_commit"
echo "build_manifest=$manifest"
