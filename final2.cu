// fastrack_dictionary_full_FIXED.cu
// Paper-faithful Fastrack-StringSearch with full dictionary (multiple index support).
// FIXES: Memory leaks, bounds checking, error handling, performance metrics
//
// Compile:
//   nvcc -O3 -std=c++14 -arch=sm_60 -o fastrack_dictionary fastrack_dictionary_full_FIXED.cu
// Run:
//   ./fastrack_dictionary input.txt query1 [query2 ...]

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cctype>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

struct DictEntry { int startIdx, endIdx; };

__device__ inline bool isAlnumDev(unsigned char c) {
    return ((c >= '0' && c <= '9') ||
            (c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z'));
}

__device__ int cmpWordsAt(const char *text, int a, int b, int len) {
    while (a < len && b < len) {
        unsigned char ca = text[a], cb = text[b];
        bool aa = isAlnumDev(ca), bb = isAlnumDev(cb);
        if (!aa && !bb) return 0;
        if (!aa) return -1;
        if (!bb) return 1;
        if (ca >= 'A' && ca <= 'Z') ca = ca - 'A' + 'a';
        if (cb >= 'A' && cb <= 'Z') cb = cb - 'A' + 'a';
        if (ca < cb) return -1;
        if (ca > cb) return 1;
        a++; b++;
    }
    bool ae = (a >= len) || !isAlnumDev((unsigned char)text[a]);
    bool be = (b >= len) || !isAlnumDev((unsigned char)text[b]);
    if (ae && be) return 0;
    if (ae) return -1;
    return 1;
}

__global__ void kernel_flagChars(const char *text, int *flag, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) flag[i] = isAlnumDev(text[i]) ? 1 : 0;
}

__global__ void kernel_markStarts(const int *flag, int *start, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len)
        start[i] = (flag[i] == 1 && (i == 0 || flag[i-1] == 0)) ? 1 : 0;
}

// FIX: Added bounds checking for wordCount
__global__ void kernel_scatterPos(const int *start, const int *prefix, int *pos, int len, int wordCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len && start[i]) {
        int idx = prefix[i];
        if (idx >= 0 && idx < wordCount) {  // ADDED BOUNDS CHECK
            pos[idx] = i;
        }
    }
}

__global__ void kernel_mergeStep(const char *text, const int *in, int *out, int n, int width, int len) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    long long start = (long long)id * (2LL * width);
    if (start >= n) return;
    long long mid = min(start + width, (long long)n);
    long long end = min(start + 2LL * width, (long long)n);
    long long i = start, j = mid, k = start;
    while (i < mid && j < end) {
        int pa = in[i], pb = in[j];
        int cmp = cmpWordsAt(text, pa, pb, len);
        out[k++] = (cmp <= 0) ? in[i++] : in[j++];
    }
    while (i < mid) out[k++] = in[i++];
    while (j < end) out[k++] = in[j++];
}

__global__ void kernel_markGroupStarts(const int *sortedPos, int *groupStart,
                                       const char *text, int len, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) { groupStart[0] = 1; return; }
    int cmp = cmpWordsAt(text, sortedPos[i], sortedPos[i-1], len);
    groupStart[i] = (cmp == 0) ? 0 : 1;
}

__device__ int cmpWordWithQuery(const char *text, int len, int pos, const char *q) {
    int a = pos, qi = 0;
    while (true) {
        unsigned char cq = (unsigned char)q[qi];
        bool qEnd = (cq == '\0');
        unsigned char ct = (a < len) ? (unsigned char)text[a] : '\0';
        bool tEnd = (a >= len) || !isAlnumDev(ct);
        if (qEnd && tEnd) return 0;
        if (qEnd) return 1;
        if (tEnd) return -1;
        if (cq >= 'A' && cq <= 'Z') cq = cq - 'A' + 'a';
        if (ct >= 'A' && ct <= 'Z') ct = ct - 'A' + 'a';
        if (ct < cq) return -1;
        if (ct > cq) return 1;
        a++; qi++;
    }
}

__global__ void kernel_binarySearch(const char *text, int len, const int *sortedPos, int n,
                                    const char *queries, const int *qOff, int numQ, int *res) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= numQ) return;
    const char *q = &queries[qOff[id]];
    
    // FIX: Handle empty queries
    if (q[0] == '\0') {
        res[id] = -1;
        return;
    }
    
    int lo = 0, hi = n - 1, found = -1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int pos = sortedPos[mid];
        int cmp = cmpWordWithQuery(text, len, pos, q);
        if (cmp == 0) { found = mid; break; }
        else if (cmp < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    res[id] = found;
}

static std::string readFile(const char *fname) {
    std::ifstream in(fname, std::ios::binary);
    if (!in) { 
        fprintf(stderr, "ERROR: Cannot open file '%s'\n", fname); 
        exit(1); 
    }
    std::string content((std::istreambuf_iterator<char>(in)), {});
    if (content.empty()) {
        fprintf(stderr, "WARNING: File '%s' is empty\n", fname);
    }
    return content;
}

static void buildQueryBuffer(const std::vector<std::string> &queries, std::string &allQ, std::vector<int> &offsets) {
    allQ.clear(); offsets.clear();
    for (auto &q : queries) {
        // FIX: Filter out empty queries
        if (q.empty()) {
            fprintf(stderr, "WARNING: Skipping empty query\n");
            continue;
        }
        offsets.push_back((int)allQ.size());
        allQ += q; allQ.push_back('\0');
    }
    // FIX: Handle case where all queries were empty
    if (allQ.empty()) {
        allQ.push_back('\0');
        offsets.push_back(0);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Usage: %s <input_text_file> <query1> [query2 ...]\n", argv[0]);
        printf("\nExample:\n");
        printf("  %s gutenberg.txt \"search\" \"algorithm\" \"string\"\n", argv[0]);
        return 0;
    }
    const char *fname = argv[1];
    std::vector<std::string> queries(argv + 2, argv + argc);

    printf("=== Fastrack-StringSearch (Dictionary Version) ===\n");
    printf("Input file: %s\n", fname);
    printf("Queries: %zu\n", queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        printf("  [%zu] '%s'\n", i, queries[i].c_str());
    }
    printf("\n");

    std::string text = readFile(fname);
    int textLen = text.size();
    if (textLen == 0) {
        printf("Empty file. Nothing to search.\n");
        return 0;
    }
    text.push_back('\0');
    printf("Loaded %d characters\n\n", textLen);

    // Timing setup
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    float ms, totalMs = 0.0f;

    // FIX: Use size_t for memory allocations to prevent overflow
    char *d_text; 
    CHECK_CUDA(cudaMalloc(&d_text, (size_t)text.size()));
    CHECK_CUDA(cudaMemcpy(d_text, text.data(), (size_t)text.size(), cudaMemcpyHostToDevice));

    int *d_flag, *d_start;
    CHECK_CUDA(cudaMalloc(&d_flag, (size_t)textLen * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_start, (size_t)textLen * sizeof(int)));
    int threads = 256, blocks = (textLen + threads - 1) / threads;

    // --- Preprocessing ---
    CHECK_CUDA(cudaEventRecord(start));
    kernel_flagChars<<<blocks, threads>>>(d_text, d_flag, textLen);
    kernel_markStarts<<<blocks, threads>>>(d_flag, d_start, textLen);
    CHECK_CUDA(cudaDeviceSynchronize());
    
    thrust::device_ptr<int> dev_start(d_start);
    thrust::device_vector<int> prefix(textLen);
    thrust::exclusive_scan(dev_start, dev_start + textLen, prefix.begin());
    int wordCount = thrust::reduce(dev_start, dev_start + textLen, 0, thrust::plus<int>());
    
    CHECK_CUDA(cudaEventRecord(stop)); 
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    printf("[Stage 1] Preprocessing: %d words detected (%.3f ms)\n", wordCount, ms);
    totalMs += ms;

    if (wordCount == 0) {
        printf("No words found in text. Exiting.\n");
        CHECK_CUDA(cudaFree(d_text));
        CHECK_CUDA(cudaFree(d_flag));
        CHECK_CUDA(cudaFree(d_start));
        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
        return 0;
    }

    int *d_pos; 
    CHECK_CUDA(cudaMalloc(&d_pos, (size_t)wordCount * sizeof(int)));
    // FIX: Pass wordCount for bounds checking
    kernel_scatterPos<<<blocks, threads>>>(d_start, thrust::raw_pointer_cast(prefix.data()), 
                                           d_pos, textLen, wordCount);
    CHECK_CUDA(cudaDeviceSynchronize());

    // --- GPU Merge Sort ---
    CHECK_CUDA(cudaEventRecord(start));
    int *d_in, *d_out; 
    CHECK_CUDA(cudaMalloc(&d_in, (size_t)wordCount * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)wordCount * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_in, d_pos, (size_t)wordCount * sizeof(int), cudaMemcpyDeviceToDevice));
    
    int mthreads = 128;
    for (int width = 1; width < wordCount; width <<= 1) {
        int merges = (wordCount + (2 * width - 1)) / (2 * width);
        int mblocks = (merges + mthreads - 1) / mthreads;
        kernel_mergeStep<<<mblocks, mthreads>>>(d_text, d_in, d_out, wordCount, width, textLen);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::swap(d_in, d_out);
    }
    
    CHECK_CUDA(cudaEventRecord(stop)); 
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    printf("[Stage 2] Merge sort: %.3f ms\n", ms);
    totalMs += ms;

    // --- Dictionary grouping ---
    CHECK_CUDA(cudaEventRecord(start));
    int *d_group; 
    CHECK_CUDA(cudaMalloc(&d_group, (size_t)wordCount * sizeof(int)));
    int gBlocks = (wordCount + threads - 1) / threads;
    kernel_markGroupStarts<<<gBlocks, threads>>>(d_in, d_group, d_text, textLen, wordCount);
    CHECK_CUDA(cudaDeviceSynchronize());

    thrust::device_ptr<int> dev_group(d_group);
    thrust::device_vector<int> prefixGroup(wordCount);
    thrust::exclusive_scan(dev_group, dev_group + wordCount, prefixGroup.begin());
    int dictCount = thrust::reduce(dev_group, dev_group + wordCount, 0, thrust::plus<int>());

    std::vector<int> h_group(wordCount);
    CHECK_CUDA(cudaMemcpy(h_group.data(), d_group, (size_t)wordCount * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<DictEntry> h_dict(dictCount);
    int current = 0;
    for (int i = 0; i < wordCount; ++i) {
        if (h_group[i]) {
            if (current > 0) h_dict[current - 1].endIdx = i - 1;
            h_dict[current].startIdx = i;
            current++;
        }
    }
    if (dictCount > 0) h_dict[dictCount - 1].endIdx = wordCount - 1;
    
    CHECK_CUDA(cudaEventRecord(stop)); 
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    printf("[Stage 3] Dictionary built: %d unique words (%.3f ms)\n", dictCount, ms);
    totalMs += ms;

    // --- Binary search queries ---
    std::string allQ; 
    std::vector<int> qOff;
    buildQueryBuffer(queries, allQ, qOff);
    
    char *d_queries; 
    int *d_qOff; 
    int *d_res;
    CHECK_CUDA(cudaMalloc(&d_queries, allQ.size()));
    CHECK_CUDA(cudaMalloc(&d_qOff, (size_t)qOff.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_res, (size_t)qOff.size() * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_queries, allQ.data(), allQ.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qOff, qOff.data(), (size_t)qOff.size() * sizeof(int), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaEventRecord(start));
    int qThreads = 128, qBlocks = ((int)queries.size() + qThreads - 1) / qThreads;
    kernel_binarySearch<<<qBlocks, qThreads>>>(d_text, textLen, d_in, wordCount,
                                               d_queries, d_qOff, (int)queries.size(), d_res);
    CHECK_CUDA(cudaDeviceSynchronize());
    
    CHECK_CUDA(cudaEventRecord(stop)); 
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    printf("[Stage 4] Binary search: %.3f ms\n", ms);
    totalMs += ms;

    printf("\n>>> TOTAL EXECUTION TIME: %.3f ms <<<\n\n", totalMs);

    std::vector<int> h_res(queries.size());
    CHECK_CUDA(cudaMemcpy(h_res.data(), d_res, (size_t)h_res.size() * sizeof(int), cudaMemcpyDeviceToHost));

    // --- Results using dictionary ---
    std::vector<int> h_sorted(wordCount);
    CHECK_CUDA(cudaMemcpy(h_sorted.data(), d_in, (size_t)wordCount * sizeof(int), cudaMemcpyDeviceToHost));
    
    printf("=== Query Results ===\n");
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        int idx = h_res[qi];
        if (idx == -1) {
            printf("Query '%s' NOT FOUND\n", queries[qi].c_str());
            continue;
        }
        
        // Find which dictionary entry contains this index
        int foundDict = -1;
        for (int i = 0; i < dictCount; ++i) {
            if (idx >= h_dict[i].startIdx && idx <= h_dict[i].endIdx) { 
                foundDict = i; 
                break; 
            }
        }
        
        if (foundDict == -1) { 
            printf("Query '%s' FOUND but no dict range?!\n", queries[qi].c_str()); 
            continue; 
        }
        
        int occurrenceCount = h_dict[foundDict].endIdx - h_dict[foundDict].startIdx + 1;
        printf("Query '%s' FOUND - %d occurrence(s)\n", queries[qi].c_str(), occurrenceCount);
        printf("  SortedIdxRange=[%d..%d]\n", h_dict[foundDict].startIdx, h_dict[foundDict].endIdx);
        
        // Show first 10 occurrences
        int showLimit = std::min(10, occurrenceCount);
        printf("  First %d position(s):\n", showLimit);
        for (int j = h_dict[foundDict].startIdx; j < h_dict[foundDict].startIdx + showLimit; ++j) {
            printf("    pos=%d\n", h_sorted[j]);
        }
        if (occurrenceCount > showLimit) {
            printf("    ... and %d more\n", occurrenceCount - showLimit);
        }
    }

    // FIX: Complete cleanup - FREE ALL ALLOCATIONS
    CHECK_CUDA(cudaFree(d_text));
    CHECK_CUDA(cudaFree(d_flag));
    CHECK_CUDA(cudaFree(d_start));
    CHECK_CUDA(cudaFree(d_pos));      // FIX: Was missing!
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_group));
    CHECK_CUDA(cudaFree(d_queries));
    CHECK_CUDA(cudaFree(d_qOff));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    
    printf("\nDone.\n");
    return 0;
}