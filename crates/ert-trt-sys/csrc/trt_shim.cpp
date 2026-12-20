// Minimal C ABI shim over NVIDIA TensorRT 10.x (enqueueV3 + setTensorAddress + DLA core).
// Compiled ONLY when `--features tensorrt` is enabled.

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

namespace {

class ErtTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "[ert-trt-sys] %s\n", msg);
        }
    }
};

struct ErtTrtHandle {
    ErtTrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};

} // namespace

extern "C" {

void* ert_trt_load_engine(const char* path, int dla_core) {
    if (!path) return nullptr;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.good()) return nullptr;
    std::streamsize size = file.tellg();
    if (size <= 0) return nullptr;
    file.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(size));
    if (!file.read(buf.data(), size)) return nullptr;

    auto handle = std::make_unique<ErtTrtHandle>();
    handle->runtime.reset(nvinfer1::createInferRuntime(handle->logger));
    if (!handle->runtime) return nullptr;
    if (dla_core >= 0) {
        handle->runtime->setDLACore(dla_core);
    }
    handle->engine.reset(handle->runtime->deserializeCudaEngine(buf.data(), buf.size()));
    if (!handle->engine) return nullptr;
    handle->context.reset(handle->engine->createExecutionContext());
    if (!handle->context) return nullptr;
    return handle.release();
}

int ert_trt_num_io_tensors(void* h) {
    if (!h) return 0;
    auto* handle = static_cast<ErtTrtHandle*>(h);
    return handle->engine->getNbIOTensors();
}

const char* ert_trt_io_tensor_name(void* h, int idx) {
    if (!h) return nullptr;
    auto* handle = static_cast<ErtTrtHandle*>(h);
    return handle->engine->getIOTensorName(idx);
}

int ert_trt_set_tensor_address(void* h, const char* name, void* dev_ptr) {
    if (!h || !name || !dev_ptr) return 0;
    auto* handle = static_cast<ErtTrtHandle*>(h);
    return handle->context->setTensorAddress(name, dev_ptr) ? 1 : 0;
}

int ert_trt_enqueue_v3(void* h, void* cu_stream) {
    if (!h) return 0;
    auto* handle = static_cast<ErtTrtHandle*>(h);
    return handle->context->enqueueV3(static_cast<cudaStream_t>(cu_stream)) ? 1 : 0;
}

void ert_trt_destroy(void* h) {
    if (!h) return;
    delete static_cast<ErtTrtHandle*>(h);
}

} // extern "C"
