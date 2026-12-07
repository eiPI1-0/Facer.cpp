#include "serve/pipeline_pool.hpp"

#include <opencv2/core.hpp>

namespace facer {

PipelinePool::PipelinePool(const PipelineConfig& cfg, int size) {
    if (size < 1) size = 1;
    pipelines_.reserve(static_cast<size_t>(size));
    for (int i = 0; i < size; ++i) {
        pipelines_.push_back(std::make_unique<Pipeline>(cfg));
        index_of_[pipelines_.back().get()] = static_cast<size_t>(i);
    }
    checked_out_.assign(static_cast<size_t>(size), 0);
    // 倒序压栈：弹栈先拿到下标 0，与改造前"取第一个空闲"的行为一致。
    free_.reserve(static_cast<size_t>(size));
    for (size_t i = static_cast<size_t>(size); i-- > 0;) {
        free_.push_back(i);
    }
}

Pipeline* PipelinePool::acquire(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mu_);
    auto take_free = [&]() -> Pipeline* {
        if (free_.empty()) {
            return nullptr;
        }
        const size_t i = free_.back();
        free_.pop_back();
        checked_out_[i] = 1;
        return pipelines_[i].get();
    };
    if (Pipeline* p = take_free()) {
        return p;
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    if (!cv_.wait_until(lock, deadline, [&] { return !free_.empty(); })) {
        return nullptr;
    }
    return take_free();
}

void PipelinePool::release(Pipeline* p) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_of_.find(p);
    if (it == index_of_.end()) {
        CV_Error(cv::Error::StsBadArg,
                 "PipelinePool::release: pointer does not belong to this pool");
    }
    const size_t i = it->second;
    if (!checked_out_[i]) {
        CV_Error(cv::Error::StsBadArg,
                 "PipelinePool::release: pipeline not checked out (double release?)");
    }
    checked_out_[i] = 0;
    free_.push_back(i);
    cv_.notify_one();
}

}  // namespace facer