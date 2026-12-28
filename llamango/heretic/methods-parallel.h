#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace heretic_detail {

class parallel_executor {
public:
    parallel_executor(size_t max_count, int32_t n_threads) {
        const size_t max_workers = std::max<size_t>(1, (max_count + 32767) / 32768);
        n_threads_ = std::min<size_t>(max_workers, (size_t) std::max(1, n_threads));
        threads_.reserve(n_threads_ > 0 ? n_threads_ - 1 : 0);
        for (size_t worker = 1; worker < n_threads_; ++worker) {
            threads_.emplace_back([this, worker]() { worker_loop(worker); });
        }
    }

    ~parallel_executor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        start_.notify_all();
        for (std::thread & thread : threads_) thread.join();
    }

    template<typename Function>
    void for_each(size_t count, Function function) {
        for_chunks(count, [&](size_t, size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) function(i);
        });
    }

    template<typename Function>
    double sum(size_t count, Function function) {
        const size_t workers = worker_count(count);
        std::vector<double> partial(workers, 0.0);
        for_chunks(count, [&](size_t worker, size_t begin, size_t end) {
            double result = 0.0;
            for (size_t i = begin; i < end; ++i) result += function(i);
            partial[worker] = result;
        });
        double result = 0.0;
        for (double value : partial) result += value;
        return result;
    }

    template<typename Function>
    float max(size_t count, Function function) {
        const size_t workers = worker_count(count);
        std::vector<float> partial(workers, 0.0f);
        for_chunks(count, [&](size_t worker, size_t begin, size_t end) {
            float result = 0.0f;
            for (size_t i = begin; i < end; ++i) result = std::max(result, function(i));
            partial[worker] = result;
        });
        return *std::max_element(partial.begin(), partial.end());
    }

private:
    size_t worker_count(size_t count) const {
        if (count < 32768) return 1;
        return std::min(n_threads_, std::max<size_t>(1, (count + 32767) / 32768));
    }

    template<typename Function>
    void for_chunks(size_t count, Function function) {
        const size_t workers = worker_count(count);
        if (workers == 1) {
            function(0, 0, count);
            return;
        }

        const size_t block = (count + workers - 1) / workers;
        std::unique_lock<std::mutex> lock(mutex_);
        task_ = [function](size_t worker, size_t begin, size_t end) mutable {
            function(worker, begin, end);
        };
        count_ = count;
        block_ = block;
        active_workers_ = workers;
        pending_ = workers - 1;
        ++generation_;
        std::function<void(size_t, size_t, size_t)> main_task = task_;
        start_.notify_all();
        lock.unlock();

        main_task(0, 0, std::min(count, block));

        lock.lock();
        finished_.wait(lock, [this]() { return pending_ == 0; });
        task_ = nullptr;
    }

    void worker_loop(size_t worker) {
        size_t generation = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            start_.wait(lock, [this, &generation]() { return stopping_ || generation_ != generation; });
            if (stopping_) return;
            generation = generation_;
            if (worker >= active_workers_) continue;
            const size_t begin = worker * block_;
            const size_t end = std::min(count_, begin + block_);
            std::function<void(size_t, size_t, size_t)> task = task_;
            lock.unlock();
            task(worker, begin, end);
            lock.lock();
            if (--pending_ == 0) finished_.notify_one();
        }
    }

    size_t n_threads_ = 1;
    size_t count_ = 0;
    size_t block_ = 0;
    size_t active_workers_ = 1;
    size_t pending_ = 0;
    size_t generation_ = 0;
    bool stopping_ = false;
    std::function<void(size_t, size_t, size_t)> task_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable finished_;
    std::vector<std::thread> threads_;
};


} // namespace heretic_detail
