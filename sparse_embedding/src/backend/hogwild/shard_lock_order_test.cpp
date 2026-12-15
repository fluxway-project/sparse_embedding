#include "sparse_embedding/src/backend/hogwild/core/shard_lock_order.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <latch>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void test_edge_shard_counts() {
  size_t visits = 0;
  std::mutex single_mutex;
  se::hogwild_internal::for_each_shard_try_first(
      0, [](size_t) { return true; },
      [&](size_t) -> std::mutex & { return single_mutex; },
      [&](size_t) { ++visits; });
  require(visits == 0, "zero shard count visited a shard");

  se::hogwild_internal::for_each_shard_try_first(
      1, [](size_t) { return true; },
      [&](size_t) -> std::mutex & { return single_mutex; },
      [&](size_t shard_id) {
        require(shard_id == 0, "single shard visited wrong id");
        ++visits;
      });
  require(visits == 1, "single shard was not visited exactly once");
}

void test_sparse_and_overflow_coverage(size_t shard_count) {
  std::vector<std::mutex> mutexes(shard_count);
  std::vector<size_t> counts(shard_count, 0);
  se::hogwild_internal::for_each_shard_try_first(
      shard_count, [](size_t sid) { return (sid % 3) != 0; },
      [&](size_t sid) -> std::mutex & { return mutexes[sid]; },
      [&](size_t sid) { ++counts[sid]; });
  for (size_t sid = 0; sid < shard_count; ++sid) {
    const size_t expected = (sid % 3) != 0 ? 1 : 0;
    require(counts[sid] == expected,
            "shard visit count did not match work predicate");
  }
}

void test_contended_shard_is_deferred() {
  constexpr size_t kShards = 8;
  std::vector<std::mutex> mutexes(kShards);
  std::vector<size_t> order;
  std::latch locked_ready(1);
  std::latch allow_release(1);

  std::thread holder([&] {
    std::unique_lock lock(mutexes[3]);
    locked_ready.count_down();
    allow_release.wait();
  });
  locked_ready.wait();

  std::thread worker([&] {
    se::hogwild_internal::for_each_shard_try_first(
        kShards, [](size_t) { return true; },
        [&](size_t sid) -> std::mutex & { return mutexes[sid]; },
        [&](size_t sid) {
          order.push_back(sid);
          if (order.size() == kShards - 1)
            allow_release.count_down();
        });
  });

  worker.join();
  holder.join();

  require(order.size() == kShards, "deferred test missed a shard");
  require(order.back() == 3,
          "contended shard was not deferred behind uncontended shards");
  std::sort(order.begin(), order.end());
  for (size_t i = 0; i < kShards; ++i)
    require(order[i] == i, "deferred test did not visit every shard once");
}

void test_concurrent_stress() {
  constexpr size_t kThreads = 16;
  constexpr size_t kRounds = 200;
  constexpr size_t kShards = 64;

  std::vector<std::mutex> mutexes(kShards);
  std::vector<std::atomic<int>> active_owners(kShards);
  std::vector<size_t> total_visits(kShards, 0);
  for (auto &owner : active_owners)
    owner.store(0, std::memory_order_relaxed);

  std::barrier start(static_cast<std::ptrdiff_t>(kThreads));
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (size_t t = 0; t < kThreads; ++t) {
    workers.emplace_back([&] {
      start.arrive_and_wait();
      for (size_t r = 0; r < kRounds; ++r) {
        se::hogwild_internal::for_each_shard_try_first(
            kShards, [](size_t) { return true; },
            [&](size_t sid) -> std::mutex & { return mutexes[sid]; },
            [&](size_t sid) {
              const int prev =
                  active_owners[sid].fetch_add(1, std::memory_order_acq_rel);
              require(prev == 0, "mutual exclusion violated on shard");
              ++total_visits[sid];
              active_owners[sid].fetch_sub(1, std::memory_order_release);
            });
      }
    });
  }
  for (auto &w : workers)
    w.join();

  for (size_t sid = 0; sid < kShards; ++sid) {
    require(total_visits[sid] == kThreads * kRounds,
            "concurrent stress lost or duplicated shard visits");
  }
}

} // namespace

int main() {
  test_edge_shard_counts();
  test_sparse_and_overflow_coverage(64);
  test_sparse_and_overflow_coverage(300);
  test_contended_shard_is_deferred();
  test_concurrent_stress();
  return 0;
}
