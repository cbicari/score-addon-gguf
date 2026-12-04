#pragma once
// score's worker protocol, run by the test: a node hands a job to
// worker.request, the thread pool runs Node::worker::work on it, and the
// returned closure is applied to the node on its own thread.
// (As score-addon-onnx's tests/TestWorker.hpp, plus ThreadWorker.)
#include <GgufModels/ModelLoader.hpp>

#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// Runs one job and applies its result to the node.
template <typename Node, typename... Args>
void runJob(Node& node, Args&&... args)
{
  if(auto done = Node::worker::work(std::forward<Args>(args)...))
    done(node);
}

// A worker that runs each job right away, as score would a moment later on
// its thread pool: the node's model loads on its first tick, and a whole
// generation runs, and arrives, before the tick returns.
template <typename Node>
void inlineWorker(Node& node)
{
  node.worker.request = [&node](auto... args) { runJob(node, std::move(args)...); };
}

// A worker whose jobs wait in a queue until the test runs them, in any order,
// as on a busy thread pool.
template <typename Node, typename Job>
struct QueuedWorker
{
  std::deque<std::unique_ptr<Job>> jobs;

  void attach(Node& node)
  {
    node.worker.request = [this](std::unique_ptr<Job> job) { jobs.push_back(std::move(job)); };
  }

  // Runs the i-th queued job and applies its result to the node.
  void run(Node& node, std::size_t i = 0)
  {
    auto job = std::move(jobs.at(i));
    jobs.erase(jobs.begin() + std::ptrdiff_t(i));
    runJob(node, std::move(job));
  }

  // Runs queued jobs, and the ones they queue, until none is left.
  void drain(Node& node)
  {
    while(!jobs.empty())
      run(node);
  }
};

// A worker that runs each job on a thread of its own, as score's thread pool
// does, and applies its result to the node at the start of the next tick.
// Declare it before the node: the node, destroyed first, stops its
// generation, then the worker waits for its threads.
template <typename Node, typename Job>
struct ThreadWorker
{
  std::mutex mutex;
  std::vector<std::function<void(Node&)>> results;
  std::vector<std::thread> threads;

  void attach(Node& node)
  {
    node.worker.request = [this](std::unique_ptr<Job> job) {
      threads.emplace_back([this, job = std::move(job)]() mutable {
        if(auto done = Node::worker::work(std::move(job)))
        {
          std::lock_guard lock{mutex};
          results.push_back(std::move(done));
        }
      });
    };
  }

  // One tick: the results that arrived, then the node.
  void tick(Node& node)
  {
    std::vector<std::function<void(Node&)>> arrived;
    {
      std::lock_guard lock{mutex};
      arrived.swap(results);
    }
    for(auto& done : arrived)
      done(node);
    node();
  }

  ~ThreadWorker()
  {
    for(auto& t : threads)
      if(t.joinable())
        t.join();
  }
};
